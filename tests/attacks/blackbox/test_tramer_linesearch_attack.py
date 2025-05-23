import unittest
from unittest.mock import MagicMock, patch, call, ANY
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.blackbox.tramer_linesearch_attack import TramerLineSearchAttack
from models.interfaces.model_interface import ModelInterface

# Dummy model class for testing
class DummyTramerModel(ModelInterface):
    def __init__(self, device='cpu', model_name='dummy_tramer_model', input_dim=5, output_classes=3, loss_function='CrossEntropyLoss', **kwargs):
        super().__init__(device=device, **kwargs)
        self.model_name = model_name
        self._device = torch.device(device)
        self.model = nn.Linear(input_dim, output_classes) # Actual nn.Module
        self.model.to(self._device)
        
        self.output_classes = output_classes
        self.loss_function_name = loss_function # Store name for get_model_info
        self.input_dim = input_dim

        # Mock methods that would be called during the attack
        self.train = MagicMock(side_effect=self._mock_train_method) # For both temp and final
        self.predict = MagicMock(side_effect=self._mock_predict_method) # For IFGSM if model.model not used

    def _mock_train_method(self, train_loader: DataLoader, num_epochs: int, lr: float, verbose: int = 0):
        # print(f"Mock train called for {self.model_name}: epochs={num_epochs}, lr={lr}, loader_len={len(train_loader.dataset)}")
        pass

    def _mock_predict_method(self, inputs: torch.Tensor, is_attacker_query: bool = False):
        inputs = inputs.to(self._device)
        if inputs.ndim > 1 and inputs.shape[1] != self.model.in_features:
             inputs = inputs[:, :self.model.in_features]
        with torch.no_grad():
            outputs = self.model(inputs)
        predictions = torch.argmax(outputs, dim=1)
        confidences = torch.softmax(outputs, dim=1)
        return predictions.cpu(), confidences.cpu()

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_model_info(self) -> dict:
        return {
            "model_name": self.model_name, 
            "architecture": "DummyTramerArch",
            "output_classes": self.output_classes,
            "loss_function": self.loss_function_name,
            "input_shape": (self.input_dim,)
        }

    def to(self, device: torch.device):
        self._device = device
        self.model.to(device)
        return self
    
    def is_classifier(self) -> bool:
        return True


class TestTramerLineSearchAttack(unittest.TestCase):

    def setUp(self):
        self.input_dim = 5
        self.num_classes = 3
        self.data_shape = (self.input_dim,) 
        self.data_range = (-1.0, 1.0)
        self.seed_batch_size = 8
        self.total_budget = 100 # queries

        self.mock_target_model = MagicMock(spec=DummyTramerModel) # Target model is mostly mocked for predict
        self.mock_target_model.get_model_info.return_value = {
            'model_name': 'TestTargetModel', 
            'output_classes': self.num_classes, 
            'loss_function': 'CrossEntropyLoss',
            'input_shape': self.data_shape
        }
        self.mock_target_model.device = torch.device('cpu')
        self.mock_target_model.is_classifier.return_value = True
        # Mock predict for target model: return (predictions, confidences)
        self.mock_target_model.predict.side_effect = lambda inputs, is_attacker_query=False: \
            (torch.randint(0, self.num_classes, (inputs.shape[0],)), 
             torch.rand(inputs.shape[0], self.num_classes))

        self.substitute_model_class = DummyTramerModel # Use our mockable DummyTramerModel
        self.substitute_model_args = {
            'input_dim': self.input_dim, 
            'output_classes': self.num_classes, 
            'model_name': 'TestSubstituteModel'
        }

        # Initial seed data (unlabeled for the loader)
        self.seed_data_X = torch.randn(self.seed_batch_size * 5, *self.data_shape) # Enough data for budget
        self.initial_seed_loader = DataLoader(TensorDataset(self.seed_data_X), batch_size=self.seed_batch_size)
        
        # Patch ResourceManager
        self.patcher_resource_manager = patch('attacks.base_attack.ResourceManager')
        self.mock_resource_manager_class = self.patcher_resource_manager.start()
        self.mock_resource_manager_instance = MagicMock()
        self.mock_resource_manager_instance.get_device.return_value = torch.device('cpu')
        self.mock_resource_manager_instance.to_device = lambda x: x # Pass through
        self.mock_resource_manager_instance.optimize_memory = MagicMock()
        self.mock_resource_manager_class.return_value = self.mock_resource_manager_instance
        
        # Patch logger
        self.patcher_logger = patch('attacks.blackbox.tramer_linesearch_attack.logger')
        self.mock_logger = self.patcher_logger.start()

        self.attack_args = {
            "target_model": self.mock_target_model,
            "substitute_model_class": self.substitute_model_class,
            "substitute_model_args": self.substitute_model_args,
            "initial_seed_loader": self.initial_seed_loader,
            "data_shape": self.data_shape,
            "data_range": self.data_range,
            "total_budget": self.total_budget,
            "initial_random_budget_fraction": 0.2, # e.g., 20 queries
            "boundary_search_budget_fraction": 0.8, # e.g., 80 queries
            "temp_epochs_substitute": 1, "temp_lr_substitute": 0.01,
            "epochs_substitute": 1, "lr_substitute": 0.001,
            "device": "cpu"
        }
        self.num_initial_queries = int(np.floor(self.total_budget * self.attack_args["initial_random_budget_fraction"]))
        self.num_boundary_queries = self.total_budget - self.num_initial_queries


    def tearDown(self):
        self.patcher_resource_manager.stop()
        self.patcher_logger.stop()

    def test_initialization(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        self.assertEqual(attack.total_budget, self.total_budget)
        self.assertAlmostEqual(attack.initial_random_budget_fraction, 0.2)
        self.assertIsInstance(attack.loss_fn, nn.CrossEntropyLoss)
        self.assertEqual(attack.num_classes, self.num_classes)
        self.mock_logger.info.assert_any_call(f"Initialized TramerLineSearchAttack targeting TestTargetModel "
                                             f"with substitute DummyTramerModel on device cpu")

    def test_initialization_value_errors(self):
        args = self.attack_args.copy()
        args["initial_random_budget_fraction"] = 0.5
        args["boundary_search_budget_fraction"] = 0.4 # Sum != 1
        with self.assertRaisesRegex(ValueError, "Budget fractions must sum to 1"):
            TramerLineSearchAttack(**args)

        args = self.attack_args.copy()
        args["initial_seed_loader"] = None
        with self.assertRaisesRegex(ValueError, "initial_seed_loader must be provided"):
            TramerLineSearchAttack(**args)
        
        args = self.attack_args.copy()
        self.mock_target_model.is_classifier.return_value = False
        with self.assertRaisesRegex(ValueError, "Attack designed for classification models."):
            TramerLineSearchAttack(**args)
        self.mock_target_model.is_classifier.return_value = True # Reset

    def test_collect_initial_data(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        
        # Mock BaseAttack's query_target which is called by _query_and_collect
        mock_labels = torch.randint(0, self.num_classes, (self.num_initial_queries,))
        with patch.object(attack, 'query_target', return_value=(mock_labels, None)) as mock_base_query:
            initial_dataset = attack._collect_initial_data(self.num_initial_queries)

            self.assertEqual(len(initial_dataset), self.num_initial_queries)
            self.assertTrue(torch.equal(initial_dataset.tensors[0], self.seed_data_X[:self.num_initial_queries].cpu()))
            self.assertTrue(torch.equal(initial_dataset.tensors[1], mock_labels.cpu()))
            
            mock_base_query.assert_called_once()
            # query_target is called in batches by _query_and_collect
            # Sum of samples in calls should be num_initial_queries
            total_queried_in_mock = sum(call_args[0][0].shape[0] for call_args in mock_base_query.call_args_list)
            self.assertEqual(total_queried_in_mock, self.num_initial_queries)


    def test_train_temporary_model(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        dummy_data = TensorDataset(torch.randn(10, *self.data_shape), torch.randint(0, self.num_classes, (10,)))
        
        temp_model = attack._train_temporary_model(dummy_data)
        
        self.assertIsInstance(temp_model, DummyTramerModel)
        # DummyTramerModel.train is a MagicMock. Check if it was called.
        temp_model.train.assert_called_once()
        call_args = temp_model.train.call_args[1]
        self.assertEqual(call_args['num_epochs'], attack.temp_epochs_substitute)
        self.assertEqual(call_args['lr'], attack.temp_lr_substitute)


    def test_generate_ifgsm_examples(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        # Use a real instance of DummyTramerModel for IFGSM generation
        # as it needs an actual nn.Module
        ifgsm_model_instance = self.substitute_model_class(**self.substitute_model_args)
        ifgsm_model_instance.model.eval() # Ensure model is in eval mode for attack

        test_inputs = torch.randn(2, *self.data_shape).to(attack.device)
        test_labels = torch.tensor([0, 1]).to(attack.device)
        
        # Make weights predictable for simple gradient check
        with torch.no_grad():
            ifgsm_model_instance.model.weight.data.fill_(0.5)
            ifgsm_model_instance.model.bias.data.fill_(0.1)

        adv_examples = attack._generate_ifgsm_examples(ifgsm_model_instance, test_inputs, test_labels)
        
        self.assertEqual(adv_examples.shape, test_inputs.shape)
        # Check if examples are different from original (should be, due to attack)
        self.assertFalse(torch.allclose(adv_examples, test_inputs))
        # Check if examples are clamped to data_range
        self.assertTrue(torch.all(adv_examples >= self.data_range[0]))
        self.assertTrue(torch.all(adv_examples <= self.data_range[1]))


    def test_generate_boundary_data(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        
        # Create a mock temporary model
        mock_temp_model = MagicMock(spec=DummyTramerModel)
        # Mock the underlying nn.Module for IFGSM if _generate_ifgsm_examples uses model.model
        mock_temp_model.model = MagicMock(spec=nn.Module)
        mock_temp_model.model.parameters.return_value = iter([nn.Parameter(torch.randn(1))]) # Make it iterable
        mock_temp_model.model.to.return_value = mock_temp_model.model # for device
        
        # Mock the predict method of the stolen_model for store_adversarial_example
        # attack.stolen_model is initialized in BaseAttack constructor
        attack.stolen_model.predict = MagicMock(return_value=(torch.tensor([0]), None))


        initial_X = self.seed_data_X[:self.num_initial_queries]
        initial_Y = torch.randint(0, self.num_classes, (self.num_initial_queries,))
        initial_dataset = TensorDataset(initial_X, initial_Y)

        # Mock _generate_ifgsm_examples to return predictable adversarial examples
        # It should be called multiple times if initial_dataset is larger than batch_size in _generate_boundary_data
        num_adv_per_ifgsm_call = attack.attack_args.get("boundary_batch_size", 64) # Default in DataLoader
        if num_adv_per_ifgsm_call > initial_X.size(0) : num_adv_per_ifgsm_call = initial_X.size(0)

        mock_adv_batch = torch.randn(num_adv_per_ifgsm_call, *self.data_shape)
        with patch.object(attack, '_generate_ifgsm_examples', return_value=mock_adv_batch) as mock_ifgsm, \
             patch.object(attack, 'store_adversarial_example') as mock_store_adv_ex:

            # Mock BaseAttack's query_target for labeling boundary data
            # Boundary data will be mock_adv_batch (or parts of it if budget is tight)
            # The number of boundary queries is self.num_boundary_queries
            mock_boundary_labels = torch.randint(0, self.num_classes, (min(mock_adv_batch.shape[0], self.num_boundary_queries),))
            
            with patch.object(attack, 'query_target', return_value=(mock_boundary_labels, None)) as mock_base_query:
                boundary_dataset = attack._generate_boundary_data(mock_temp_model, initial_dataset, self.num_boundary_queries)

                self.assertIsNotNone(boundary_dataset)
                # The number of samples in boundary_dataset should be min(num_adv_generated, num_boundary_queries_target)
                # mock_ifgsm is called (initial_X_size / batch_size) times.
                # Total generated is (initial_X_size / batch_size) * num_adv_per_ifgsm_call.
                # Here, mock_ifgsm returns one batch, so total generated is mock_adv_batch.shape[0]
                expected_boundary_samples = min(mock_adv_batch.shape[0], self.num_boundary_queries)
                self.assertEqual(len(boundary_dataset), expected_boundary_samples)

                mock_ifgsm.assert_called() # Should be called at least once
                
                # store_adversarial_example should be called for each generated adv example
                self.assertEqual(mock_store_adv_ex.call_count, mock_adv_batch.shape[0])

                # BaseAttack.query_target should be called for these boundary samples
                mock_base_query.assert_called_once()
                # Check that query_target was called with the generated adversarial examples (first batch)
                # and for the expected number of samples.
                self.assertTrue(torch.equal(mock_base_query.call_args[0][0], mock_adv_batch[:expected_boundary_samples]))


    def test_train_final_model(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        initial_dataset = TensorDataset(torch.randn(10, *self.data_shape), torch.randint(0, self.num_classes, (10,)))
        boundary_dataset = TensorDataset(torch.randn(5, *self.data_shape), torch.randint(0, self.num_classes, (5,)))

        attack._train_final_model(initial_dataset, boundary_dataset)
        
        self.assertIsInstance(attack.stolen_model, DummyTramerModel)
        # The stolen_model is a new instance of DummyTramerModel, its .train is a MagicMock
        attack.stolen_model.train.assert_called_once()
        call_args = attack.stolen_model.train.call_args[1]
        self.assertEqual(call_args['num_epochs'], attack.epochs_substitute)
        self.assertEqual(call_args['lr'], attack.lr_substitute)
        
        # Check dataset size for final training
        loader_arg = attack.stolen_model.train.call_args[0][0]
        self.assertEqual(len(loader_arg.dataset), len(initial_dataset) + len(boundary_dataset))


    @patch.object(TramerLineSearchAttack, '_collect_initial_data')
    @patch.object(TramerLineSearchAttack, '_train_temporary_model')
    @patch.object(TramerLineSearchAttack, '_generate_boundary_data')
    @patch.object(TramerLineSearchAttack, '_train_final_model')
    def test_perform_attack_flow(self, mock_train_final, mock_gen_boundary, mock_train_temp, mock_collect_initial):
        attack = TramerLineSearchAttack(**self.attack_args)

        # Setup mocks to return expected types/values
        mock_initial_dataset = TensorDataset(torch.randn(self.num_initial_queries, *self.data_shape), 
                                             torch.randint(0, self.num_classes, (self.num_initial_queries,)))
        mock_collect_initial.return_value = mock_initial_dataset
        
        mock_temp_model_instance = MagicMock(spec=DummyTramerModel)
        mock_train_temp.return_value = mock_temp_model_instance
        
        mock_boundary_dataset = TensorDataset(torch.randn(self.num_boundary_queries, *self.data_shape), 
                                              torch.randint(0, self.num_classes, (self.num_boundary_queries,)))
        mock_gen_boundary.return_value = mock_boundary_dataset

        attack._perform_attack()

        mock_collect_initial.assert_called_once_with(self.num_initial_queries)
        mock_train_temp.assert_called_once_with(mock_initial_dataset)
        mock_gen_boundary.assert_called_once_with(mock_temp_model_instance, mock_initial_dataset, self.num_boundary_queries)
        mock_train_final.assert_called_once_with(mock_initial_dataset, mock_boundary_dataset)
        self.mock_resource_manager_instance.optimize_memory.assert_called_once()


    def test_perform_attack_integration_like(self):
        # This is a more integrated test, less mocking of internal methods,
        # focusing on interactions with models and BaseAttack's query_target.
        args = self.attack_args.copy()
        # Reduce budget for faster test, e.g., initial 4, boundary 6
        args["total_budget"] = 10 
        args["initial_random_budget_fraction"] = 0.4 
        args["boundary_search_budget_fraction"] = 0.6
        
        num_initial = int(np.floor(args["total_budget"] * args["initial_random_budget_fraction"])) # 4
        num_boundary_target = args["total_budget"] - num_initial # 6
        
        attack = TramerLineSearchAttack(**args)

        # Mock BaseAttack.query_target for all labeling needs
        # Call 1: Initial data (num_initial samples)
        # Call 2: Boundary data (up to num_boundary_target samples)
        initial_labels = torch.randint(0, self.num_classes, (num_initial,))
        # _generate_ifgsm_examples will be called on initial_labels size batch
        # Let's assume batch size for IFGSM generation base points is small, e.g., num_initial itself
        # So, num_initial adversarial examples will be generated.
        # Then, num_boundary_target of these will be queried.
        boundary_labels = torch.randint(0, self.num_classes, (min(num_initial, num_boundary_target),)) 

        query_results = [(initial_labels, None), (boundary_labels, None)]
        
        # The substitute model class is DummyTramerModel, its train method is already a mock.
        # We need to inspect calls on the instances.
        
        # Mock the actual I-FGSM generation to simplify
        # It's called from _generate_boundary_data, uses the temporary model
        # The number of generated examples depends on the size of initial_dataset
        generated_adv_examples = torch.randn(num_initial, *self.data_shape) # Assume it generates from all initial data
        
        with patch.object(attack, 'query_target', side_effect=query_results) as mock_base_query_target, \
             patch.object(attack, '_generate_ifgsm_examples', return_value=generated_adv_examples) as mock_ifgsm, \
             patch.object(attack, 'store_adversarial_example') as mock_store_adv_ex:

            attack._perform_attack()

            # 1. Initial data collection & labeling
            self.assertEqual(mock_base_query_target.call_count, 2) # Once for initial, once for boundary
            # First call to query_target for initial data
            self.assertEqual(mock_base_query_target.call_args_list[0][0][0].shape[0], num_initial)
            
            # 2. Temporary model training
            # The temp model is instantiated inside _train_temporary_model.
            # Its `train` mock should have been called.
            # This requires inspecting the instance created. For simplicity, we trust it's called.
            # (A more complex setup could patch substitute_model_class to return a mock instance)

            # 3. Boundary data generation
            mock_ifgsm.assert_called_once() 
            # Check input to IFGSM was based on initial data
            self.assertEqual(mock_ifgsm.call_args[0][1].shape[0], num_initial) # Inputs to IFGSM
            
            # store_adversarial_example called for each generated adv example
            self.assertEqual(mock_store_adv_ex.call_count, generated_adv_examples.shape[0])


            # Second call to query_target for boundary data
            self.assertEqual(mock_base_query_target.call_args_list[1][0][0].shape[0], min(num_initial, num_boundary_target))

            # 4. Final model training
            # attack.stolen_model.train should be called.
            attack.stolen_model.train.assert_called_once()
            final_train_loader_arg = attack.stolen_model.train.call_args[0][0]
            expected_final_dataset_size = num_initial + min(num_initial, num_boundary_target)
            self.assertEqual(len(final_train_loader_arg.dataset), expected_final_dataset_size)
            
            # Check total query count from BaseAttack perspective
            self.assertEqual(attack.get_query_count(), expected_final_dataset_size)


    def test_get_attack_info(self):
        attack = TramerLineSearchAttack(**self.attack_args)
        info = attack.get_attack_info()
        
        self.assertIn('attack_specific_params', info)
        params = info['attack_specific_params']
        self.assertEqual(params['total_budget'], self.attack_args['total_budget'])
        self.assertEqual(params['temp_epochs_substitute'], self.attack_args['temp_epochs_substitute'])


if __name__ == '__main__':
    unittest.main()
