import unittest
from unittest.mock import MagicMock, patch, call, ANY
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.blackbox.papernot_attack import PapernotAttack
from models.interfaces.model_interface import ModelInterface
# Assuming core.resource_manager.ResourceManager can be mocked or a dummy version used

# A dummy model class for testing, similar to the one in test_base_attack
class DummyModel(ModelInterface):
    def __init__(self, device='cpu', model_name='dummy_model', input_dim=10, output_classes=2, loss_function='CrossEntropyLoss', **kwargs):
        super().__init__(device=device, **kwargs)
        self.model_name = model_name
        self._device = torch.device(device)
        self.model = nn.Linear(input_dim, output_classes) # Example simple model
        self.model.to(self._device)
        self.output_classes = output_classes
        self.loss_function = loss_function
        self.input_dim = input_dim # Store input_dim

    def predict(self, inputs: torch.Tensor, is_attacker_query: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = inputs.to(self._device)
        # Ensure inputs have the correct feature dimension
        if inputs.ndim > 1 and inputs.shape[1] != self.model.in_features:
             inputs = inputs[:, :self.model.in_features] # Naive fix, or ensure data matches
        
        with torch.no_grad():
            outputs = self.model(inputs)
        
        predictions = torch.argmax(outputs, dim=1)
        confidences = torch.softmax(outputs, dim=1)
        return predictions.cpu(), confidences.cpu()

    def evaluate(self, data_loader: DataLoader) -> float:
        return 90.0 # Dummy evaluation

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_model_info(self) -> dict:
        return {
            "model_name": self.model_name, 
            "architecture": "DummyArch",
            "output_classes": self.output_classes,
            "loss_function": self.loss_function,
            "input_shape": (self.input_dim,) # Add input_shape
        }

    def to(self, device: torch.device):
        self._device = device
        self.model.to(device)
        return self
    
    def train_model(self, train_loader: DataLoader, num_epochs: int, lr: float, criterion: nn.Module):
        # Simplified train method for the substitute model in Papernot
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        for epoch in range(num_epochs):
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self._device), labels.to(self._device)
                 # Ensure inputs have the correct feature dimension
                if inputs.ndim > 1 and inputs.shape[1] != self.model.in_features:
                    inputs = inputs[:, :self.model.in_features]
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                # For CrossEntropyLoss, model should output logits.
                # For NLLLoss, model should output log_softmax.
                # Assuming logits for CrossEntropyLoss.
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        self.model.eval()

    def is_classifier(self) -> bool:
        return True


class TestPapernotAttack(unittest.TestCase):

    def setUp(self):
        self.input_dim = 5
        self.num_classes = 3
        self.batch_size = 8

        self.mock_target_model = MagicMock(spec=DummyModel)
        self.mock_target_model.get_model_info.return_value = {
            'model_name': 'TestTargetModel', 
            'output_classes': self.num_classes, 
            'loss_function': 'CrossEntropyLoss',
            'input_shape': (self.input_dim,)
        }
        self.mock_target_model.device = torch.device('cpu')
        self.mock_target_model.is_classifier.return_value = True
        # Mock predict to return (predictions, confidences)
        # Ensure predictions are within num_classes
        dummy_preds = torch.randint(0, self.num_classes, (self.batch_size,))
        dummy_confs = torch.rand(self.batch_size, self.num_classes)
        self.mock_target_model.predict.return_value = (dummy_preds, dummy_confs)


        self.substitute_model_class = DummyModel
        self.substitute_model_args = {
            'input_dim': self.input_dim, 
            'output_classes': self.num_classes, 
            'model_name': 'TestSubstituteModel'
        }

        # Initial seed data
        self.seed_data = torch.randn(self.batch_size * 2, self.input_dim)
        self.initial_seed_loader = DataLoader(TensorDataset(self.seed_data), batch_size=self.batch_size)

        # Patch ResourceManager
        self.patcher_resource_manager = patch('attacks.base_attack.ResourceManager')
        self.mock_resource_manager_class = self.patcher_resource_manager.start()
        self.mock_resource_manager_instance = MagicMock()
        self.mock_resource_manager_instance.get_device.return_value = torch.device('cpu')
        self.mock_resource_manager_instance.to_device = lambda x: x # Pass through
        self.mock_resource_manager_class.return_value = self.mock_resource_manager_instance
        
        # Patch logger
        self.patcher_logger = patch('attacks.blackbox.papernot_attack.logger')
        self.mock_logger = self.patcher_logger.start()

        # Minimal args for PapernotAttack
        self.attack_args = {
            "target_model": self.mock_target_model,
            "substitute_model_class": self.substitute_model_class,
            "substitute_model_args": self.substitute_model_args,
            "initial_seed_loader": self.initial_seed_loader,
            "num_substitute_epochs": 1, # Keep low for testing
            "epochs_per_substitute_epoch": 1, # Keep low for testing
            "batch_size": self.batch_size,
            "device": "cpu"
        }

    def tearDown(self):
        self.patcher_resource_manager.stop()
        self.patcher_logger.stop()

    def test_initialization(self):
        attack = PapernotAttack(**self.attack_args)
        self.assertEqual(attack.num_substitute_epochs, 1)
        self.assertEqual(attack.epochs_per_substitute_epoch, 1)
        self.assertIsInstance(attack.substitute_loss_fn, nn.CrossEntropyLoss)
        self.assertEqual(attack.num_classes, self.num_classes)
        self.assertIsNone(attack.labeled_dataset)
        self.assertEqual(attack.batch_size, self.batch_size)
        self.mock_logger.info.assert_any_call(f"Initialized PapernotAttack targeting TestTargetModel "
                                              f"with substitute DummyModel on device cpu")


    def test_initialization_nllloss(self):
        self.mock_target_model.get_model_info.return_value['loss_function'] = 'NLLLoss'
        attack = PapernotAttack(**self.attack_args)
        self.assertIsInstance(attack.substitute_loss_fn, nn.NLLLoss)

    def test_initialization_value_errors(self):
        with self.assertRaisesRegex(ValueError, "Attack designed for classification models."):
            self.mock_target_model.is_classifier.return_value = False
            PapernotAttack(**self.attack_args)
        self.mock_target_model.is_classifier.return_value = True # Reset

        with self.assertRaisesRegex(ValueError, "Could not determine number of classes from target model info."):
            self.mock_target_model.get_model_info.return_value['output_classes'] = None
            PapernotAttack(**self.attack_args)
        self.mock_target_model.get_model_info.return_value['output_classes'] = self.num_classes # Reset


    @patch.object(DummyModel, 'train_model') # Patch train method of our DummyModel
    def test_perform_attack_single_epoch_no_augmentation_if_budget_exhausted_early(self, mock_sub_train):
        args = self.attack_args.copy()
        args["query_budget"] = self.batch_size // 2 # Very small budget, exhausted during initial query
        
        # Target model predict will be called for initial seed loader (2 batches)
        # We want it to successfully label the first few, then simulate budget exhaustion
        def mock_predict_budgeted(inputs, is_attacker_query):
            num_samples = inputs.shape[0]
            # Simulate that only a few can be queried before budget runs out
            if attack.queries_used + num_samples > attack.query_budget:
                can_query = attack.query_budget - attack.queries_used
                if can_query <= 0: # Budget already gone
                    return torch.tensor([]), torch.tensor([]) 
                
                preds = torch.randint(0, self.num_classes, (can_query,))
                confs = torch.rand(can_query, self.num_classes)
                # Important: The BaseAttack query_target will update query_count with inputs.size(0)
                # but only these 'can_query' are actually processed.
                # The Papernot _query_and_collect needs to handle this mismatch if it occurs.
                # For this test, _query_and_collect is mocked, so less of an issue here.
                return preds, confs
            else:
                preds = torch.randint(0, self.num_classes, (num_samples,))
                confs = torch.rand(num_samples, self.num_classes)
                return preds, confs

        self.mock_target_model.predict.side_effect = mock_predict_budgeted
        
        attack = PapernotAttack(**args)
        
        # Mock _query_and_collect to control labeled data and query counts precisely
        # Initial query: return some data but exhaust budget
        initial_labels = torch.randint(0, self.num_classes, (args["query_budget"],))
        initial_data_subset = self.seed_data[:args["query_budget"]]
        mock_initial_labeled_dataset = TensorDataset(initial_data_subset, initial_labels)

        def query_and_collect_side_effect(inputs_tensor):
            nonlocal mock_initial_labeled_dataset
            if attack.queries_used == 0: # First call (initial data)
                attack.queries_used += args["query_budget"] # Simulate queries used
                attack.query_count += args["query_budget"] # BaseAttack counter
                attack.budget_exhausted = True # Mark as exhausted
                return mock_initial_labeled_dataset
            else: # Subsequent calls (synthetic data) should return None due to budget
                attack.budget_exhausted = True
                return None

        with patch.object(attack, '_query_and_collect', side_effect=query_and_collect_side_effect) as mock_q_collect, \
             patch.object(attack, '_compute_jacobian_signs_batch', return_value=torch.randn(self.batch_size, self.input_dim)) as mock_jacobian:

            attack._perform_attack()

            # 1. Initial data collection
            # First call to _query_and_collect for initial seed data
            self.assertEqual(mock_q_collect.call_count, 1) # Only initial query, no synthetic due to budget
            
            # Check that the initial dataset was formed
            self.assertIsNotNone(attack.labeled_dataset)
            self.assertEqual(len(attack.labeled_dataset), args["query_budget"])
            
            # 2. Substitute model training
            # mock_sub_train is the mock for DummyModel.train_model
            mock_sub_train.assert_called_once() # Called once for the initial data
            # Check arguments of train_model
            train_loader_arg = mock_sub_train.call_args[0][0]
            self.assertIsInstance(train_loader_arg, DataLoader)
            self.assertEqual(len(train_loader_arg.dataset), args["query_budget"])
            self.assertEqual(mock_sub_train.call_args[1]['num_epochs'], attack.epochs_per_substitute_epoch)
            
            # 3. Jacobian augmentation should not happen if budget is exhausted
            mock_jacobian.assert_not_called()
            self.mock_logger.warning.assert_any_call(f"Budget exhausted before epoch 1. Stopping.")


    @patch.object(DummyModel, 'train_model')
    def test_perform_attack_full_run_mocked_components(self, mock_sub_train):
        args = self.attack_args.copy()
        args["num_substitute_epochs"] = 2 
        args["query_budget"] = (self.batch_size * 2) + (self.batch_size * args["num_substitute_epochs"]) # Enough for initial + 2 augmentations
        
        attack = PapernotAttack(**args)

        # --- Mocking internal methods ---
        # 1. _query_and_collect
        # Initial call: labels for self.seed_data (2 batches)
        initial_labels1 = torch.randint(0, self.num_classes, (self.batch_size,))
        initial_labels2 = torch.randint(0, self.num_classes, (self.batch_size,))
        
        # Synthetic calls: labels for augmented data (1 batch per epoch)
        synthetic_labels1 = torch.randint(0, self.num_classes, (self.batch_size,))
        synthetic_labels2 = torch.randint(0, self.num_classes, (self.batch_size,))

        # Keep track of inputs to _query_and_collect
        collected_inputs = []

        def query_and_collect_side_effect(inputs_tensor):
            collected_inputs.append(inputs_tensor.clone().cpu())
            num_queried = inputs_tensor.size(0)
            attack.queries_used += num_queried
            attack.query_count += num_queried # BaseAttack counter

            if mock_q_collect.call_count == 1: # Initial data query
                # Simulate combining batches if initial_seed_loader has multiple
                # Here, self.seed_data is queried at once by _perform_attack before _query_and_collect
                all_initial_labels = torch.cat([initial_labels1, initial_labels2])
                # Ensure we only return labels for the exact inputs given
                return TensorDataset(inputs_tensor.cpu(), all_initial_labels[:inputs_tensor.size(0)].cpu())
            elif mock_q_collect.call_count == 2: # First synthetic batch
                return TensorDataset(inputs_tensor.cpu(), synthetic_labels1.cpu())
            elif mock_q_collect.call_count == 3: # Second synthetic batch
                return TensorDataset(inputs_tensor.cpu(), synthetic_labels2.cpu())
            return None # Should not happen with current budget

        # 2. _compute_jacobian_signs_batch
        # Returns dummy sign tensors. One batch of synthetic data per epoch.
        mock_jacobian_signs_epoch1 = torch.sign(torch.randn(self.batch_size, self.input_dim))
        mock_jacobian_signs_epoch2 = torch.sign(torch.randn(self.batch_size, self.input_dim))
        
        # Side effect for store_adversarial_example
        # The substitute model (self.stolen_model) is a DummyModel instance.
        # We need its predict method to be callable.
        # The actual DummyModel.predict will be used.

        with patch.object(attack, '_query_and_collect', side_effect=query_and_collect_side_effect) as mock_q_collect, \
             patch.object(attack, '_compute_jacobian_signs_batch', side_effect=[mock_jacobian_signs_epoch1, mock_jacobian_signs_epoch2]) as mock_jacobian, \
             patch.object(attack, 'store_adversarial_example') as mock_store_adv_ex:

            attack._perform_attack()

            # --- Assertions ---
            # 1. _query_and_collect calls
            # Expected: 1 for initial data + 1 for each num_substitute_epochs
            self.assertEqual(mock_q_collect.call_count, 1 + args["num_substitute_epochs"])
            
            # Check inputs to _query_and_collect
            # Call 0: initial seed data
            self.assertTrue(torch.equal(collected_inputs[0], self.seed_data))
            # Call 1: synthetic data from epoch 1
            #   Base for this synthetic data is the initial seed data.
            #   Jacobian applied to self.seed_data (or rather, its labeled version)
            expected_synthetic_base_e1 = self.seed_data # Since it's the only data after initial query
            expected_synthetic_e1 = expected_synthetic_base_e1 + attack.jacobian_step_size * mock_jacobian_signs_epoch1.repeat(2,1) # seed_data has 2 batches
            expected_synthetic_e1 = torch.clamp(expected_synthetic_e1, attack.data_range[0], attack.data_range[1])
            self.assertTrue(torch.allclose(collected_inputs[1], expected_synthetic_e1, atol=1e-5))

            # Call 2: synthetic data from epoch 2
            #   Base is now initial_seed_data + synthetic_data_from_epoch1
            combined_data_after_e1 = torch.cat((self.seed_data, expected_synthetic_e1), dim=0)
            expected_synthetic_base_e2 = combined_data_after_e1
            # The jacobian is computed batch-wise. Here, jacobian mock returns for one batch.
            # The augmentation loop in papernot iterates over batches of current_inputs.
            # So mock_jacobian_signs_epoch2 (size batch_size, input_dim) is applied to each batch of expected_synthetic_base_e2
            # For simplicity, let's assume augmentation_base_loader had 1 batch for jacobian computation for this check.
            # This part is tricky to assert precisely without running the full loop.
            # Let's focus on the size of collected_inputs[2]
            self.assertEqual(collected_inputs[2].shape[0], combined_data_after_e1.shape[0])


            # 2. Substitute model training (mock_sub_train)
            self.assertEqual(mock_sub_train.call_count, args["num_substitute_epochs"])
            # Epoch 1 training data: initial seed data
            loader_e1 = mock_sub_train.call_args_list[0][0][0]
            self.assertEqual(len(loader_e1.dataset), self.seed_data.size(0))
            # Epoch 2 training data: initial seed data + synthetic from epoch 1
            loader_e2 = mock_sub_train.call_args_list[1][0][0]
            self.assertEqual(len(loader_e2.dataset), self.seed_data.size(0) + expected_synthetic_e1.size(0))


            # 3. Jacobian computation
            self.assertEqual(mock_jacobian.call_count, args["num_substitute_epochs"] * (self.seed_data.size(0) // self.batch_size) ) # Called for each batch of current_inputs in each epoch
            # Check inputs to _compute_jacobian_signs_batch for the first call of the first epoch
            # Inputs should be the first batch of the initial labeled dataset
            first_batch_initial_data = attack.resource_manager.to_device(self.labeled_dataset.tensors[0][:self.batch_size])
            self.assertTrue(torch.equal(mock_jacobian.call_args_list[0][0][0], first_batch_initial_data))


            # 4. store_adversarial_example calls
            # Called for each sample in each generated synthetic batch
            total_synthetic_samples = mock_jacobian_signs_epoch1.size(0) * (self.seed_data.size(0) // self.batch_size) + \
                                      mock_jacobian_signs_epoch2.size(0) * ((self.seed_data.size(0) + expected_synthetic_e1.size(0)) // self.batch_size)

            self.assertEqual(mock_store_adv_ex.call_count, total_synthetic_samples)
            first_adv_ex_call_args = mock_store_adv_ex.call_args_list[0][1]
            self.assertTrue(torch.is_tensor(first_adv_ex_call_args['original_image']))
            self.assertTrue(torch.is_tensor(first_adv_ex_call_args['adversarial_image']))
            self.assertIn('epsilon', first_adv_ex_call_args)
            self.assertEqual(first_adv_ex_call_args['epsilon'], attack.jacobian_step_size)


            # 5. Final Labeled Dataset Size
            self.assertIsNotNone(attack.labeled_dataset)
            expected_total_samples = self.seed_data.size(0) + expected_synthetic_e1.size(0) + collected_inputs[2].size(0)
            self.assertEqual(len(attack.labeled_dataset), expected_total_samples)
            
            # 6. Query Count
            self.assertEqual(attack.queries_used, expected_total_samples) # Queries for initial + all synthetic

    def test_query_and_collect_basic(self):
        attack = PapernotAttack(**self.attack_args)
        test_inputs = torch.randn(self.batch_size, self.input_dim)
        
        # Mock target model's predict
        expected_labels = torch.randint(0, self.num_classes, (self.batch_size,))
        self.mock_target_model.predict.return_value = (expected_labels, None)
        
        dataset = attack._query_and_collect(test_inputs)
        
        self.assertIsNotNone(dataset)
        self.assertEqual(len(dataset), self.batch_size)
        self.assertTrue(torch.equal(dataset.tensors[0], test_inputs.cpu()))
        self.assertTrue(torch.equal(dataset.tensors[1], expected_labels.cpu()))
        self.assertEqual(attack.queries_used, self.batch_size)
        self.assertEqual(attack.query_count, self.batch_size) # From BaseAttack
        self.mock_target_model.predict.assert_called_once()
        # Check that inputs to predict were on the correct device (mock_resource_manager.to_device)
        # BaseAttack.query_target handles to_device, which is mocked here.
        # So predict is called with whatever query_target passes.


    def test_query_and_collect_with_budget(self):
        args = self.attack_args.copy()
        args["query_budget"] = self.batch_size // 2
        attack = PapernotAttack(**args)
        
        test_inputs = torch.randn(self.batch_size, self.input_dim) # Request more than budget
        
        expected_labels = torch.randint(0, self.num_classes, (args["query_budget"],))
        # Target model will only be queried for budget number of samples
        self.mock_target_model.predict.return_value = (expected_labels, None) 
        
        dataset = attack._query_and_collect(test_inputs)
        
        self.assertIsNotNone(dataset)
        self.assertEqual(len(dataset), args["query_budget"])
        self.assertTrue(torch.equal(dataset.tensors[0], test_inputs[:args["query_budget"]].cpu()))
        self.assertTrue(torch.equal(dataset.tensors[1], expected_labels.cpu()))
        self.assertEqual(attack.queries_used, args["query_budget"])
        self.assertTrue(attack.budget_exhausted)
        # predict should be called with only the budgeted number of samples
        self.mock_target_model.predict.assert_called_once()
        call_args_inputs = self.mock_target_model.predict.call_args[0][0]
        self.assertEqual(call_args_inputs.shape[0], args["query_budget"])


    def test_query_and_collect_budget_exhausted_at_entry(self):
        args = self.attack_args.copy()
        args["query_budget"] = 10
        attack = PapernotAttack(**args)
        attack.queries_used = 10 # Budget already used up
        attack.budget_exhausted = True
        
        test_inputs = torch.randn(self.batch_size, self.input_dim)
        dataset = attack._query_and_collect(test_inputs)
        
        self.assertIsNone(dataset)
        self.mock_target_model.predict.assert_not_called()
        self.mock_logger.warning.assert_called_with("Query budget exhausted. Cannot query for new labels.")


    def test_compute_jacobian_signs_batch(self):
        attack = PapernotAttack(**self.attack_args)
        # The actual substitute model is a DummyModel instance
        sub_model_nn = attack.stolen_model.model 
        sub_model_nn.eval() # Ensure it's in eval mode for jacobian

        test_inputs = torch.randn(self.batch_size, self.input_dim, requires_grad=True).to(attack.device)
        # Ensure labels are within the valid range for the number of classes
        test_labels = torch.randint(0, self.num_classes, (self.batch_size,)).to(attack.device)

        # Manually compute expected signs for a simple case if possible, or just check properties
        # For nn.Linear, J_ij = w_ij if activation is linear. Here, it's output for specific class.
        # We are interested in d(Output_class_k) / d(Input_j) where k is test_labels[i]

        # Example: make weights and biases of the linear layer fixed for predictable gradients
        with torch.no_grad():
            sub_model_nn.weight.data.fill_(0.5)
            sub_model_nn.bias.data.fill_(0.1)
        
        # Make a copy of inputs for the backward pass, as it might be modified.
        inputs_for_backward = test_inputs.clone().detach().requires_grad_(True)

        signs = attack._compute_jacobian_signs_batch(inputs_for_backward, test_labels)
        
        self.assertEqual(signs.shape, test_inputs.shape)
        self.assertTrue(torch.all((signs == 1) | (signs == -1) | (signs == 0)))
        
        # More detailed check:
        # For each sample in the batch, compute gradient of relevant output wrt input
        expected_signs_list = []
        sub_model_nn.zero_grad() # Zero gradients on the model itself
        
        for i in range(self.batch_size):
            sample_input = test_inputs[i:i+1].clone().detach().requires_grad_(True)
            output = sub_model_nn(sample_input)
            relevant_output = output[0, test_labels[i]]
            
            # Zero any existing grads on sample_input before backward
            if sample_input.grad is not None:
                sample_input.grad.zero_()

            relevant_output.backward()
            expected_signs_list.append(torch.sign(sample_input.grad.squeeze()).cpu())
            
        expected_signs_tensor = torch.stack(expected_signs_list)
        self.assertTrue(torch.equal(signs.cpu(), expected_signs_tensor))
        self.assertFalse(inputs_for_backward.requires_grad) # Should be reset


    def test_get_attack_info(self):
        attack = PapernotAttack(**self.attack_args)
        attack.queries_used = 100
        info = attack.get_attack_info()
        
        self.assertIn('attack_specific_params', info)
        params = info['attack_specific_params']
        self.assertEqual(params['num_substitute_epochs'], self.attack_args['num_substitute_epochs'])
        self.assertEqual(params['jacobian_step_size'], attack.jacobian_step_size) # Default or set
        self.assertEqual(params['queries_used'], 100)


if __name__ == '__main__':
    unittest.main()
