import unittest
from unittest.mock import MagicMock, patch, call, ANY
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset

from attacks.blackbox.prada_attack import PradaAttack
from models.interfaces.model_interface import ModelInterface
# Assuming core.resource_manager.ResourceManager can be mocked or a dummy version used

# A dummy model class for testing, similar to the one in test_base_attack & test_papernot
class DummyPradaModel(ModelInterface):
    def __init__(self, device='cpu', model_name='dummy_prada_model', input_dim=10, output_classes=2, loss_function='CrossEntropyLoss', cv_batch_size=32, batch_size=32, **kwargs):
        super().__init__(device=device, **kwargs)
        self.model_name = model_name
        self._device = torch.device(device)
        # Ensure the model is an nn.Module instance
        self.model = nn.Linear(input_dim, output_classes) 
        self.model.to(self._device)
        
        self.output_classes = output_classes
        self.loss_function = loss_function
        self.input_dim = input_dim
        self.cv_batch_size = cv_batch_size # for CV dataloader
        self.batch_size = batch_size # for main training dataloader

        # Mock methods that would be called by PRADA
        self.train = MagicMock(side_effect=self._mock_train_method)
        self.evaluate = MagicMock(return_value=75.0) # Default CV accuracy


    def _mock_train_method(self, train_loader: DataLoader, num_epochs: int, lr: float, verbose: int = 0):
        # Simulate training, can add more logic if needed for specific tests
        # For now, just acknowledge the call.
        # print(f"Mock train called with: epochs={num_epochs}, lr={lr}, loader_len={len(train_loader.dataset)}")
        pass

    def predict(self, inputs: torch.Tensor, is_attacker_query: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = inputs.to(self._device)
        # Ensure inputs have the correct feature dimension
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
            "architecture": "DummyPradaArch",
            "output_classes": self.output_classes,
            "loss_function": self.loss_function,
            "input_shape": (self.input_dim,)
        }

    def to(self, device: torch.device):
        self._device = device
        if isinstance(self.model, nn.Module): # Ensure model is an nn.Module before calling to()
            self.model.to(device)
        return self
    
    def is_classifier(self) -> bool: # Though not directly used by PRADA, BaseAttack might use it
        return True


class TestPradaAttack(unittest.TestCase):

    def setUp(self):
        self.input_dim = 5
        self.num_classes = 3
        self.seed_batch_size = 8
        self.substitute_batch_size = 16 # Different from seed_bs for clarity

        self.mock_target_model = MagicMock(spec=DummyPradaModel)
        self.mock_target_model.get_model_info.return_value = {
            'model_name': 'TestTargetModel', 
            'output_classes': self.num_classes, 
            'loss_function': 'CrossEntropyLoss',
            'input_shape': (self.input_dim,)
        }
        self.mock_target_model.device = torch.device('cpu')
        # Mock predict for target model: return (predictions, confidences)
        # Ensure predictions are within num_classes for any batch size
        self.mock_target_model.predict.side_effect = lambda inputs, is_attacker_query=False: \
            (torch.randint(0, self.num_classes, (inputs.shape[0],)), 
             torch.rand(inputs.shape[0], self.num_classes))


        self.substitute_model_class = DummyPradaModel # Use our mockable DummyPradaModel
        self.substitute_model_args = {
            'input_dim': self.input_dim, 
            'output_classes': self.num_classes, 
            'model_name': 'TestSubstituteModel',
            'batch_size': self.substitute_batch_size, # For main training
            'cv_batch_size': self.seed_batch_size # For CV
        }

        # Initial seed data
        self.seed_data_X = torch.randn(self.seed_batch_size * 2, self.input_dim)
        self.seed_data_Y = torch.randint(0, self.num_classes, (self.seed_batch_size*2,)) # Dummy Y for loader
        self.initial_seed_loader = DataLoader(TensorDataset(self.seed_data_X, self.seed_data_Y), batch_size=self.seed_batch_size)

        # Patch ResourceManager
        self.patcher_resource_manager = patch('attacks.base_attack.ResourceManager')
        self.mock_resource_manager_class = self.patcher_resource_manager.start()
        self.mock_resource_manager_instance = MagicMock()
        self.mock_resource_manager_instance.get_device.return_value = torch.device('cpu')
        self.mock_resource_manager_instance.to_device = lambda x: x # Pass through
        self.mock_resource_manager_class.return_value = self.mock_resource_manager_instance
        
        # Patch loggers
        self.patcher_prada_logger = patch('attacks.blackbox.prada_attack.logger')
        self.mock_prada_logger = self.patcher_prada_logger.start()
        
        # Patch targeted_mifgsm_attack utility
        self.patcher_mifgsm = patch('attacks.blackbox.prada_attack.targeted_mifgsm_attack')
        self.mock_mifgsm_attack = self.patcher_mifgsm.start()
        # Default: return input slightly perturbed (ensure it's on CPU like other data processing steps before device transfer)
        self.mock_mifgsm_attack.side_effect = lambda model, loss_fn, x, target_labels, eps, alpha, steps, decay, data_range, device: \
            (x + torch.randn_like(x) * 0.01).clamp(data_range[0], data_range[1]).cpu()


        # Patch gp_minimize
        self.patcher_gp_minimize = patch('attacks.blackbox.prada_attack.gp_minimize')
        self.mock_gp_minimize = self.patcher_gp_minimize.start()
        # Default: return some fixed best params and a dummy result object
        self.dummy_gp_result = MagicMock()
        self.dummy_gp_result.x = [0.001, 20] # lr, epochs
        self.dummy_gp_result.fun = -70.0 # Negative of best accuracy
        self.mock_gp_minimize.return_value = self.dummy_gp_result


        # Minimal args for PradaAttack
        self.prada_attack_args = {
            "target_model": self.mock_target_model,
            "substitute_model_class": self.substitute_model_class,
            "substitute_model_args": self.substitute_model_args,
            "initial_seed_loader": self.initial_seed_loader,
            "num_duplication_rounds": 1, # Low for testing
            "hyperparam_search_budget": 1, # Low for testing, to trigger one call to _cv_search_objective via gp_minimize
            "cv_folds": 2, # Low for testing
            "device": "cpu",
            "expansion_factor": 2, # Generate 2 synthetic samples per original
        }

    def tearDown(self):
        self.patcher_resource_manager.stop()
        self.patcher_prada_logger.stop()
        self.patcher_mifgsm.stop()
        self.patcher_gp_minimize.stop()

    def test_initialization(self):
        attack = PradaAttack(**self.prada_attack_args)
        self.assertEqual(attack.num_duplication_rounds, 1)
        self.assertEqual(attack.hyperparam_search_budget, 1)
        self.assertIsInstance(attack.substitute_loss_fn, nn.CrossEntropyLoss)
        self.assertEqual(attack.num_classes, self.num_classes)
        self.assertIsNone(attack.labeled_dataset)
        self.assertIsNone(attack.best_hyperparams)
        self.mock_prada_logger.info.assert_any_call(f"Initialized PRADA_Attack targeting TestTargetModel "
                                                    f"with substitute DummyPradaModel on device cpu")

    def test_initialization_nllloss(self):
        self.mock_target_model.get_model_info.return_value['loss_function'] = 'NLLLoss'
        attack = PradaAttack(**self.prada_attack_args)
        self.assertIsInstance(attack.substitute_loss_fn, nn.NLLLoss)

    def test_initialization_unsupported_loss(self):
        self.mock_target_model.get_model_info.return_value['loss_function'] = 'MSELoss'
        with self.assertRaisesRegex(ValueError, "Unsupported loss function: MSELoss"):
            PradaAttack(**self.prada_attack_args)

    def test_initialization_no_output_classes(self):
        self.mock_target_model.get_model_info.return_value['output_classes'] = None
        with self.assertRaisesRegex(ValueError, "Could not determine number of classes from target model info."):
            PradaAttack(**self.prada_attack_args)
    
    def test_query_target_model_for_labels_basic(self):
        attack = PradaAttack(**self.prada_attack_args)
        unlabeled_data = torch.randn(5, self.input_dim)
        
        # BaseAttack.query_target is used internally by PRADA's query method
        # Let BaseAttack's mock handle the device movement and return value
        mock_base_predictions = torch.randint(0, self.num_classes, (5,))
        mock_base_confidences = torch.rand(5, self.num_classes)
        
        # We need to mock query_target from BaseAttack, which PradaAttack calls
        with patch.object(attack, 'query_target', return_value=(mock_base_predictions, mock_base_confidences)) as mock_base_query_target:
            dataset = attack._query_target_model_for_labels(unlabeled_data)

            self.assertIsNotNone(dataset)
            self.assertEqual(len(dataset), 5)
            self.assertTrue(torch.equal(dataset.tensors[0], unlabeled_data.cpu()))
            self.assertTrue(torch.equal(dataset.tensors[1], mock_base_predictions.cpu()))
            
            mock_base_query_target.assert_called_once()
            # Check that the inputs to the base query_target were the ones we passed (after CPU conversion)
            self.assertTrue(torch.equal(mock_base_query_target.call_args[0][0], unlabeled_data.cpu()))
            
            self.assertEqual(attack.queries_used_by_prada, 5)
            self.assertEqual(attack.get_query_count(), 5) # BaseAttack counter updated by its query_target


    def test_query_target_model_for_labels_budget_exhaustion(self):
        args = self.prada_attack_args.copy()
        args["query_budget"] = 3 # Total budget for BaseAttack
        attack = PradaAttack(**args)
        
        unlabeled_data = torch.randn(10, self.input_dim) # Try to query more than budget
        
        mock_base_predictions = torch.randint(0, self.num_classes, (3,)) # Only 3 should be processed
        mock_base_confidences = torch.rand(3, self.num_classes)

        with patch.object(attack, 'query_target', return_value=(mock_base_predictions, mock_base_confidences)) as mock_base_query_target:
            dataset = attack._query_target_model_for_labels(unlabeled_data)
            
            self.assertIsNotNone(dataset)
            self.assertEqual(len(dataset), 3) # Only 3 samples due to budget
            self.assertTrue(torch.equal(dataset.tensors[0], unlabeled_data[:3].cpu()))
            self.assertTrue(torch.equal(dataset.tensors[1], mock_base_predictions.cpu()))
            
            mock_base_query_target.assert_called_once()
            # Base query_target should be called with only 3 samples
            self.assertEqual(mock_base_query_target.call_args[0][0].shape[0], 3)

            self.assertEqual(attack.queries_used_by_prada, 3)
            self.assertEqual(attack.get_query_count(), 3)
            self.assertTrue(attack.budget_exhausted_by_prada)
            self.mock_prada_logger.warning.assert_called_once() # For querying fewer samples


    def test_cv_search_objective(self):
        attack = PradaAttack(**self.prada_attack_args)
        # Populate labeled_dataset for CV
        initial_labels = torch.randint(0, self.num_classes, (self.seed_data_X.size(0),))
        attack.labeled_dataset = TensorDataset(self.seed_data_X, initial_labels)

        # Mock the substitute model's evaluate method to return different accuracies for different params
        def mock_evaluate_dynamic(loader):
            # Simulate dependency on lr or epochs if needed for more complex test
            # For now, just return a fixed value from the DummyPradaModel's mock
            return DummyPradaModel().evaluate(loader) 

        # The DummyPradaModel class itself is used, its 'evaluate' is already a mock.
        # We need to ensure that when DummyPradaModel is instantiated within _cv_search_objective,
        # its evaluate mock is used.
        
        test_lr = 0.005
        test_epochs = 15
        
        # The DummyPradaModel's evaluate is already MagicMock(return_value=75.0)
        # So, each fold should give 75.0
        expected_avg_accuracy = 75.0
        
        neg_avg_accuracy = attack._cv_search_objective([test_lr, test_epochs])

        self.assertEqual(neg_avg_accuracy, -expected_avg_accuracy)
        
        # Check that DummyPradaModel.train and DummyPradaModel.evaluate were called per fold
        # The train method is on the *instance* of DummyPradaModel
        # We need to check the calls on the class's mock if we want to count total calls to train/evaluate
        # This is tricky because new instances are created in loop.
        # Instead, let's check logger messages for CV results.
        self.mock_prada_logger.debug.assert_any_call(f"  CV result for lr={test_lr:.6f}, epochs={test_epochs}: Avg Accuracy = {expected_avg_accuracy:.2f}%")


    def test_resolve_hyperparameters(self):
        attack = PradaAttack(**self.prada_attack_args)
        attack.labeled_dataset = TensorDataset(self.seed_data_X, torch.randint(0, self.num_classes, (self.seed_data_X.size(0),))) # Dummy dataset

        # gp_minimize is already mocked in setUp to return self.dummy_gp_result
        attack._resolve_hyperparameters()

        self.mock_gp_minimize.assert_called_once()
        self.assertEqual(attack.best_hyperparams['lr'], self.dummy_gp_result.x[0])
        self.assertEqual(attack.best_hyperparams['epochs'], self.dummy_gp_result.x[1])
        self.mock_prada_logger.info.assert_any_call(f"Best hyperparameters found: LR={self.dummy_gp_result.x[0]:.6f}, Epochs={self.dummy_gp_result.x[1]}")


    def test_create_synthetic_samples_t_rnd(self):
        attack = PradaAttack(**self.prada_attack_args)
        # Need a trained stolen_model (substitute) and a labeled_dataset
        attack.stolen_model = self.substitute_model_class(**self.substitute_model_args)
        attack.stolen_model.model.eval() # Ensure it's in eval mode
        
        initial_labels = torch.randint(0, self.num_classes, (self.seed_data_X.size(0),))
        attack.labeled_dataset = TensorDataset(self.seed_data_X, initial_labels)
        
        # Configure mock_mifgsm_attack (already patched in setUp)
        # It returns (x + randn*0.01) by default
        
        num_initial_samples = len(attack.labeled_dataset)
        expected_synthetic_samples = num_initial_samples * attack.expansion_factor
        
        # Patch store_adversarial_example from BaseAttack
        with patch.object(attack, 'store_adversarial_example') as mock_store_adv_ex:
            synthetic_samples = attack._create_synthetic_samples_t_rnd()

            self.assertIsNotNone(synthetic_samples)
            # Note: if num_classes is small, expansion_factor might not be reached for all samples
            # For num_classes=3, expansion_factor=2, each original sample has 2 other classes to target.
            # So, num_initial_samples * expansion_factor should be generated.
            self.assertEqual(synthetic_samples.shape[0], expected_synthetic_samples)
            
            self.mock_mifgsm_attack.assert_called()
            self.assertEqual(self.mock_mifgsm_attack.call_count, expected_synthetic_samples)
            
            # Check args of first call to mifgsm_attack
            first_call_args = self.mock_mifgsm_attack.call_args_list[0][1]
            self.assertEqual(first_call_args['eps'], attack.epsilon_mifgsm)
            self.assertEqual(first_call_args['steps'], attack.num_iter_mifgsm)
            self.assertTrue(torch.is_tensor(first_call_args['x'])) # Original sample
            self.assertTrue(torch.is_tensor(first_call_args['target_labels'])) # Target class for FGSM

            # Check store_adversarial_example calls
            self.assertEqual(mock_store_adv_ex.call_count, expected_synthetic_samples)
            first_store_call_args = mock_store_adv_ex.call_args_list[0][1]
            self.assertTrue(torch.is_tensor(first_store_call_args['original_image']))
            self.assertTrue(torch.is_tensor(first_store_call_args['adversarial_image']))
            self.assertIn('target_class', first_store_call_args)


    @patch.object(PradaAttack, '_resolve_hyperparameters') # Mock HP search
    @patch.object(PradaAttack, '_create_synthetic_samples_t_rnd') # Mock synthetic generation
    def test_perform_attack_main_flow(self, mock_create_synthetic, mock_resolve_hp):
        args = self.prada_attack_args.copy()
        args["num_duplication_rounds"] = 1 
        attack = PradaAttack(**args)

        # --- Mock setup ---
        # 1. _resolve_hyperparameters:
        def resolve_hp_side_effect():
            attack.best_hyperparams = {'lr': 0.01, 'epochs': 10}
        mock_resolve_hp.side_effect = resolve_hp_side_effect

        # 2. _create_synthetic_samples_t_rnd:
        # Returns a batch of synthetic data. Size based on expansion_factor.
        num_initial_samples = self.seed_data_X.size(0)
        num_synthetic_per_round = num_initial_samples * args["expansion_factor"]
        mock_synthetic_data = torch.randn(num_synthetic_per_round, self.input_dim)
        mock_create_synthetic.return_value = mock_synthetic_data
        
        # 3. BaseAttack.query_target (called by _query_target_model_for_labels)
        # First call for initial data, second for synthetic data
        initial_query_labels = torch.randint(0, self.num_classes, (num_initial_samples,))
        synthetic_query_labels = torch.randint(0, self.num_classes, (num_synthetic_per_round,))
        
        mock_base_query_results = [
            (initial_query_labels, None),
            (synthetic_query_labels, None)
        ]
        
        # The substitute model's train method is already a mock on DummyPradaModel class
        # We can inspect `attack.stolen_model.train.mock_calls`
        
        with patch.object(attack, 'query_target', side_effect=mock_base_query_results) as mock_base_query_target:
            attack._perform_attack()

            # --- Assertions ---
            # 1. Initial data labeling
            self.assertIsNotNone(attack.labeled_dataset)
            self.assertEqual(len(attack.labeled_dataset), num_initial_samples)
            self.assertTrue(torch.equal(attack.labeled_dataset.tensors[0], self.seed_data_X))
            self.assertTrue(torch.equal(attack.labeled_dataset.tensors[1], initial_query_labels))
            # query_target called once for initial data
            self.assertEqual(mock_base_query_target.call_args_list[0][0][0].shape[0], num_initial_samples)


            # 2. Hyperparameter resolution
            mock_resolve_hp.assert_called_once()
            self.assertIsNotNone(attack.best_hyperparams)

            # 3. Initial substitute training
            # attack.stolen_model is an instance of DummyPradaModel, its .train is a MagicMock
            self.assertGreaterEqual(attack.stolen_model.train.call_count, 1)
            initial_train_call = attack.stolen_model.train.call_args_list[0]
            self.assertEqual(initial_train_call[1]['num_epochs'], attack.best_hyperparams['epochs'])
            self.assertEqual(initial_train_call[1]['lr'], attack.best_hyperparams['lr'])
            initial_train_loader_arg = initial_train_call[0][0]
            self.assertEqual(len(initial_train_loader_arg.dataset), num_initial_samples)


            # 4. Duplication round
            # 4a. Synthetic sample creation
            mock_create_synthetic.assert_called_once()
            
            # 4b. Labeling synthetic samples
            # query_target called again for synthetic data
            self.assertEqual(mock_base_query_target.call_args_list[1][0][0].shape[0], num_synthetic_per_round)
            
            # 4c. Dataset augmentation
            expected_total_samples_after_round1 = num_initial_samples + num_synthetic_per_round
            self.assertEqual(len(attack.labeled_dataset), expected_total_samples_after_round1)
            
            # 4d. Retraining
            self.assertEqual(attack.stolen_model.train.call_count, 1 + args["num_duplication_rounds"])
            retrain_call = attack.stolen_model.train.call_args_list[1] # Second call to train
            self.assertEqual(retrain_call[1]['num_epochs'], attack.best_hyperparams['epochs'])
            retrain_loader_arg = retrain_call[0][0]
            self.assertEqual(len(retrain_loader_arg.dataset), expected_total_samples_after_round1)

            # Total queries
            self.assertEqual(attack.get_query_count(), num_initial_samples + num_synthetic_per_round)


    def test_perform_attack_budget_exhausts_during_duplication_labeling(self):
        args = self.prada_attack_args.copy()
        args["num_duplication_rounds"] = 1
        num_initial_samples = self.seed_data_X.size(0)
        num_synthetic_per_round = num_initial_samples * args["expansion_factor"]
        
        # Budget: enough for initial + half of synthetic
        args["query_budget"] = num_initial_samples + (num_synthetic_per_round // 2)
        
        attack = PradaAttack(**args)

        # Mocks for HP search and synthetic creation
        attack.best_hyperparams = {'lr': 0.01, 'epochs': 10} # Pre-set
        mock_synthetic_data = torch.randn(num_synthetic_per_round, self.input_dim)

        # Mock query_target from BaseAttack
        initial_query_labels = torch.randint(0, self.num_classes, (num_initial_samples,))
        # Only half of synthetic will be labeled
        synthetic_query_labels_budgeted = torch.randint(0, self.num_classes, (num_synthetic_per_round // 2,))

        # query_target will be called with full synthetic batch, but should only return labels for budgeted part.
        # This is handled by _query_target_model_for_labels trimming the input to query_target.
        
        # Side effect for query_target:
        # 1. Initial query (full size)
        # 2. Synthetic query (budgeted size)
        def query_target_side_effect(inputs, is_attacker_query=False):
            if mock_base_query_target.call_count == 1: # Initial query
                return (initial_query_labels, None)
            elif mock_base_query_target.call_count == 2: # Synthetic query
                 # inputs here should already be trimmed by _query_target_model_for_labels
                self.assertEqual(inputs.shape[0], num_synthetic_per_round // 2)
                return (synthetic_query_labels_budgeted, None)
            return (torch.tensor([]), torch.tensor([])) # Should not happen

        with patch.object(attack, '_resolve_hyperparameters'), \
             patch.object(attack, '_create_synthetic_samples_t_rnd', return_value=mock_synthetic_data), \
             patch.object(attack, 'query_target', side_effect=query_target_side_effect) as mock_base_query_target:
            
            attack._perform_attack()

            # Initial training should happen
            self.assertGreaterEqual(attack.stolen_model.train.call_count, 1)
            
            # Synthetic data created
            self.assertTrue(attack._create_synthetic_samples_t_rnd.called)
            
            # Labeling synthetic samples should have happened, but only for budgeted amount
            self.assertEqual(mock_base_query_target.call_count, 2)
            self.assertEqual(mock_base_query_target.call_args_list[1][0][0].shape[0], num_synthetic_per_round // 2)
            
            # Dataset size after labeling synthetic
            expected_dataset_size = num_initial_samples + (num_synthetic_per_round // 2)
            self.assertEqual(len(attack.labeled_dataset), expected_dataset_size)
            
            # Retraining should happen with this partially augmented dataset
            self.assertEqual(attack.stolen_model.train.call_count, 2) # Initial + 1 retraining
            retrain_loader_arg = attack.stolen_model.train.call_args_list[1][0][0]
            self.assertEqual(len(retrain_loader_arg.dataset), expected_dataset_size)
            
            self.assertTrue(attack.budget_exhausted_by_prada)
            self.mock_prada_logger.info.assert_any_call("Query budget (PRADA) exhausted. Stopping duplication rounds.")


    def test_get_attack_info(self):
        attack = PradaAttack(**self.prada_attack_args)
        attack.queries_used_by_prada = 50
        attack.best_hyperparams = {'lr': 0.001, 'epochs': 20}
        info = attack.get_attack_info()
        
        self.assertIn('attack_specific_params', info)
        params = info['attack_specific_params']
        self.assertEqual(params['num_duplication_rounds'], self.prada_attack_args['num_duplication_rounds'])
        self.assertEqual(params['queries_used_by_prada_logic'], 50)
        self.assertEqual(params['best_hyperparams_found_cv'], {'lr': 0.001, 'epochs': 20})


if __name__ == '__main__':
    unittest.main()
