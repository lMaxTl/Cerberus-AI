import unittest
from unittest.mock import patch, MagicMock, call
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack
from models.interfaces.model_interface import ModelInterface

class TestJacobianBasedAttack(unittest.TestCase):

    def setUp(self):
        # Basic setup for the attack
        self.mock_target_model = MagicMock(spec=ModelInterface)
        self.mock_target_model.model = MagicMock()  # Mock for the underlying nn.Module
        self.num_classes = 3
        self.mock_target_model.get_model_info.return_value = {
            'output_classes': self.num_classes,
            'data_range': (0.0, 1.0),
            'loss_function': 'CrossEntropyLoss' # This will set self.attack.loss_fn
        }
        # Make the target model callable for predict
        # Default prediction: class 0 for all items in a batch
        self.mock_target_model.predict.return_value = (torch.zeros(2, dtype=torch.long), None)


        # Simple substitute model class
        class DummySubstituteModel(ModelInterface):
            def __init__(self, *args, **kwargs):
                self.model = MagicMock()
                self.device = torch.device('cpu') # Add device attribute

            def train(self, loader, num_epochs, lr, verbose=0): pass
            def predict(self, x):
                # Return a dummy prediction tensor of the correct shape
                batch_size = x.shape[0]
                return torch.zeros(batch_size, dtype=torch.long), None
            def get_model_info(self): return {'output_classes': self.num_classes} # Match num_classes
            def is_classifier(self): return True
            def to(self, device):
                self.device = device
                return self
            def get_num_classes(self): return self.num_classes # Add this method

        self.substitute_model_class = DummySubstituteModel
        self.substitute_model_args = {'input_shape': (1, 28, 28), 'num_classes': self.num_classes} # Add args

        # Dummy data loader
        self.num_samples = 4
        self.batch_size = 2
        self.dummy_data = TensorDataset(torch.randn(self.num_samples, 1, 28, 28), torch.randint(0, self.num_classes, (self.num_samples,)))
        self.initial_seed_loader = DataLoader(self.dummy_data, batch_size=self.batch_size)

        self.fgsm_epsilon_test_val = 0.123
        self.attack = JacobianBasedAttack(
            target_model=self.mock_target_model,
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            initial_seed_loader=self.initial_seed_loader,
            fgsm_epsilon=self.fgsm_epsilon_test_val,
            epochs_substitute=1, # Keep training minimal for tests
            lr_substitute=0.001,
            device='cpu'
        )
        # JacobianBasedAttack's __init__ should set self.loss_fn based on model_info

    @patch('attacks.whitebox.jacobian_based_attack.targeted_mifgsm_attack')
    def test_calls_targeted_mifgsm(self, mock_targeted_attack):
        # Arrange
        # Ensure the mock returns a tensor of the correct shape for each call
        # It will be called for each sample, so (1, C, H, W)
        mock_targeted_attack.return_value = torch.randn(1, 1, 28, 28)

        # Act
        adversarial_dataset = self.attack._generate_adversarial_data()

        # Assert
        self.assertTrue(mock_targeted_attack.called)
        # Should be called for each sample in the initial_seed_loader
        self.assertEqual(mock_targeted_attack.call_count, self.num_samples)

        # Check arguments for each call
        for i in range(self.num_samples):
            args, kwargs = mock_targeted_attack.call_args_list[i]
            self.assertEqual(kwargs['eps'], self.fgsm_epsilon_test_val)
            self.assertEqual(kwargs['steps'], 10) # Hardcoded in JacobianBasedAttack
            self.assertIn('model', kwargs)
            self.assertIn('loss_fn', kwargs)
            self.assertIn('x', kwargs)
            self.assertEqual(kwargs['x'].shape, (1, 1, 28, 28)) # Individual sample
            self.assertIn('target_labels', kwargs)
            self.assertEqual(kwargs['target_labels'].shape, (1,))
            self.assertEqual(kwargs['data_range'], (0.0, 1.0))
            self.assertEqual(kwargs['device'], 'cpu')

        # Check dataset size
        self.assertEqual(len(adversarial_dataset), self.num_samples)


    @patch('attacks.whitebox.jacobian_based_attack.targeted_mifgsm_attack')
    @patch('random.choice')
    def test_target_selection_logic(self, mock_random_choice, mock_targeted_attack):
        # Arrange
        original_class_val = 0 # Target model will predict this
        chosen_target_class_val = 1 # random.choice will pick this

        # Configure target model's predict to return original_class_val for all samples in a batch
        self.mock_target_model.predict.return_value = (torch.full((self.batch_size,), original_class_val, dtype=torch.long), None)

        # Configure random.choice to always return chosen_target_class_val
        mock_random_choice.return_value = chosen_target_class_val

        # Mock attack function to return a dummy tensor
        mock_targeted_attack.return_value = torch.randn(1, 1, 28, 28)

        # Act
        self.attack._generate_adversarial_data()

        # Assert
        self.assertTrue(mock_targeted_attack.called)
        self.assertEqual(mock_targeted_attack.call_count, self.num_samples)

        # Check that random.choice was called for each sample
        self.assertEqual(mock_random_choice.call_count, self.num_samples)

        # Verify the arguments for targeted_mifgsm_attack for each call
        for i in range(self.num_samples):
            args, kwargs = mock_targeted_attack.call_args_list[i]
            
            # Check that target_labels passed to attack is what random.choice returned
            passed_target_label_tensor = kwargs['target_labels']
            self.assertEqual(passed_target_label_tensor.item(), chosen_target_class_val)
            
            # Check that the chosen target is different from the original prediction
            self.assertNotEqual(passed_target_label_tensor.item(), original_class_val)

            # Check that random.choice was called with the correct possible labels
            # For each call to random.choice, its argument is a list of possible target labels
            possible_labels_arg = mock_random_choice.call_args_list[i][0][0] # args[0] of call_args
            self.assertIsInstance(possible_labels_arg, list)
            self.assertNotIn(original_class_val, possible_labels_arg) # Original class should be excluded
            self.assertEqual(len(possible_labels_arg), self.num_classes - 1)
            for label in possible_labels_arg:
                self.assertNotEqual(label, original_class_val)


if __name__ == '__main__':
    unittest.main()
