import unittest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch

from attacks.utils.targeted_ifgsm import targeted_ifgsm

# Define a simple dummy model for testing
class DummyModel(nn.Module):
    def __init__(self, input_dim=10, output_dim=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        # Initialize weights for some predictability
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.training_state_for_test = True # Custom flag

    def forward(self, x):
        return self.fc(x)

    def train(self, mode=True): # Override train to check calls
        super().train(mode)
        self.training_state_for_test = mode
        return self

    def eval(self): # Override eval to check calls
        super().eval()
        self.training_state_for_test = False
        return self


class TestTargetedIFGSM(unittest.TestCase):

    def setUp(self):
        self.input_dim = 10
        self.output_dim = 2
        self.model = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        
        self.epsilon = 0.1
        self.alpha_default = self.epsilon / 10 # Default alpha if num_iter is 10
        self.num_iter = 5 # Default num_iter for most tests
        self.min_val = -1.0
        self.max_val = 1.0
        
        self.x_test = torch.rand(4, self.input_dim) * 2 - 1 # Data in [-1, 1] range
        self.y_target_test = torch.randint(0, self.output_dim, (4,))

    def test_ifgsm_basic_run_and_perturbation_clipping(self):
        """Test basic execution, output shape, and L-infinity perturbation clipping."""
        x_adv = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter, 
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertEqual(x_adv.shape, self.x_test.shape)
        # IFGSM should change the input
        self.assertFalse(torch.allclose(x_adv, self.x_test, atol=1e-5))
        
        # Test L-infinity perturbation clipping
        perturbation = x_adv - self.x_test
        self.assertTrue(torch.all(perturbation.abs() <= self.epsilon + 1e-6))

    def test_ifgsm_data_clipping(self):
        """Test if output is clipped to the specified min_val, max_val."""
        x_adv = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            epsilon=1.0, alpha=0.5, num_iter=10, # Params likely to go out of bounds
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.all(x_adv >= self.min_val - 1e-6))
        self.assertTrue(torch.all(x_adv <= self.max_val + 1e-6))

    def test_ifgsm_default_alpha(self):
        """Test if alpha defaults correctly when None."""
        # Mock the core loop to check alpha value passed to the first step logic
        # This is a bit indirect. A direct check would be to reimplement one step.
        # Or, we can verify that if num_iter is large, effective alpha is small.
        
        # If num_iter is 1, alpha should be epsilon.
        x_adv_one_iter = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=None, num_iter=1,
            min_val=self.min_val, max_val=self.max_val
        )
        
        # Manual single step with alpha = epsilon
        x_temp = self.x_test.clone().detach().requires_grad_(True)
        outputs = self.model(x_temp)
        loss = self.loss_fn(outputs, self.y_target_test)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_temp.grad.detach().sign()
        
        x_adv_manual_step = self.x_test.detach() - self.epsilon * grad_sign # alpha = epsilon
        eta_manual = torch.clamp(x_adv_manual_step - self.x_test, min=-self.epsilon, max=self.epsilon)
        expected_x_adv_one_iter = torch.clamp(self.x_test + eta_manual, self.min_val, self.max_val)
        
        self.assertTrue(torch.allclose(x_adv_one_iter, expected_x_adv_one_iter, atol=1e-5))

    def test_ifgsm_invalid_params_value_error(self):
        """Test ValueError for invalid alpha, epsilon, or num_iter."""
        with self.assertRaisesRegex(ValueError, "Invalid alpha, epsilon, or num_iter values."):
            targeted_ifgsm(self.model, self.loss_fn, self.x_test, self.y_target_test, self.epsilon, alpha=0.0, num_iter=self.num_iter)
        with self.assertRaisesRegex(ValueError, "Invalid alpha, epsilon, or num_iter values."):
            targeted_ifgsm(self.model, self.loss_fn, self.x_test, self.y_target_test, epsilon=-0.1, alpha=0.01, num_iter=self.num_iter)
        with self.assertRaisesRegex(ValueError, "Invalid alpha, epsilon, or num_iter values."):
            targeted_ifgsm(self.model, self.loss_fn, self.x_test, self.y_target_test, self.epsilon, alpha=0.01, num_iter=0)

    def test_ifgsm_zero_epsilon(self):
        """Test behavior when epsilon is 0 (technically caught by ValueError for alpha if alpha is default)."""
        # If epsilon is 0, default alpha becomes 0, caught by ValueError.
        # If alpha is explicitly non-zero but epsilon is 0, it means no perturbation allowed from original.
        x_adv = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            epsilon=0.0, alpha=0.01, num_iter=self.num_iter, # Valid alpha, but eps=0
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7))


    def test_ifgsm_zero_iterations(self):
        """Test behavior for num_iter = 0 (caught by ValueError)."""
        with self.assertRaisesRegex(ValueError, "Invalid alpha, epsilon, or num_iter values."):
            targeted_ifgsm(self.model, self.loss_fn, self.x_test, self.y_target_test, self.epsilon, self.alpha_default, num_iter=0)
        
        # Test with random_start = True and num_iter = 0 (still invalid due to alpha calculation)
        with self.assertRaisesRegex(ValueError, "Invalid alpha, epsilon, or num_iter values."):
             targeted_ifgsm(self.model, self.loss_fn, self.x_test, self.y_target_test, 
                           self.epsilon, alpha=None, num_iter=0, random_start=True)

        # If alpha is provided explicitly, num_iter=0 with random start should yield the random start point
        # (after clamping to data range) because the loop doesn't run.
        # However, current code has num_iter <= 0 check for ValueError.
        # If we bypass that for a moment (e.g. num_iter=1 and alpha=0), it's covered by alpha=0 test.
        # Let's assume the ValueError for num_iter=0 is the intended behavior.


    def test_ifgsm_random_start(self):
        """Test random start functionality."""
        x_adv_no_random = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter, random_start=False
        )
        x_adv_with_random = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter, random_start=True
        )
        # Outputs should be different due to random start, unless attack is too weak/strong or converges to same point.
        # For robust check, ensure the initial x_adv in random_start is different from x_orig
        # and within epsilon ball. This is hard to check without instrumenting the function.
        # We can check that the output is still within epsilon ball of original x.
        self.assertFalse(torch.allclose(x_adv_no_random, x_adv_with_random, atol=1e-2)) # High tolerance, can be same by chance
        
        perturb_random = x_adv_with_random - self.x_test
        self.assertTrue(torch.all(perturb_random.abs() <= self.epsilon + 1e-6))
        self.assertTrue(torch.all(x_adv_with_random >= self.min_val - 1e-6))
        self.assertTrue(torch.all(x_adv_with_random <= self.max_val + 1e-6))


    def test_model_modes(self):
        """Test if model modes (train/eval) are correctly handled."""
        self.model.train() # Start in train mode
        self.assertTrue(self.model.training_state_for_test) # Check custom flag

        targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter
        )
        
        # Check custom flag: should be restored to original training state (True)
        self.assertTrue(self.model.training_state_for_test)

        # Test if it restores to eval if original was eval
        self.model.eval()
        self.assertFalse(self.model.training_state_for_test)
        targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter
        )
        self.assertFalse(self.model.training_state_for_test)


    def test_ifgsm_with_device(self):
        """Test if computation runs on the specified device."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available, skipping device test for Targeted I-FGSM.")

        device = torch.device("cuda")
        model_cuda = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim).to(device)
        loss_fn_cuda = nn.CrossEntropyLoss().to(device)
        x_cpu = self.x_test.clone()
        y_target_cpu = self.y_target_test.clone()

        x_adv = targeted_ifgsm(
            model_cuda, loss_fn_cuda, x_cpu, y_target_cpu,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter, 
            min_val=self.min_val, max_val=self.max_val, device=device
        )
        
        self.assertEqual(x_adv.device.type, "cuda")
        self.assertEqual(x_cpu.device.type, "cpu") 
        self.assertEqual(y_target_cpu.device.type, "cpu")
        self.assertTrue(next(model_cuda.parameters()).is_cuda)

    @patch('torch.amp.GradScaler')
    def test_ifgsm_with_amp(self, MockGradScaler):
        """Test if GradScaler is used when use_amp is True."""
        mock_scaler_instance = MockGradScaler.return_value
        
        targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha=self.epsilon/self.num_iter, num_iter=self.num_iter, 
            use_amp=True, device=torch.device('cpu') # AMP can run on CPU for testing purposes
        )
        
        MockGradScaler.assert_called_once_with(device=torch.device('cpu'), enabled=True)
        mock_scaler_instance.scale.assert_called()
        # mock_scaler_instance.step.assert_called() # Not used in this type of loop
        # mock_scaler_instance.update.assert_called() # Not used

    def test_step_size_alpha_interaction_with_epsilon(self):
        """Test how alpha and epsilon interact, specifically the projection step."""
        # Case 1: alpha is small, perturbation from one step is within epsilon ball
        alpha_small = self.epsilon / 10
        num_iter_few = 2
        
        x_adv_small_alpha = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha_small, num_iter_few 
        )
        # Perturbation after few steps with small alpha should be roughly num_iter_few * alpha_small * sign(avg_grad)
        # and then clamped by epsilon.
        # The key is that individual steps are small.

        # Case 2: alpha is large (e.g., alpha = epsilon or > epsilon)
        # Each step tries to move by alpha, but projection brings it back to epsilon ball around x_orig.
        alpha_large = self.epsilon * 1.5 
        x_adv_large_alpha = targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha_large, num_iter_few
        )
        
        # After even one step with large alpha, the point x_adv - x_orig should be on the boundary of epsilon ball (approx)
        # if the gradient is consistently non-zero.
        perturb_large_alpha = x_adv_large_alpha - self.x_test
        # Check if many elements of the perturbation are close to +/- epsilon
        # This is a qualitative check, as exact values depend on gradient.
        # The L-inf norm test is already in basic_run.
        
        # Let's check one step manually with large alpha to see the projection effect
        x_orig = self.x_test.clone()
        x_adv_manual = x_orig.clone().requires_grad_(True)
        
        outputs = self.model(x_adv_manual)
        loss = self.loss_fn(outputs, self.y_target_test)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_adv_manual.grad.detach().sign()
        
        # First step update
        x_adv_after_step = x_adv_manual.detach() - alpha_large * grad_sign
        
        # Projection
        eta = torch.clamp(x_adv_after_step - x_orig, min=-self.epsilon, max=self.epsilon)
        x_adv_projected = torch.clamp(x_orig + eta, self.min_val, self.max_val)
        
        # If num_iter=1 for the function call with large_alpha:
        x_adv_func_one_iter_large_alpha = targeted_ifgsm(
             self.model, self.loss_fn, self.x_test, self.y_target_test,
            self.epsilon, alpha_large, num_iter=1
        )
        self.assertTrue(torch.allclose(x_adv_func_one_iter_large_alpha, x_adv_projected, atol=1e-5))


if __name__ == '__main__':
    unittest.main()
