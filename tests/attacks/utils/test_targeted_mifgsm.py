import unittest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch

from attacks.utils.targeted_mifgsm import targeted_mifgsm_attack

# Define a simple dummy model for testing
class DummyModel(nn.Module):
    def __init__(self, input_dim=(1, 4, 4), output_dim=2): # Assuming image-like input
        super().__init__()
        self.output_dim = output_dim
        # Simple conv layer for spatial dimension awareness in grad normalization
        self.conv1 = nn.Conv2d(input_dim[0], output_dim, kernel_size=input_dim[1], padding=0)
        # Initialize weights for some predictability
        nn.init.ones_(self.conv1.weight) 
        nn.init.zeros_(self.conv1.bias)
        self.training_state_for_test = True # Custom flag

    def forward(self, x):
        x = self.conv1(x)
        return x.view(x.size(0), -1) # Flatten to (batch_size, num_classes)

    def train(self, mode=True):
        super().train(mode)
        self.training_state_for_test = mode
        return self

    def eval(self):
        super().eval()
        self.training_state_for_test = False
        return self

class TestTargetedMIFGSM(unittest.TestCase):

    def setUp(self):
        self.input_channels = 1
        self.input_height = 4
        self.input_width = 4
        self.input_shape = (self.input_channels, self.input_height, self.input_width)
        self.output_dim = 2
        
        self.model = DummyModel(input_dim=self.input_shape, output_dim=self.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        
        self.eps = 8 / 255
        self.alpha = 2 / 255
        self.steps = 3 # Keep steps low for faster tests
        self.decay = 1.0
        self.data_range = (0.0, 1.0) # Typical image range
        
        self.x_test = torch.rand(4, *self.input_shape) # Batch of 4 samples
        self.target_labels_test = torch.randint(0, self.output_dim, (4,))

    def test_mifgsm_basic_run_and_perturbation_clipping(self):
        """Test basic execution, shape of output, and L-infinity perturbation clipping."""
        x_adv = targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            self.eps, self.alpha, self.steps, self.decay, self.data_range
        )
        self.assertEqual(x_adv.shape, self.x_test.shape)
        # MI-FGSM should change the input
        self.assertFalse(torch.allclose(x_adv, self.x_test, atol=1e-5))
        
        # Test L-infinity perturbation clipping
        perturbation = x_adv - self.x_test
        self.assertTrue(torch.all(perturbation.abs() <= self.eps + 1e-6))

    def test_mifgsm_data_range_clamping(self):
        """Test if output is clamped to the specified data_range."""
        # Use params likely to go out of bounds if not for clamping
        x_test_zeros = torch.zeros_like(self.x_test) # Start at min_val
        x_adv = targeted_mifgsm_attack(
            self.model, self.loss_fn, x_test_zeros, self.target_labels_test,
            eps=1.0, alpha=0.5, steps=5, decay=self.decay, data_range=self.data_range
        )
        self.assertTrue(torch.all(x_adv >= self.data_range[0] - 1e-6))
        self.assertTrue(torch.all(x_adv <= self.data_range[1] + 1e-6))

    def test_mifgsm_zero_iterations(self):
        """Test behavior when steps is 0."""
        x_adv = targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            self.eps, self.alpha, steps=0, decay=self.decay, data_range=self.data_range
        )
        # If steps=0, loop doesn't run, x_adv remains original x
        self.assertTrue(torch.allclose(x_adv, self.x_test))

    def test_mifgsm_zero_epsilon(self):
        """Test behavior when epsilon is 0 (no perturbation allowed from original)."""
        x_adv = targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            eps=0.0, alpha=self.alpha, steps=self.steps, decay=self.decay, data_range=self.data_range
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7))

    def test_mifgsm_zero_alpha(self):
        """Test behavior when alpha is 0 (steps are taken, but of zero size before momentum)."""
        # Momentum will still accumulate based on grad.sign() if decay > 0.
        # If decay is also 0, then momentum is always current grad.
        # If alpha is 0, adv_x = adv_x.detach() + 0 * momentum.sign() = adv_x.
        # Then delta = clamp(adv_x - x, -eps, eps). If adv_x started as x, delta is 0.
        # So adv_x = x + 0 = x.
        x_adv = targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            self.eps, alpha=0.0, steps=self.steps, decay=self.decay, data_range=self.data_range
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7))


    def test_momentum_accumulation_and_effect(self):
        """Test if momentum term accumulates and influences the update."""
        # Use fixed input and target for reproducibility
        x_fixed = torch.ones_like(self.x_test) * 0.5
        target_fixed = torch.zeros_like(self.target_labels_test) # Target class 0

        # Run with decay = 1.0 (momentum fully accumulates)
        # We need to check how momentum changes.
        # Mock torch.autograd.grad to control the gradient values.
        
        # First iteration: momentum starts at 0. grad1 = normalized_raw_grad1. new_momentum1 = grad1.
        # adv_x1 = x + alpha * sign(grad1)
        
        # Second iteration: grad2_raw. normalized_grad2.
        # grad2_eff = normalized_grad2 + new_momentum1 * decay. new_momentum2 = grad2_eff.
        # adv_x2 = adv_x1 + alpha * sign(grad2_eff)
        
        # To isolate momentum's effect, let's make raw gradients constant.
        constant_raw_grad = torch.ones_like(x_fixed) * 0.5 
        constant_raw_grad[:, :, :, 1::2] *= -1 # Make it a bit varied

        # Normalize this constant_raw_grad (as done in the function)
        norm_factor = torch.mean(torch.abs(constant_raw_grad), dim=(1,2,3), keepdim=True)
        normalized_constant_grad = constant_raw_grad / norm_factor

        mock_gradients = [
            constant_raw_grad.clone(), # Iter 1 raw grad
            constant_raw_grad.clone() * 0.8 # Iter 2 raw grad (slightly different)
        ]
        
        call_count = 0
        def mock_autograd_grad_side_effect(cost, adv_x_param, retain_graph, create_graph):
            nonlocal call_count
            # print(f"autograd.grad called {call_count+1} times. Cost: {cost.item()}")
            # adv_x_param.retain_grad() # Allow checking grad on adv_x if needed
            grad_to_return = mock_gradients[call_count] if call_count < len(mock_gradients) else constant_raw_grad.clone()
            call_count += 1
            return (grad_to_return,)

        with patch('torch.autograd.grad', side_effect=mock_autograd_grad_side_effect):
            x_adv_decay1 = targeted_mifgsm_attack(
                self.model, self.loss_fn, x_fixed, target_fixed,
                self.eps, self.alpha, steps=2, decay=1.0, data_range=self.data_range
            )
        
        # Manual calculation for 2 steps with decay=1.0
        # Step 1:
        current_x = x_fixed.clone()
        m_prev = torch.zeros_like(x_fixed)
        
        # Iter 1
        raw_grad1 = mock_gradients[0]
        norm_grad1 = raw_grad1 / torch.mean(torch.abs(raw_grad1), dim=(1,2,3), keepdim=True)
        m1 = norm_grad1 + m_prev * 1.0 
        current_x = current_x + self.alpha * m1.sign() # Targeted is +alpha * momentum.sign due to cost = -loss
        delta1 = torch.clamp(current_x - x_fixed, min=-self.eps, max=self.eps)
        current_x = torch.clamp(x_fixed + delta1, min=self.data_range[0], max=self.data_range[1])
        
        # Iter 2
        m_prev = m1 # Momentum from iter 1
        raw_grad2 = mock_gradients[1]
        norm_grad2 = raw_grad2 / torch.mean(torch.abs(raw_grad2), dim=(1,2,3), keepdim=True)
        m2 = norm_grad2 + m_prev * 1.0
        current_x = current_x + self.alpha * m2.sign()
        delta2 = torch.clamp(current_x - x_fixed, min=-self.eps, max=self.eps)
        expected_x_adv_manual = torch.clamp(x_fixed + delta2, min=self.data_range[0], max=self.data_range[1])
        
        self.assertTrue(torch.allclose(x_adv_decay1, expected_x_adv_manual, atol=1e-5))

        # Run with decay = 0.0 (no momentum accumulation, only current grad used for sign)
        call_count = 0 # Reset for new autograd.grad mocking
        with patch('torch.autograd.grad', side_effect=mock_autograd_grad_side_effect):
            x_adv_decay0 = targeted_mifgsm_attack(
                self.model, self.loss_fn, x_fixed, target_fixed,
                self.eps, self.alpha, steps=2, decay=0.0, data_range=self.data_range
            )
        
        # Manual calculation for 2 steps with decay=0.0
        current_x_d0 = x_fixed.clone()
        m_prev_d0 = torch.zeros_like(x_fixed)

        # Iter 1 (decay=0)
        raw_grad1_d0 = mock_gradients[0]
        norm_grad1_d0 = raw_grad1_d0 / torch.mean(torch.abs(raw_grad1_d0), dim=(1,2,3), keepdim=True)
        m1_d0 = norm_grad1_d0 + m_prev_d0 * 0.0 # m1_d0 = norm_grad1_d0
        current_x_d0 = current_x_d0 + self.alpha * m1_d0.sign()
        delta1_d0 = torch.clamp(current_x_d0 - x_fixed, min=-self.eps, max=self.eps)
        current_x_d0 = torch.clamp(x_fixed + delta1_d0, min=self.data_range[0], max=self.data_range[1])

        # Iter 2 (decay=0)
        m_prev_d0 = m1_d0 # This is the momentum carried over
        raw_grad2_d0 = mock_gradients[1]
        norm_grad2_d0 = raw_grad2_d0 / torch.mean(torch.abs(raw_grad2_d0), dim=(1,2,3), keepdim=True)
        # Momentum update: grad = grad + momentum * decay
        # Here, effective_grad_for_sign = norm_grad2_d0 + m_prev_d0 * 0.0 = norm_grad2_d0
        # Then momentum for next step becomes this effective_grad_for_sign.
        m2_d0_update_val = norm_grad2_d0 + m_prev_d0 * 0.0 
        current_x_d0 = current_x_d0 + self.alpha * m2_d0_update_val.sign() # Use sign of current normalized grad
        delta2_d0 = torch.clamp(current_x_d0 - x_fixed, min=-self.eps, max=self.eps)
        expected_x_adv_manual_d0 = torch.clamp(x_fixed + delta2_d0, min=self.data_range[0], max=self.data_range[1])

        self.assertTrue(torch.allclose(x_adv_decay0, expected_x_adv_manual_d0, atol=1e-5))
        
        # x_adv_decay1 (with momentum) should be different from x_adv_decay0 (no momentum accumulation)
        # if normalized_constant_grad is different enough in sign from (normalized_grad2 + normalized_grad1)
        self.assertFalse(torch.allclose(x_adv_decay1, x_adv_decay0, atol=1e-5), 
                         "Outputs with decay=1 and decay=0 should differ if momentum has an effect.")


    def test_model_modes(self):
        """Test if model modes are handled (or not, as per current code)."""
        # Current implementation does NOT explicitly set model.eval() or model.train()
        initial_mode = self.model.training # Check initial mode (True via DummyModel)
        self.assertTrue(self.model.training_state_for_test)

        targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            self.eps, self.alpha, self.steps, self.decay, self.data_range
        )
        # Check if mode remains unchanged
        self.assertEqual(self.model.training, initial_mode)
        self.assertEqual(self.model.training_state_for_test, initial_mode)

        # If model started in eval mode
        self.model.eval()
        initial_mode_eval = self.model.training # False
        self.assertFalse(self.model.training_state_for_test)
        targeted_mifgsm_attack(
            self.model, self.loss_fn, self.x_test, self.target_labels_test,
            self.eps, self.alpha, self.steps, self.decay, self.data_range
        )
        self.assertEqual(self.model.training, initial_mode_eval)
        self.assertFalse(self.model.training_state_for_test)


    def test_mifgsm_with_device(self):
        """Test if computation runs on the specified device."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available, skipping device test for Targeted MI-FGSM.")

        device = torch.device("cuda")
        model_cuda = DummyModel(input_dim=self.input_shape, output_dim=self.output_dim).to(device)
        loss_fn_cuda = nn.CrossEntropyLoss().to(device)
        x_cpu = self.x_test.clone()
        target_labels_cpu = self.target_labels_test.clone()

        x_adv = targeted_mifgsm_attack(
            model_cuda, loss_fn_cuda, x_cpu, target_labels_cpu,
            self.eps, self.alpha, self.steps, self.decay, self.data_range, device=device
        )
        
        self.assertEqual(x_adv.device.type, "cuda")
        self.assertEqual(x_cpu.device.type, "cpu") 
        self.assertEqual(target_labels_cpu.device.type, "cpu")
        self.assertTrue(next(model_cuda.parameters()).is_cuda)
        self.assertTrue(model_cuda.conv1.weight.is_cuda) # Check a layer's parameter

    def test_value_errors(self):
        """Test for ValueErrors on invalid inputs."""
        with self.assertRaisesRegex(ValueError, "target_labels must be provided for targeted attacks."):
            targeted_mifgsm_attack(self.model, self.loss_fn, self.x_test, None, self.eps)

        if torch.cuda.is_available():
            device_cpu = torch.device('cpu')
            device_cuda = torch.device('cuda')
            x_cuda = self.x_test.to(device_cuda)
            target_cpu = self.target_labels_test.to(device_cpu)
            with self.assertRaisesRegex(ValueError, "Input images and target_labels must be on the same device"):
                targeted_mifgsm_attack(self.model.to(device_cuda), self.loss_fn, x_cuda, target_cpu, self.eps, device=device_cuda)


if __name__ == '__main__':
    unittest.main()
