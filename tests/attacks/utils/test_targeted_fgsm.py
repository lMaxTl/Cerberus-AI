import unittest
import torch
import torch.nn as nn

from attacks.utils.targeted_fgsm import targeted_fgsm_step

# Define a simple dummy model for testing
class DummyModel(nn.Module):
    def __init__(self, input_dim=10, output_dim=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        # Initialize weights to a fixed value for predictable gradients
        nn.init.constant_(self.fc.weight, 0.5)
        nn.init.constant_(self.fc.bias, 0.1)

    def forward(self, x):
        return self.fc(x)

class TestTargetedFGSM(unittest.TestCase):

    def setUp(self):
        self.input_dim = 10
        self.output_dim = 2
        self.model = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        self.epsilon = 0.1
        self.data_range = (-1.0, 1.0) # Changed from (0.0, 1.0) to be more general
        
        self.x_test = torch.randn(4, self.input_dim) # Batch of 4 samples
        # Target classes different from true labels if we had them
        self.target_classes_test = torch.randint(0, self.output_dim, (4,)) 

    def test_fgsm_step_basic_run(self):
        """Test basic execution, shape of output, and if output is different from input."""
        x_adv = targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.target_classes_test, self.epsilon, self.data_range
        )
        self.assertEqual(x_adv.shape, self.x_test.shape)
        # FGSM should change the input if epsilon > 0 and gradients are non-zero
        self.assertFalse(torch.allclose(x_adv, self.x_test))

    def test_fgsm_step_data_range_clamping(self):
        """Test if output is clamped to the specified data_range."""
        large_epsilon = 2.0 
        x_adv = targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.target_classes_test, 
            large_epsilon, self.data_range
        )
        self.assertTrue(torch.all(x_adv >= self.data_range[0]))
        self.assertTrue(torch.all(x_adv <= self.data_range[1]))

    def test_fgsm_step_epsilon_zero(self):
        """Test if output is same as input when epsilon is 0."""
        x_adv = targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.target_classes_test, 
            epsilon=0.0, data_range=self.data_range
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test))

    def test_fgsm_step_gradient_direction(self):
        """Test if the perturbation is correctly applied (x - eps * sign(grad))."""
        x_sample = torch.ones(1, self.input_dim) * 0.5 
        target_y_sample = torch.tensor([0]) # Target class 0
        
        # Modify model weights for predictable gradients towards target class 0
        with torch.no_grad():
            # To encourage class 0, its weights should be positive if grad is positive,
            # or negative if grad is negative, for the loss to decrease.
            # Loss for target class 0: -log(softmax(output)_0)
            # We want to decrease this loss. So we move in -sign(grad) direction.
            # If W_0i is large and positive, output_0 increases, softmax_0 increases, loss decreases.
            # d(Loss)/d(output_0) = softmax_0 - 1 (if target is 0)
            # d(output_0)/d(x_i) = W_0i
            # So, d(Loss)/d(x_i) = (softmax_0 - 1) * W_0i
            # If W_0i = 0.5, and initially softmax_0 < 1, then (softmax_0 - 1) is negative.
            # So grad is negative. We move x - eps * (-1) = x + eps. So x should increase.
            self.model.fc.weight.data.fill_(0.1) # Small base weights
            self.model.fc.weight.data[target_y_sample.item(), :] = 0.5 # Target class weights
            self.model.fc.bias.data.fill_(0.0)

        x_adv = targeted_fgsm_step(
            self.model, self.loss_fn, x_sample, target_y_sample, 
            self.epsilon, self.data_range
        )
        
        # Verify with actual gradient from autograd
        x_sample_clone = x_sample.clone().detach().requires_grad_(True)
        outputs = self.model(x_sample_clone)
        loss = self.loss_fn(outputs, target_y_sample)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_sample_clone.grad.sign()
        
        expected_x_adv = x_sample - self.epsilon * grad_sign # Targeted FGSM step
        expected_x_adv = torch.clamp(expected_x_adv, self.data_range[0], self.data_range[1])
        
        self.assertTrue(torch.allclose(x_adv, expected_x_adv, atol=1e-6))
        # For this setup, grad should be negative, so x_adv should be > x_sample
        self.assertTrue(torch.all(grad_sign < 0))
        self.assertTrue(torch.all(x_adv > x_sample))


    def test_model_modes(self):
        """Test if model modes (train/eval) are correctly handled."""
        self.model.train() 
        
        self.model.train = MagicMock(wraps=self.model.train)
        self.model.eval = MagicMock(wraps=self.model.eval)
        
        targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.target_classes_test, 
            self.epsilon, self.data_range
        )
        
        self.model.eval.assert_called_once()
        self.model.train.assert_called_once()
        self.assertEqual(self.model.train.call_count, 1) 
        self.assertEqual(self.model.eval.call_count, 1)

    def test_fgsm_step_with_device(self):
        """Test if computation runs on the specified device."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available, skipping device test for Targeted FGSM.")

        device = torch.device("cuda")
        model_cuda = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim).to(device)
        loss_fn_cuda = nn.CrossEntropyLoss().to(device)
        # Pass CPU tensors
        x_cpu = self.x_test.clone()
        target_classes_cpu = self.target_classes_test.clone()

        x_adv = targeted_fgsm_step(
            model_cuda, loss_fn_cuda, x_cpu, target_classes_cpu, 
            self.epsilon, self.data_range, device=device
        )
        
        self.assertEqual(x_adv.device.type, "cuda")
        self.assertEqual(x_cpu.device.type, "cpu") # Original CPU tensor unchanged
        self.assertEqual(target_classes_cpu.device.type, "cpu") # Original CPU tensor unchanged
        self.assertTrue(next(model_cuda.parameters()).is_cuda)
        
    def test_perturbation_magnitude(self):
        """Test the magnitude of the perturbation applied."""
        # With fixed gradient sign, perturbation should be exactly epsilon scaled by sign.
        # Make gradient sign predictable.
        x_sample = torch.zeros(1, self.input_dim) 
        target_y_sample = torch.tensor([0]) 

        # Mock gradient to be all ones
        mock_grad = torch.ones_like(x_sample)

        # Need to patch the .grad attribute after loss.backward()
        # This is tricky. A simpler way is to ensure model's weights lead to a known gradient sign.
        # If all weights for target class are positive and for others negative,
        # and input is positive, grad might be consistently negative.
        with torch.no_grad():
            self.model.fc.weight.data.fill_(-0.5) # Make most grads positive for target class 0
            self.model.fc.weight.data[0, :] = 0.5 # Target class 0, dL/dx = (softmax_0 - 1) * W_0i. If W_0i=0.5, softmax_0<1, grad is neg.
            self.model.fc.bias.data.fill_(0.0)

        x_adv = targeted_fgsm_step(
            self.model, self.loss_fn, x_sample, target_y_sample, 
            self.epsilon, self.data_range
        )
        
        perturbation = x_adv - x_sample
        
        # The actual gradient sign depends on the model and data.
        # We know x_adv = x_sample - self.epsilon * grad_sign
        # So, perturbation = - self.epsilon * grad_sign
        # The magnitude of each element of perturbation should be self.epsilon (if grad_sign is non-zero)
        # or 0 (if grad_sign is zero).
        
        # Calculate grad_sign manually for this setup
        x_sample_clone = x_sample.clone().detach().requires_grad_(True)
        outputs = self.model(x_sample_clone)
        loss = self.loss_fn(outputs, target_y_sample)
        self.model.zero_grad()
        loss.backward()
        actual_grad_sign = x_sample_clone.grad.sign()
        
        expected_perturbation = -self.epsilon * actual_grad_sign
        # Account for clamping of x_adv at data_range boundaries
        # If x_sample is 0, and data_range is (-1,1), eps=0.1, clamping shouldn't affect perturbation itself much.
        # x_adv_unclamped = x_sample + expected_perturbation
        # If x_adv_unclamped is outside data_range, then x_adv is clamped, so perturbation = clamped_x_adv - x_sample.
        
        # Check elements where grad_sign is not zero
        non_zero_grad_mask = (actual_grad_sign != 0)
        if torch.any(non_zero_grad_mask):
            self.assertTrue(
                torch.allclose(
                    perturbation[non_zero_grad_mask].abs(), 
                    torch.full_like(perturbation[non_zero_grad_mask], self.epsilon).abs(), 
                    atol=1e-7
                )
            )
        # Check elements where grad_sign is zero
        zero_grad_mask = (actual_grad_sign == 0)
        if torch.any(zero_grad_mask):
             self.assertTrue(torch.allclose(perturbation[zero_grad_mask], torch.zeros_like(perturbation[zero_grad_mask]), atol=1e-7))


if __name__ == '__main__':
    unittest.main()
