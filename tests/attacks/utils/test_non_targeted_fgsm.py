import unittest
import torch
import torch.nn as nn

from attacks.utils.non_targeted_fgsm import non_targeted_fgsm_step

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

class TestNonTargetedFGSM(unittest.TestCase):

    def setUp(self):
        self.input_dim = 10
        self.output_dim = 2
        self.model = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        self.epsilon = 0.1
        self.data_range = (-1.0, 1.0)
        
        # Default inputs and labels
        self.x_test = torch.randn(4, self.input_dim) # Batch of 4 samples
        self.y_test = torch.randint(0, self.output_dim, (4,))

    def test_fgsm_step_basic_run(self):
        """Test basic execution, shape of output, and if output is different from input."""
        x_adv = non_targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.y_test, self.epsilon
        )
        self.assertEqual(x_adv.shape, self.x_test.shape)
        # FGSM should change the input if epsilon > 0 and gradients are non-zero
        self.assertFalse(torch.allclose(x_adv, self.x_test))

    def test_fgsm_step_with_data_range(self):
        """Test if output is clamped to the specified data_range."""
        # Use an epsilon large enough to push values outside the range if not clamped
        large_epsilon = 2.0 
        x_adv = non_targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.y_test, large_epsilon, self.data_range
        )
        self.assertTrue(torch.all(x_adv >= self.data_range[0]))
        self.assertTrue(torch.all(x_adv <= self.data_range[1]))

    def test_fgsm_step_epsilon_zero(self):
        """Test if output is same as input when epsilon is 0."""
        x_adv = non_targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.y_test, epsilon=0.0, data_range=self.data_range
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test))

    def test_fgsm_step_gradient_direction(self):
        """Test if the perturbation is in the direction of the gradient sign."""
        # Use a single sample for easier gradient inspection
        x_sample = torch.ones(1, self.input_dim) * 0.5 # Start away from boundary
        y_sample = torch.tensor([0]) 
        
        # --- Manual gradient calculation for this specific setup ---
        # Model: output = x * W^T + b. W=0.5, b=0.1.
        # For y=0 (target class 0), and CrossEntropyLoss, we want to maximize Loss.
        # Loss = -log(softmax(output)_0)
        # Softmax denominator: exp(output_0) + exp(output_1)
        # output_0 = sum(x_i * W_0i) + b_0 = 0.5 * sum(x_i) + 0.1
        # output_1 = sum(x_i * W_1i) + b_1 = 0.5 * sum(x_i) + 0.1
        # So, output_0 and output_1 are the same. Softmax will be [0.5, 0.5].
        # d(Loss)/d(output_0) = softmax_0 - 1 = 0.5 - 1 = -0.5
        # d(Loss)/d(output_1) = softmax_1 - 0 = 0.5 - 0 = 0.5
        # d(output_0)/d(x_i) = W_0i = 0.5
        # d(output_1)/d(x_i) = W_1i = 0.5
        # d(Loss)/d(x_i) = d(Loss)/d(output_0) * d(output_0)/d(x_i) + d(Loss)/d(output_1) * d(output_1)/d(x_i)
        #                = -0.5 * 0.5 + 0.5 * 0.5 = 0
        # This means for these specific weights and input, the gradient might be zero.
        # Let's change weights to be non-identical for classes.
        with torch.no_grad():
            self.model.fc.weight[0,:] = 0.5 # Class 0 weights
            self.model.fc.weight[1,:] = 0.2 # Class 1 weights
            self.model.fc.bias[0] = 0.1
            self.model.fc.bias[1] = 0.05

        # Recalculate:
        # x_sample is all 0.5s. input_dim = 10. sum(x_i) = 5.
        # output_0 = 5 * 0.5 + 0.1 = 2.5 + 0.1 = 2.6
        # output_1 = 5 * 0.2 + 0.05 = 1.0 + 0.05 = 1.05
        # softmax_0 = exp(2.6) / (exp(2.6) + exp(1.05)) approx exp(1.55)/(exp(1.55)+1) approx 0.82
        # softmax_1 = exp(1.05) / (exp(2.6) + exp(1.05)) approx 1/(exp(1.55)+1) approx 0.18
        # dL/d(out0) = softmax_0 - 1 (for y=0) = 0.82 - 1 = -0.18
        # dL/d(out1) = softmax_1 - 0 (for y=0) = 0.18 - 0 = 0.18
        # d(out0)/dx_i = W_0i = 0.5
        # d(out1)/dx_i = W_1i = 0.2
        # dL/dx_i = (-0.18 * 0.5) + (0.18 * 0.2) = -0.09 + 0.036 = -0.054
        # So, grad w.r.t. x should be negative. Sign should be -1.
        # Perturbation: x_adv = x + epsilon * sign(grad) = x + epsilon * (-1)
        # So x_adv should be less than x.
        
        x_adv = non_targeted_fgsm_step(
            self.model, self.loss_fn, x_sample, y_sample, self.epsilon, self.data_range
        )
        
        # Check that x_adv is less than x_sample, since grad sign should be negative
        self.assertTrue(torch.all(x_adv < x_sample))
        
        # Verify with actual gradient from autograd
        x_sample_clone = x_sample.clone().detach().requires_grad_(True)
        outputs = self.model(x_sample_clone)
        loss = self.loss_fn(outputs, y_sample)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_sample_clone.grad.sign()
        
        expected_x_adv = x_sample + self.epsilon * grad_sign
        expected_x_adv = torch.clamp(expected_x_adv, self.data_range[0], self.data_range[1])
        
        self.assertTrue(torch.allclose(x_adv, expected_x_adv))


    def test_model_modes(self):
        """Test if model modes (train/eval) are correctly handled."""
        self.model.train() # Start in train mode
        
        # Mock the model's train and eval methods to check calls
        self.model.train = MagicMock(wraps=self.model.train)
        self.model.eval = MagicMock(wraps=self.model.eval)
        
        non_targeted_fgsm_step(
            self.model, self.loss_fn, self.x_test, self.y_test, self.epsilon
        )
        
        # Should be called: eval at start, train at end
        self.model.eval.assert_called_once()
        self.model.train.assert_called_once()
        # Ensure the last call was to train()
        self.assertEqual(self.model.train.call_count, 1) 
        self.assertEqual(self.model.eval.call_count, 1)


    def test_fgsm_step_with_device(self):
        """Test if computation runs on the specified device."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available, skipping device test for FGSM.")

        device = torch.device("cuda")
        model_cuda = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim).to(device)
        loss_fn_cuda = nn.CrossEntropyLoss().to(device)
        x_test_cuda = self.x_test.clone().to(device)
        y_test_cuda = self.y_test.clone().to(device)

        # Mock model's to method to check if inputs are moved
        # model_cuda.to = MagicMock(wraps=model_cuda.to) # Not easy to check internal .to calls this way

        x_adv = non_targeted_fgsm_step(
            model_cuda, loss_fn_cuda, self.x_test, self.y_test, self.epsilon, device=device
        )
        
        self.assertEqual(x_adv.device.type, "cuda")
        # Check that original tensors were not moved if they were passed as CPU tensors
        self.assertEqual(self.x_test.device.type, "cpu") 
        
        # Check if intermediate tensors were on CUDA by checking gradient device
        # This requires a bit more access, let's check the output device as a proxy.
        # Also, if an error didn't occur, it's a good sign device handling was okay.


if __name__ == '__main__':
    unittest.main()
