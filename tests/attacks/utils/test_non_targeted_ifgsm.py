import unittest
import torch
import torch.nn as nn

from attacks.utils.non_targeted_ifgsm import non_targeted_ifgsm

# Define a simple dummy model for testing
class DummyModel(nn.Module):
    def __init__(self, input_dim=10, output_dim=2):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        # Initialize weights for predictability if needed, though IFGSM is less about exact grad values
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.fc(x)

class TestNonTargetedIFGSM(unittest.TestCase):

    def setUp(self):
        self.input_dim = 10
        self.output_dim = 2
        self.model = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim)
        self.loss_fn = nn.CrossEntropyLoss()
        
        self.epsilon = 0.1
        self.alpha = 0.03
        self.num_iter = 5
        self.min_val = -1.0
        self.max_val = 1.0
        
        self.x_test = torch.rand(4, self.input_dim) * 2 - 1 # Data in [-1, 1] range
        self.y_test = torch.randint(0, self.output_dim, (4,))

    def test_ifgsm_basic_run(self):
        """Test basic execution, shape of output, and if output is different from input."""
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, self.alpha, self.num_iter, self.min_val, self.max_val
        )
        self.assertEqual(x_adv.shape, self.x_test.shape)
        # IFGSM should change the input if epsilon > 0, alpha > 0, num_iter > 0 and gradients are non-zero
        self.assertFalse(torch.allclose(x_adv, self.x_test, atol=1e-5))

    def test_ifgsm_data_clipping(self):
        """Test if output is clipped to the specified min_val, max_val."""
        # Use parameters that are likely to push values outside the range
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            epsilon=1.0, alpha=0.5, num_iter=10, min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.all(x_adv >= self.min_val - 1e-6)) # Add tolerance for floating point
        self.assertTrue(torch.all(x_adv <= self.max_val + 1e-6))

    def test_ifgsm_epsilon_clipping(self):
        """Test if perturbation is clipped to the epsilon ball."""
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, self.alpha, self.num_iter, self.min_val, self.max_val
        )
        perturbation = x_adv - self.x_test
        self.assertTrue(torch.all(perturbation.abs() <= self.epsilon + 1e-6)) # L-inf norm

    def test_ifgsm_epsilon_zero(self):
        """Test if output is same as input when epsilon is 0."""
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            epsilon=0.0, alpha=self.alpha, num_iter=self.num_iter, 
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7))

    def test_ifgsm_alpha_zero(self):
        """Test if output is same as input when alpha is 0 (no step taken)."""
        # If alpha is 0, x_adv = x_adv.detach() + 0 * grad.sign() = x_adv
        # Then eta = clamp(x_adv - x, -eps, eps). If x_adv started as x, eta is 0.
        # So x_adv = x + 0 = x.
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, alpha=0.0, num_iter=self.num_iter,
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7))


    def test_ifgsm_num_iter_zero(self):
        """Test if output is same as input when num_iter is 0."""
        x_adv = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, self.alpha, num_iter=0,
            min_val=self.min_val, max_val=self.max_val
        )
        self.assertTrue(torch.allclose(x_adv, self.x_test, atol=1e-7)) # x_adv is initialized to x

    def test_ifgsm_num_iter_one(self):
        """Test if one iteration performs a single FGSM-like step then clips."""
        # It's not exactly one FGSM step because of the projection rule:
        # x_adv = x_adv + alpha * sign(grad)  (FGSM-like part)
        # eta = clamp(x_adv - x_orig, -eps, eps)
        # x_adv = x_orig + eta
        # So, if alpha*sign(grad) is already within epsilon ball of x_orig, it's one FGSM step.
        # If alpha is larger than epsilon, it's clipped to epsilon.
        
        # Case 1: alpha < epsilon
        small_alpha = self.epsilon / 2
        x_adv_one_iter_small_alpha = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, small_alpha, num_iter=1,
            min_val=self.min_val, max_val=self.max_val
        )
        
        # Manual single step for comparison
        x_temp = self.x_test.clone().detach().requires_grad_(True)
        outputs = self.model(x_temp)
        loss = self.loss_fn(outputs, self.y_test)
        self.model.zero_grad()
        loss.backward()
        grad_sign = x_temp.grad.detach().sign()
        
        expected_x_adv_small_alpha = self.x_test + small_alpha * grad_sign
        # This is before epsilon ball projection, but since small_alpha*grad_sign is already <= epsilon,
        # the projection `eta = clamp(expected_x_adv_small_alpha - self.x_test, -self.epsilon, self.epsilon)`
        # becomes `eta = small_alpha * grad_sign`.
        # So, `x_adv = self.x_test + eta` becomes `self.x_test + small_alpha * grad_sign`.
        expected_x_adv_small_alpha = torch.clamp(expected_x_adv_small_alpha, self.min_val, self.max_val)
        
        self.assertTrue(torch.allclose(x_adv_one_iter_small_alpha, expected_x_adv_small_alpha, atol=1e-5))

        # Case 2: alpha > epsilon
        large_alpha = self.epsilon * 2
        x_adv_one_iter_large_alpha = non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, large_alpha, num_iter=1,
            min_val=self.min_val, max_val=self.max_val
        )
        
        # Manual single step
        # x_temp and grad_sign are same as above
        step_with_large_alpha = self.x_test + large_alpha * grad_sign
        # Now, projection eta = clamp(step_with_large_alpha - self.x_test, -self.epsilon, self.epsilon)
        # eta = clamp(large_alpha * grad_sign, -self.epsilon, self.epsilon)
        # Since large_alpha > epsilon, eta will be +/-epsilon * grad_sign (if grad_sign is not 0)
        # or more simply, eta = self.epsilon * grad_sign
        eta_clipped = self.epsilon * grad_sign 
        expected_x_adv_large_alpha = self.x_test + eta_clipped
        expected_x_adv_large_alpha = torch.clamp(expected_x_adv_large_alpha, self.min_val, self.max_val)
        
        self.assertTrue(torch.allclose(x_adv_one_iter_large_alpha, expected_x_adv_large_alpha, atol=1e-5))


    def test_model_modes(self):
        """Test if model modes (train/eval) are correctly handled."""
        self.model.train() # Start in train mode
        
        self.model.train = MagicMock(wraps=self.model.train)
        self.model.eval = MagicMock(wraps=self.model.eval)
        
        non_targeted_ifgsm(
            self.model, self.loss_fn, self.x_test, self.y_test,
            self.epsilon, self.alpha, self.num_iter, self.min_val, self.max_val
        )
        
        self.model.eval.assert_called_once()
        self.model.train.assert_called_once()
        self.assertEqual(self.model.train.call_count, 1) 
        self.assertEqual(self.model.eval.call_count, 1)


    def test_ifgsm_with_device(self):
        """Test if computation runs on the specified device."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available, skipping device test for I-FGSM.")

        device = torch.device("cuda")
        model_cuda = DummyModel(input_dim=self.input_dim, output_dim=self.output_dim).to(device)
        loss_fn_cuda = nn.CrossEntropyLoss().to(device)
        # Pass CPU tensors to the function, it should move them internally
        x_cpu = self.x_test.clone()
        y_cpu = self.y_test.clone()

        x_adv = non_targeted_ifgsm(
            model_cuda, loss_fn_cuda, x_cpu, y_cpu,
            self.epsilon, self.alpha, self.num_iter, self.min_val, self.max_val, device=device
        )
        
        self.assertEqual(x_adv.device.type, "cuda")
        # Ensure original CPU tensors are not modified
        self.assertEqual(x_cpu.device.type, "cpu")
        self.assertEqual(y_cpu.device.type, "cpu")

        # Test if x and y are moved to device inside the function
        # This is implicitly tested by the fact that it runs on CUDA without type errors.
        # We can also check if the model's parameters are on CUDA.
        self.assertTrue(next(model_cuda.parameters()).is_cuda)


if __name__ == '__main__':
    unittest.main()
