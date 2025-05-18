"""
Targeted IFGSM Attack utility module.

This module provides utility functions for targeted IFGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Optional

def targeted_ifgsm(
    model: nn.Module,
    loss_fn: nn.Module,
    x: torch.Tensor,
    y_target: torch.Tensor,
    epsilon: float,
    alpha: Optional[float] = None,
    num_iter: int = 10,
    random_start: bool = False, 
    min_val: float = -1.0,
    max_val: float = 1.0,
    use_amp: bool = False,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Performs the Iterative Fast Gradient Sign Method (I-FGSM / PGD L-infinity) 
    for Targeted Attacks.
    
    The goal is to perturb the input `x` such that the model classifies it as `y_target`,
    minimizing the loss with respect to `y_target`, while staying within an 
    L-infinity distance `epsilon` from the original `x`.
    
    Args:
        model: The model to attack
        loss_fn: The loss function
        x: The original input tensor
        y_target: The target label tensor
        epsilon: The maximum L-infinity perturbation allowed
        alpha: The step size per iteration (if None, defaults to epsilon / num_iter)
        num_iter: The number of iterations
        random_start: If True, starts from a random point within the epsilon ball
        min_val: The minimum valid value for the data (for clipping)
        max_val: The maximum valid value for the data (for clipping)
        use_amp: Whether to use automatic mixed precision
        device: The device on which the calculations should be performed
        
    Returns:
        The adversarial tensor x_adv
    """
    if alpha is None:
        alpha = epsilon / num_iter
    
    if alpha <= 0 or epsilon < 0 or num_iter <= 0:
        raise ValueError("Invalid alpha, epsilon, or num_iter values.")
    
    # Use the device of x if not specified
    if device is None:
        device = x.device
    else:
        x = x.to(device)
        y_target = y_target.to(device)
    
    # Save model training state and set to eval mode
    training_state = model.training
    model.eval()
    
    # Initialize adversarial example
    x_orig = x.detach()
    
    if random_start:
        # Start from a random point within the epsilon ball
        x_adv = x_orig + torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
        x_adv = torch.clamp(x_adv, min_val, max_val)
    else:
        x_adv = x_orig.clone()
    
    # Initialize gradient scaler for mixed precision
    scaler = torch.amp.GradScaler(device=device, enabled=use_amp)
    
    # Perform iterative attack
    for _ in range(num_iter):
        x_adv.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        
        # Forward pass with optional mixed precision
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x_adv)
            loss = loss_fn(logits, y_target)
        
        # Backward pass
        scaler.scale(loss).backward()
        grad_sign = x_adv.grad.detach().sign()
        
        # Update: targeted attack moves towards minimizing loss for target class
        # x' = x - alpha * sign(gradient)
        x_adv = x_adv.detach() - alpha * grad_sign
        
        # Project back to epsilon ball and valid data range
        eta = torch.clamp(x_adv - x_orig, min=-epsilon, max=epsilon)
        x_adv = torch.clamp(x_orig + eta, min_val, max_val).detach()
    
    # Restore model training state
    if training_state:
        model.train()
    
    return x_adv
