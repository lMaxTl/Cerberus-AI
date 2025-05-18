"""
Non-Targeted FGSM Attack utility module.

This module provides utility functions for non-targeted FGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

def non_targeted_fgsm_step(
    model: nn.Module, 
    loss_fn: nn.Module, 
    x: torch.Tensor, 
    y: torch.Tensor, 
    epsilon: float, 
    data_range: Optional[Tuple[float, float]] = None,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Performs a single Non-Targeted FGSM step.
    
    This function performs a single step of the Fast Gradient Sign Method (FGSM)
    in a non-targeted manner, moving the input away from the correct class.
    
    Args:
        model: The model to attack
        loss_fn: Loss function to use
        x: Input data
        y: True class labels
        epsilon: Step size for FGSM
        data_range: Optional tuple (min_val, max_val) for input data values
        device: Optional device to use for computation
        
    Returns:
        Adversarial examples
    """
    # Set model to eval mode for consistency
    model.eval()
    
    # Clone input and set requires_grad
    if device is not None:
        x_adv = x.clone().detach().requires_grad_(True).to(device)
        y = y.to(device)
    else:
        x_adv = x.clone().detach().requires_grad_(True)
        
    # Forward pass
    outputs = model(x_adv)
    
    # Calculate loss with respect to true labels
    loss = loss_fn(outputs, y)
    
    # Backward pass to get gradients
    model.zero_grad()
    loss.backward()
    
    # FGSM update
    # For non-targeted attacks, we move away from the true class by ascending on the loss
    # x' = x + epsilon * sign(nabla_x Loss(f(x), y))
    grad = x_adv.grad.detach()
    x_adv = x_adv + epsilon * grad.sign()
    
    # Clamp to valid data range if provided
    if data_range is not None:
        min_val, max_val = data_range
        x_adv = torch.clamp(x_adv, min_val, max_val)
    
    # Reset model to train mode
    model.train()
    
    return x_adv.detach()
