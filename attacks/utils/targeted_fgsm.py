"""
Targeted FGSM Attack utility module.

This module provides utility functions for targeted FGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Tuple

def targeted_fgsm_step(
    model: nn.Module, 
    loss_fn: nn.Module, 
    x: torch.Tensor, 
    target_classes: torch.Tensor, 
    epsilon: float, 
    data_range: Tuple[float, float] = (0.0, 1.0),
    device: torch.device = None
) -> torch.Tensor:
    """
    Performs a single Targeted FGSM step.
    
    This function performs a single step of the Fast Gradient Sign Method (FGSM)
    in a targeted manner, moving the input towards a target class.
    
    Args:
        model: The model to attack
        loss_fn: Loss function to use
        x: Input data
        target_classes: Target class labels
        epsilon: Step size for FGSM
        data_range: Tuple (min_val, max_val) for input data values
        device: Device to use for computation
        
    Returns:
        Adversarial examples
    """
    # Set model to eval mode for consistency
    model.eval()
    
    # Clone input and set requires_grad
    if device is not None:
        x_adv = x.clone().detach().requires_grad_(True).to(device)
        target_classes = target_classes.to(device)
    else:
        x_adv = x.clone().detach().requires_grad_(True)
        
    # Forward pass
    outputs = model(x_adv)
    
    # Calculate loss with respect to target classes
    loss = loss_fn(outputs, target_classes)
    
    # Backward pass to get gradients
    model.zero_grad()
    loss.backward()
    
    # FGSM update
    # For targeted attacks, we move towards the target class by descending on the loss
    # x' = x - epsilon * sign(nabla_x Loss(f(x), y_target))
    grad = x_adv.grad.detach()
    x_adv = x_adv - epsilon * grad.sign()
    
    # Clamp to valid data range
    min_val, max_val = data_range
    x_adv = torch.clamp(x_adv, min_val, max_val)
    
    # Reset model to train mode
    model.train()
    
    return x_adv.detach()
