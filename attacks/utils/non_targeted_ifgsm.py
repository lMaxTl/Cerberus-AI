"""
Non-Targeted IFGSM Attack utility module.

This module provides utility functions for non-targeted IFGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

def non_targeted_ifgsm(
    model: nn.Module,
    loss_fn: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    epsilon: float,
    alpha: float,
    num_iter: int,
    min_val: float = -1.0, 
    max_val: float = 1.0, 
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Performs the Iterative Fast Gradient Sign Method (I-FGSM) for Non-Targeted Attacks.
    
    The goal is to maximize the loss with respect to the correct label y.
    
    Args:
        model: The model to attack
        loss_fn: The loss function (e.g. nn.CrossEntropyLoss)
        x: The original input tensor
        y: The correct label tensor
        epsilon: The maximum L-infinity perturbation
        alpha: The step size per iteration
        num_iter: The number of iterations
        min_val: The minimum valid value for the data (for clipping)
        max_val: The maximum valid value for the data (for clipping)
        device: The device on which the calculations should be performed
        
    Returns:
        The adversarial tensor x_adv
    """
    # Set model to eval mode for consistency
    model.eval()
    
    # Move data to device if specified
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    
    # Start with the original image
    x_adv = x.clone().detach()
    
    for _ in range(num_iter):
        x_adv.requires_grad_(True)  # Enable gradients for this step
        
        # Forward pass
        outputs = model(x_adv)
        loss = loss_fn(outputs, y)
        
        # Backward pass
        model.zero_grad()
        loss.backward()
        
        # Get gradients and perform FGSM update
        grad = x_adv.grad.detach()
        # Step in direction of the gradient to maximize the loss
        x_adv = x_adv.detach() + alpha * grad.sign()
        
        # Projection: Ensure x_adv stays within the epsilon neighborhood of x
        eta = torch.clamp(x_adv - x, min=-epsilon, max=epsilon)
        x_adv = x + eta  # Add the clipped perturbation to the original
        
        # Clipping: Ensure x_adv stays within the valid data range
        x_adv = torch.clamp(x_adv, min=min_val, max=max_val)
    
    # Reset model to train mode
    model.train()
    
    return x_adv.detach()
