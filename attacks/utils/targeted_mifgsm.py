"""
Targeted MIFGSM Attack utility module.

This module provides utility functions for targeted MIFGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

def targeted_mifgsm_attack(
    model: nn.Module,
    loss_fn: nn.Module,
    x: torch.Tensor,
    target_labels: torch.Tensor,
    eps: float = 8 / 255,
    alpha: float = 2 / 255,
    steps: int = 10,
    decay: float = 1.0,
    data_range: Tuple[float, float] = (-1.0, 1.0),
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Performs the Targeted MI-FGSM attack from the paper 'Boosting Adversarial Attacks with Momentum'
    [https://arxiv.org/abs/1710.06081]
    
    Distance Measure: Linf
    
    Args:
        model: The model to attack
        loss_fn: The loss function to use
        x: Input data, shape (N, C, H, W)
        target_labels: Target labels for targeted attack
        eps: Maximum perturbation (Linf norm)
        alpha: Step size for each iteration
        steps: Number of attack iterations
        decay: Momentum factor
        data_range: Tuple (min_val, max_val) for input data values
        device: Device to use for computation
        
    Returns:
        Adversarial examples, shape (N, C, H, W)
        
    Raises:
        ValueError: If target_labels is None or inputs are not on the same device
    """
    # Use the device of x if not specified
    if device is None:
        device = x.device
    else:
        x = x.to(device)
        target_labels = target_labels.to(device)
    
    if target_labels is None:
        raise ValueError("target_labels must be provided for targeted attacks.")
    
    if x.device != target_labels.device:
        raise ValueError(f"Input images and target_labels must be on the same device, "
                       f"but got {x.device} and {target_labels.device}")
    
    # save original model state and set to eval mode
    original_model_state = model.training
    model.eval()
    
    target_labels = target_labels.detach()
    
    # Ensure inputs are detached clones on the correct device
    x = x.clone().detach()
    
    # Initialize momentum and adversarial example
    momentum = torch.zeros_like(x).detach()
    adv_x = x.clone().detach()
    
    # Get data range bounds
    x_min, x_max = data_range
    
    # Perform iterative attack
    for _ in range(steps):
        adv_x.requires_grad = True
        
        # Forward pass
        outputs = model(adv_x)
        
        # Calculate loss (negative for targeted attack to minimize loss for target)
        cost = -loss_fn(outputs, target_labels)
        
        # Compute gradients
        grad = torch.autograd.grad(
            cost, adv_x, retain_graph=False, create_graph=False
        )[0]
        
        # Normalize gradients
        norm = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True)
        grad = grad / (norm + 1e-12)
        
        # Apply momentum
        grad = grad + momentum * decay
        momentum = grad
        
        # Update adversarial example
        adv_x = adv_x.detach() + alpha * momentum.sign()
        
        # Project back to epsilon ball and valid data range
        delta = torch.clamp(adv_x - x, min=-eps, max=eps)
        adv_x = torch.clamp(x + delta, min=x_min, max=x_max).detach()
    
    # Restore model state
    model.train(original_model_state)

    return adv_x
