"""
Targeted MIFGSM Attack utility module.

This module provides utility functions for targeted MIFGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, Optional, Tuple
import logging

from utils.tabular_patching import apply_ereno_specific_corrections, apply_tabular_corrections

logger = logging.getLogger(__name__)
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
    device: Optional[torch.device] = None,
    feature_metadata: Optional[Dict[str, Any]] = None,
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

    is_tabular = feature_metadata is not None
    editable_mask_tensor: Optional[torch.Tensor] = None
    if is_tabular and 'editable_mask' in feature_metadata:
        mask_from_meta = feature_metadata['editable_mask']
        if isinstance(mask_from_meta, torch.Tensor):
            editable_mask_tensor = mask_from_meta.to(device).float() 
            if editable_mask_tensor.shape[0] != x.shape[1]:
                 raise ValueError("Editable mask shape does not match number of features.")
        else: 
            editable_mask_tensor = torch.tensor(mask_from_meta, dtype=torch.float, device=device)
    
    # Perform iterative attack
    for _ in range(steps):
        adv_x.requires_grad = True
        
        # Forward pass
        outputs = model(adv_x)
        
        # Calculate loss (negative for targeted attack to minimize loss for target)
        cost = loss_fn(outputs, target_labels)
        
        # Compute gradients
        grad = torch.autograd.grad(
            cost, adv_x, retain_graph=False, create_graph=False
        )[0]
        
        if is_tabular and editable_mask_tensor is not None:
            grad = grad * editable_mask_tensor # Apply editability constraint

        # Normalize gradients
        if grad.ndim == 4:
            grad_norm_factor = torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True) + 1e-12
        elif grad.ndim == 2:
            grad_norm_factor = torch.mean(torch.abs(grad), dim=1, keepdim=True) + 1e-12
        else:
            raise ValueError(f"Unsupported gradient dimension: {grad.ndim}")

        normalized_current_grad = grad / grad_norm_factor

        # Apply momentum
        momentum = momentum * decay + normalized_current_grad

        
        # Update adversarial example
        adv_x = adv_x.detach() - alpha * momentum.sign()

        # Project back to epsilon ball and valid data range
        delta = torch.clamp(adv_x - x, min=-eps, max=eps)
        adv_x = torch.clamp(x + delta, min=x_min, max=x_max).detach()
        
        if is_tabular:
            adv_x = apply_tabular_corrections(adv_x, feature_metadata, device)
            
            if feature_metadata.get("dataset_name_for_specific_corrections") == "ERENO":
                adv_x = apply_ereno_specific_corrections(adv_x, feature_metadata, device) 

        adv_x = adv_x.detach()
    
    # Restore model state
    model.train(original_model_state)

    return adv_x
