"""
Papernot Saliency Map Attack utility module.

This module provides utility functions for the Papernot saliency map attack.
"""

import torch
import torch.nn as nn
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)

def papernot_saliency_map(
    model: nn.Module,
    x: torch.Tensor,
    target_class: int,
    theta: float = 0.1,
    max_features: int = 100,
    max_iter: int = 100,
    increase: bool = True,
    data_range: Tuple[float, float] = (-1.0, 1.0),
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """
    Generates an adversarial example using the Papernot et al. saliency map algorithm
    for source-target misclassification.
    
    Args:
        model: The model to attack
        x: Input data
        target_class: Target class for misclassification
        theta: Perturbation value for each feature
        max_features: Maximum number of features to perturb
        max_iter: Maximum number of iterations
        increase: Whether to increase (True) or decrease (False) feature values
        data_range: Tuple (min_val, max_val) for input data values
        device: Device to use for computation
        
    Returns:
        Adversarial example
    """
    # Set model to eval mode for consistent behavior
    model.eval()
    
    # Use the device of x if not specified
    if device is None:
        device = x.device
    else:
        x = x.to(device)
        model = model.to(device)
    
    min_val, max_val = data_range
    
    # Initialize adversarial example
    x_adv = x.clone().detach().requires_grad_(True)
    
    # Determine number of classes
    num_classes = -1
    try:
        with torch.no_grad():
            dummy_out = model(x_adv)
            num_classes = dummy_out.shape[-1]
        
        if num_classes <= 0:
            raise ValueError("Could not determine number of classes.")
    except Exception as e:
        logger.error(f"Could not determine num_classes: {e}")
        return x.detach()
    
    # Track perturbed features
    perturbed_features_mask = torch.zeros_like(x_adv.view(-1), dtype=torch.bool, device=device)
    num_perturbed = 0
    
    # Ensure max_iter is reasonable
    if max_iter < max_features:
        logger.debug(f"max_iter ({max_iter}) is less than max_features ({max_features}). "
                    f"Setting max_iter = max_features * 2 for safety.")
        max_iter = max_features * 2
    
    # Main attack loop
    for iteration in range(max_iter):
        # Check current prediction
        with torch.no_grad():
            outputs_pred = model(x_adv)
            current_pred = outputs_pred.argmax(dim=1).item()
        
        # Stop if target class is reached or max features perturbed
        if current_pred == target_class:
            logger.debug(f"Iteration {iteration}: Model already predicts target class {target_class}. Stopping.")
            break
        
        if num_perturbed >= max_features:
            logger.debug(f"Iteration {iteration}: Reached max_features limit ({max_features}). Stopping.")
            break
        
        # Compute Jacobian
        jacobian_rows = []
        
        # Ensure x_adv requires grad
        if not x_adv.requires_grad:
            x_adv.requires_grad_(True)
        
        # Perform one forward pass before calculating gradients
        outputs = model(x_adv)
        
        for k in range(num_classes):
            # Zero gradients before calculating for class k
            if x_adv.grad is not None:
                x_adv.grad.zero_()
            
            # Calculate gradient for the k-th output class
            grad_output_k = torch.zeros_like(outputs)
            grad_output_k[0, k] = 1.0
            
            try:
                # Use retain_graph=True to keep the computation graph
                gradients = torch.autograd.grad(
                    outputs=outputs,
                    inputs=x_adv,
                    grad_outputs=grad_output_k,
                    retain_graph=True,
                    create_graph=False
                )[0]
                jacobian_rows.append(gradients.view(-1))
            except Exception as e:
                logger.error(f"Error computing gradient for class {k}: {e}")
                jacobian_rows = []  # Clear potentially incomplete jacobian
                break  # Break the k-loop
        
        # Check if Jacobian calculation was successful
        if not jacobian_rows or len(jacobian_rows) != num_classes:
            logger.error(f"Jacobian calculation failed or was incomplete "
                        f"({len(jacobian_rows)}/{num_classes} rows). Stopping iteration.")
            break
        
        jacobian = torch.stack(jacobian_rows)
        
        # Compute alpha and beta for saliency map
        alpha = jacobian[target_class]
        beta = jacobian.sum(dim=0) - alpha
        
        # Calculate Saliency Map
        condition_mask = (alpha > 1e-6) & (beta < -1e-6)
        saliency_map = torch.where(condition_mask, alpha * (-beta), torch.tensor(0.0, device=device))
        saliency_map[perturbed_features_mask] = -1  # Mask out already perturbed features
        
        if saliency_map.max() <= 0:
            logger.warning(f"Iteration {iteration}: No suitable features found with positive saliency. Stopping.")
            break
        
        # Select and perturb feature
        best_feature_idx = saliency_map.argmax()
        
        with torch.no_grad():
            x_adv_new = x_adv.clone()
            perturbation_value = theta if increase else -theta
            x_adv_flat = x_adv_new.view(-1)
            x_adv_flat[best_feature_idx] += perturbation_value
            x_adv_new = torch.clamp(x_adv_new, min=min_val, max=max_val)
        
        # Update adversarial example
        x_adv = x_adv_new.detach().requires_grad_(True)
        
        # Update tracking
        perturbed_features_mask[best_feature_idx] = True
        num_perturbed += 1
    
    # Final cleanup
    if x_adv.grad is not None:
        x_adv.grad.zero_()
    
    # Reset model to train mode if needed
    model.train()
    
    return x_adv.detach()
