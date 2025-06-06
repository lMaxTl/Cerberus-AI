"""
Targeted MIFGSM Attack utility module.

This module provides utility functions for targeted MIFGSM attacks.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import logging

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
    log_this_batch_sample_details = True
    for _ in range(steps):
        if _ == 0 and log_this_batch_sample_details and x.size(0) > 0:
            # We'll log details for the first sample in the batch (index 0)
            # This entire 'if' block is new for logging
            do_detailed_logging_this_iteration = True
        else:
            do_detailed_logging_this_iteration = False
    
        adv_x.requires_grad = True
        
        # Forward pass
        outputs = model(adv_x)
        
        # Calculate loss (negative for targeted attack to minimize loss for target)
        cost = loss_fn(outputs, target_labels)
        
        # Compute gradients
        grad = torch.autograd.grad(
            cost, adv_x, retain_graph=False, create_graph=False
        )[0]
        
        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): current_grad (sample 0, sum): {torch.sum(grad[0])}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): current_grad (sample 0, abs_mean): {torch.mean(torch.abs(grad[0]))}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): current_grad (sample 0, first 3 flat): {grad[0].flatten()[:3]}")

        # Normalize gradients
        if grad.ndim == 4:
            grad_norm_factor = torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True) + 1e-12
        elif grad.ndim == 2:
            grad_norm_factor = torch.mean(torch.abs(grad), dim=1, keepdim=True) + 1e-12
        else:
            raise ValueError(f"Unsupported gradient dimension: {grad.ndim}")

        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): grad_norm_factor (sample 0): {grad_norm_factor[0].item()}")
        normalized_current_grad = grad / grad_norm_factor
        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): normalized_current_grad (sample 0, sum): {torch.sum(normalized_current_grad[0])}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): normalized_current_grad (sample 0, first 3 flat): {normalized_current_grad[0].flatten()[:3]}")
            
        
        # Apply momentum
        momentum = momentum * decay + normalized_current_grad
        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): momentum (sample 0, sum): {torch.sum(momentum[0])}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): momentum (sample 0, first 3 flat): {momentum[0].flatten()[:3]}")
        
        
        # Update adversarial example
        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): alpha: {alpha}")
            signed_momentum_sample_flat = momentum.sign()[0].flatten()
            logger.debug(f"MIFGSM_DETAIL (iter {_}): momentum.sign() (sample 0, sum of signs): {torch.sum(signed_momentum_sample_flat)}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): momentum.sign() (sample 0, first 3 flat): {signed_momentum_sample_flat[:3]}")
            delta_x_sample = -alpha * momentum.sign()[0]
            logger.debug(f"MIFGSM_DETAIL (iter {_}): delta_x step (sample 0, sum): {torch.sum(delta_x_sample)}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): delta_x step (sample 0, first 3 flat): {delta_x_sample.flatten()[:3]}")
            logger.debug(f"MIFGSM_DETAIL (iter {_}): adv_x before update (sample 0, first 3 flat): {adv_x.detach()[0].flatten()[:3]}")
        adv_x = adv_x.detach() - alpha * momentum.sign()
        
        # Project back to epsilon ball and valid data range
        delta = torch.clamp(adv_x - x, min=-eps, max=eps)
        adv_x = torch.clamp(x + delta, min=x_min, max=x_max).detach()

        if do_detailed_logging_this_iteration:
            logger.debug(f"MIFGSM_DETAIL (iter {_}): adv_x after update & clamp (sample 0, first 3 flat): {adv_x[0].flatten()[:3]}")
            # Once details for this batch sample are logged for the first iteration, don't log again for this call to targeted_mifgsm_attack
            log_this_batch_sample_details = False
    
    # Restore model state
    model.train(original_model_state)

    return adv_x
