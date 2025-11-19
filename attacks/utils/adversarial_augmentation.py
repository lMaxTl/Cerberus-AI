"""
Adversarial Augmentation components for the DataFree Attack.

This module implements adversarial example generation methods for augmenting
the training data in model stealing attacks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union, Dict, Any
import logging

from utils.tabular_patching import apply_ereno_specific_corrections, apply_tabular_corrections

logger = logging.getLogger(__name__)


class DeepFoolAttack:
    """
    Implementation of the DeepFool algorithm for generating adversarial examples.
    
    DeepFool finds the minimal perturbation needed to change the classification
    of an input sample by iteratively moving towards the closest decision boundary.
    """
    
    def __init__(self, max_iterations: int = 50, overshoot: float = 0.02, 
                 norm_type: str = "l2", device: Optional[torch.device] = None):
        """
        Initialize the DeepFool attack.
        
        Args:
            max_iterations: Maximum number of iterations
            overshoot: Overshoot parameter to ensure crossing the boundary
            norm_type: Norm type for perturbation ("l2" or "linf")
            device: Device to use for computations
        """
        self.max_iterations = max_iterations
        self.overshoot = overshoot
        self.norm_type = norm_type.lower()
        self.device = device or torch.device('cpu')
        
        if self.norm_type not in ["l2", "linf"]:
            raise ValueError(f"Unsupported norm type: {norm_type}")
        
        logger.info(f"DeepFool initialized: max_iter={max_iterations}, "
                   f"overshoot={overshoot}, norm={norm_type}")
    
    def generate_adversarial(self, model: nn.Module, inputs: torch.Tensor, 
                           data_range: Tuple[float, float] = (0.0, 1.0),
                           feature_metadata: Optional[Dict] = None,
                           config: Optional[Dict] = None) -> torch.Tensor:
        """
        Generate adversarial examples using DeepFool.
        
        Args:
            model: Target model to attack
            inputs: Input samples to perturb
            data_range: Valid range for input data
            feature_metadata: Metadata about features (for tabular data)
            config: Configuration dictionary
            
        Returns:
            Adversarial examples
        """
        model.eval()
        device = next(model.parameters()).device
        inputs = inputs.to(device)
        adversarial_samples = []
        
        for i in range(inputs.size(0)):
            sample = inputs[i:i+1].clone().detach().requires_grad_(True)
            
            adv_sample = self._deepfool_single_sample(
                model=model,
                sample=sample,
                feature_metadata=feature_metadata or {},
                config=config or {}
            )
            adversarial_samples.append(adv_sample)
        
        return torch.cat(adversarial_samples, dim=0)
    
    def _deepfool_single_sample(self, model: nn.Module, sample: torch.Tensor,
                               feature_metadata: Dict[str, Any],
                               config: Dict[str, Any]) -> torch.Tensor:
        """
        Internal DeepFool implementation for a single sample.
        """
        device = next(model.parameters()).device
        model.eval()

        # Ensure the input sample is on the correct device and detached
        perturbed_sample = sample.clone().detach().to(device)

        # Get initial prediction
        with torch.no_grad():
            initial_logits = model(perturbed_sample)
            initial_pred = initial_logits.argmax().item()
        
        current_pred = initial_pred
        loop_i = 0

        # Main loop to find the perturbation
        while current_pred == initial_pred and loop_i < self.max_iterations:
            
            # We need gradients for this iteration's sample
            perturbed_sample.requires_grad = True
            
            # Perform a single forward pass to get all logits
            logits = model(perturbed_sample)
            
            # --- SEMANTIC MATCH WITH ORIGINAL DEEPFOOL ---
            # 1. Get the gradient for the original predicted class
            logits[0, initial_pred].backward(retain_graph=True)
            # grad_orig might be None if the output is not dependent on the input
            if perturbed_sample.grad is None:
                logger.warning("Gradient for original prediction is None. Stopping.")
                break
            grad_orig = perturbed_sample.grad.data.clone()

            min_pert = float('inf')
            best_pert_vector = None

            # 2. Loop through other classes to find the closest boundary
            for k in range(logits.size(1)):
                if k == initial_pred:
                    continue

                # Zero out gradients before the next backward pass
                perturbed_sample.grad.zero_()

                # 3. Get the gradient for the current target class k
                logits[0, k].backward(retain_graph=True)
                if perturbed_sample.grad is None:
                    continue # Skip if no gradient exists
                
                grad_k = perturbed_sample.grad.data.clone()

                # 4. Calculate perturbation direction (w_k) and magnitude (f_k)
                w_k = grad_k - grad_orig  # Difference of gradients
                f_k = logits[0, k] - logits[0, initial_pred]  # Difference of logits

                # Calculate the perturbation magnitude (l2 norm)
                pert_k = abs(f_k.item()) / (torch.linalg.norm(w_k.flatten()) + 1e-8)

                # Check if this is the smallest perturbation found so far
                if pert_k < min_pert:
                    min_pert = pert_k
                    best_pert_vector = w_k
            # --- END OF SEMANTIC MATCH ---

            if best_pert_vector is None:
                # This is the cause of your warning. It means no valid w_k was found.
                logger.warning("DeepFool could not find a valid perturbation vector. Stopping iteration.")
                break

            # Compute the final perturbation for this iteration
            # Note: The original adds a small epsilon for stability, min_pert is already small.
            perturbation_step = (min_pert * best_pert_vector / (torch.linalg.norm(best_pert_vector) + 1e-8))
            
            # Detach before applying the update
            perturbed_sample = (perturbed_sample.detach() + perturbation_step).to(device)

            # Check the new prediction
            with torch.no_grad():
                current_pred = model(perturbed_sample).argmax().item()
            
            loop_i += 1

        # Apply the final overshoot and detach
        # The total perturbation is implicitly accumulated in perturbed_sample
        final_perturbed_sample = sample + (1 + self.overshoot) * (perturbed_sample - sample)
        final_perturbed_sample = final_perturbed_sample.detach()

        # Apply patching to the final adversarial example
        # attack_config = config.get("attack_params", {})
        patched_sample = apply_tabular_corrections(final_perturbed_sample, feature_metadata, device)
        
        # RAC Patching removed as per user request
        # use_rac_patching = attack_config.get("use_rac_patching", False)
        # if rac_model and use_rac_patching:
        #     patched_sample = apply_rac_patching(patched_sample, rac_model)
            
        return patched_sample


class AdversarialAugmenter:
    """
    Main class for adversarial augmentation in the DataFree attack.
    
    Coordinates different adversarial attack methods and provides a unified
    interface for generating adversarial examples.
    """
    
    def __init__(self, method: str = "deepfool", device: Optional[torch.device] = None,
                 **method_kwargs):
        """
        Initialize the adversarial augmenter.
        
        Args:
            method: Adversarial method to use ("deepfool", "fgsm")
            device: Device to use for computations
            **method_kwargs: Additional arguments for the specific method
        """
        self.method = method.lower()
        self.device = device or torch.device('cpu')
        
        # Initialize the specific attack method
        if self.method == "deepfool":
            self.attack = DeepFoolAttack(device=device, **method_kwargs)
        else:
            raise ValueError(f"Unknown adversarial method: {method}")
        
        logger.info(f"Adversarial Augmenter initialized with method={method}")
    
    def generate_adversarial_samples(self, substitute_model: nn.Module, 
                                   clean_samples: torch.Tensor,
                                   data_range: Tuple[float, float] = (0.0, 1.0),
                                   feature_metadata: Optional[Dict] = None) -> torch.Tensor:
        """
        Generate adversarial versions of clean samples.
        
        Args:
            substitute_model: Current substitute model to attack
            clean_samples: Clean samples to perturb
            data_range: Valid range for input data
            feature_metadata: Metadata about features
            
        Returns:
            Adversarial examples
        """
        if clean_samples.size(0) == 0:
            return torch.empty_like(clean_samples)
        
        logger.debug(f"Generating adversarial samples for {clean_samples.size(0)} clean samples")
        
        # Ensure clean_samples is on the same device as the model/attack
        clean_samples = clean_samples.to(self.device)

        # Generate adversarial examples
        adversarial_samples = self.attack.generate_adversarial(
            model=substitute_model,
            inputs=clean_samples, 
            data_range=data_range,
            feature_metadata=feature_metadata
        ) 
        
        # Compute perturbation statistics
        # Ensure clean_samples is on the same device as adversarial_samples for subtraction
        perturbations = adversarial_samples - clean_samples.to(adversarial_samples.device)
        perturbation_norms = torch.norm(perturbations.view(perturbations.size(0), -1), dim=1)
        
        logger.debug(f"Generated adversarial samples with perturbation norms: "
                    f"mean={perturbation_norms.mean():.6f}, "
                    f"std={perturbation_norms.std():.6f}, "
                    f"max={perturbation_norms.max():.6f}")
        
        return adversarial_samples
    
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Get information about the adversarial attack configuration.
        
        Returns:
            Dictionary with attack information
        """
        info: Dict[str, Any] = {
            'method': self.method,
            'device': str(self.device)
        }
        
        # Add method-specific information
        if isinstance(self.attack, DeepFoolAttack):
            if hasattr(self.attack, 'max_iterations'):
                info['max_iterations'] = str(self.attack.max_iterations)
            if hasattr(self.attack, 'overshoot'):
                info['overshoot'] = str(self.attack.overshoot)
            if hasattr(self.attack, 'norm_type'):
                info['norm_type'] = str(self.attack.norm_type)

        return info


def create_adversarial_augmenter(method: str, device: Optional[torch.device] = None,
                               **kwargs) -> AdversarialAugmenter:
    """
    Factory function to create adversarial augmenters.
    
    Args:
        method: Adversarial method ("deepfool", "fgsm")
        device: Device to use for computations
        **kwargs: Additional arguments for the specific method
        
    Returns:
        AdversarialAugmenter instance
    """
    return AdversarialAugmenter(method=method, device=device, **kwargs)

