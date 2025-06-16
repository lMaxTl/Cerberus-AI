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
                           feature_metadata: Optional[Dict] = None) -> torch.Tensor:
        """
        Generate adversarial examples using DeepFool.
        
        Args:
            model: Target model to attack
            inputs: Input samples to perturb
            data_range: Valid range for input data
            feature_metadata: Metadata about features (for tabular data)
            
        Returns:
            Adversarial examples
        """
        model.eval()
        adversarial_samples = []
        
        for i in range(inputs.size(0)):
            sample = inputs[i:i+1].clone().to(self.device)
            sample.requires_grad_(True)
            
            adv_sample = self._deepfool_single_sample(
                model, sample, data_range, feature_metadata
            )
            adversarial_samples.append(adv_sample.cpu())
        
        return torch.cat(adversarial_samples, dim=0)
    
    def _deepfool_single_sample(self, model: nn.Module, sample: torch.Tensor,
                               data_range: Tuple[float, float],
                               feature_metadata: Optional[Dict] = None) -> torch.Tensor:
        """
        Apply DeepFool to a single sample.
        
        Args:
            model: Target model
            sample: Single input sample
            data_range: Valid range for input data
            feature_metadata: Metadata about features
            
        Returns:
            Adversarial example
        """
        original_sample = sample.clone()
        perturbed_sample = sample.clone()
        perturbed_sample.requires_grad_(True)
        
        # Get initial prediction
        with torch.no_grad():
            initial_logits = model(perturbed_sample)
            initial_pred = torch.argmax(initial_logits, dim=1).item()
        
        num_classes = initial_logits.size(1)
        
        for iteration in range(self.max_iterations):
            # Ensure gradient computation is enabled
            perturbed_sample = perturbed_sample.detach().requires_grad_(True)
            
            # Forward pass
            logits = model(perturbed_sample)
            current_pred = torch.argmax(logits, dim=1).item()
            
            # Check if we've successfully changed the prediction
            if current_pred != initial_pred:
                logger.debug(f"DeepFool converged after {iteration} iterations")
                break
            
            # Compute gradients for all classes
            gradients = []
            for k in range(num_classes):
                if k == initial_pred:
                    continue
                
                # Zero gradients
                if perturbed_sample.grad is not None:
                    perturbed_sample.grad.zero_()
                
                # Compute gradient of (f_k - f_original_class)
                diff = logits[0, k] - logits[0, initial_pred]
                diff.backward(retain_graph=True)
                
                if perturbed_sample.grad is not None:
                    grad = perturbed_sample.grad.clone()
                    gradients.append((k, grad, diff.item()))
            
            if not gradients:
                logger.warning("No gradients computed, stopping DeepFool")
                break
            
            # Find the closest decision boundary
            min_distance = float('inf')
            best_perturbation = None
            
            for k, grad, diff_value in gradients:
                if self.norm_type == "l2":
                    # L2 norm: distance = |diff| / ||grad||_2
                    grad_norm = torch.norm(grad.flatten())
                    if grad_norm > 1e-8:  # Avoid division by zero
                        distance = abs(diff_value) / grad_norm
                        perturbation = (diff_value / (grad_norm * grad_norm)) * grad
                    else:
                        continue
                elif self.norm_type == "linf":
                    # L∞ norm: distance = |diff| / ||grad||_∞
                    grad_norm = torch.max(torch.abs(grad.flatten()))
                    if grad_norm > 1e-8:
                        distance = abs(diff_value) / grad_norm
                        perturbation = (diff_value / grad_norm) * torch.sign(grad)
                    else:
                        continue
                
                if distance < min_distance:
                    min_distance = distance
                    best_perturbation = perturbation
            
            if best_perturbation is None:
                logger.warning("No valid perturbation found, stopping DeepFool")
                break
            
            # Apply perturbation with overshoot
            perturbation = (1 + self.overshoot) * best_perturbation
            perturbed_sample = perturbed_sample.detach() + perturbation
            
            # Clamp to valid range
            min_val, max_val = data_range
            perturbed_sample = torch.clamp(perturbed_sample, min_val, max_val)
            
            # Apply feature-specific constraints if available
            if feature_metadata is not None:
                perturbed_sample = self._apply_feature_constraints(
                    perturbed_sample, feature_metadata
                )
        
        return perturbed_sample.detach()
    
    def _apply_feature_constraints(self, sample: torch.Tensor, 
                                  feature_metadata: Dict) -> torch.Tensor:
        """
        Apply feature-specific constraints for tabular data.
        
        Args:
            sample: Sample to constrain
            feature_metadata: Metadata about features
            
        Returns:
            Constrained sample
        """
        # This is a placeholder for feature-specific constraints
        # In practice, you might have categorical features that should remain unchanged,
        # or continuous features with specific ranges
        
        constrained_sample = sample.clone()
        
        # Example: If we have categorical features, we might want to keep them unchanged
        # or round them to the nearest valid category
        
        return constrained_sample


class FGSMAttack:
    """
    Fast Gradient Sign Method (FGSM) for generating adversarial examples.
    
    A simpler alternative to DeepFool that uses the sign of the gradient
    to generate adversarial perturbations.
    """
    
    def __init__(self, epsilon: float = 0.1, targeted: bool = False,
                 device: Optional[torch.device] = None):
        """
        Initialize the FGSM attack.
        
        Args:
            epsilon: Perturbation magnitude
            targeted: Whether to perform targeted attack
            device: Device to use for computations
        """
        self.epsilon = epsilon
        self.targeted = targeted
        self.device = device or torch.device('cpu')
        
        logger.info(f"FGSM initialized: epsilon={epsilon}, targeted={targeted}")
    
    def generate_adversarial(self, model: nn.Module, inputs: torch.Tensor,
                           labels: Optional[torch.Tensor] = None,
                           target_labels: Optional[torch.Tensor] = None,
                           data_range: Tuple[float, float] = (0.0, 1.0),
                           feature_metadata: Optional[Dict] = None) -> torch.Tensor:
        """
        Generate adversarial examples using FGSM.
        
        Args:
            model: Target model to attack
            inputs: Input samples to perturb
            labels: True labels (for untargeted attack)
            target_labels: Target labels (for targeted attack)
            data_range: Valid range for input data
            feature_metadata: Metadata about features
            
        Returns:
            Adversarial examples
        """
        model.eval()
        inputs = inputs.to(self.device)
        inputs.requires_grad_(True)
        
        # Forward pass
        outputs = model(inputs)
        
        # Compute loss
        if self.targeted and target_labels is not None:
            # Targeted attack: minimize loss for target class
            target_labels = target_labels.to(self.device)
            loss = F.cross_entropy(outputs, target_labels)
            loss_multiplier = -1  # Minimize loss
        else:
            # Untargeted attack: maximize loss for true class
            if labels is None:
                # Use model's prediction as the "true" label
                labels = torch.argmax(outputs, dim=1)
            labels = labels.to(self.device)
            loss = F.cross_entropy(outputs, labels)
            loss_multiplier = 1  # Maximize loss
        
        # Compute gradients
        loss.backward()
        
        # Generate perturbation
        perturbation = loss_multiplier * self.epsilon * torch.sign(inputs.grad)
        
        # Apply perturbation
        adversarial_inputs = inputs + perturbation
        
        # Clamp to valid range
        min_val, max_val = data_range
        adversarial_inputs = torch.clamp(adversarial_inputs, min_val, max_val)
        
        # Apply feature-specific constraints if available
        if feature_metadata is not None:
            adversarial_inputs = self._apply_feature_constraints(
                adversarial_inputs, feature_metadata
            )
        
        return adversarial_inputs.detach()
    
    def _apply_feature_constraints(self, sample: torch.Tensor, 
                                  feature_metadata: Dict) -> torch.Tensor:
        """Apply feature-specific constraints for tabular data."""
        # Similar to DeepFool implementation
        return sample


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
        elif self.method == "fgsm":
            self.attack = FGSMAttack(device=device, **method_kwargs)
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
        elif isinstance(self.attack, FGSMAttack):
            if hasattr(self.attack, 'epsilon'):
                info['epsilon'] = str(self.attack.epsilon)
            if hasattr(self.attack, 'targeted'):
                info['targeted'] = str(self.attack.targeted)
        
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

