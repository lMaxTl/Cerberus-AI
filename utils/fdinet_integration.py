"""
Integration module for FDINet defense.

This module provides integration functionality for the FDINet defense mechanism
with the defended model in the framework.
"""

import torch
import logging
from typing import Optional, Dict, Any

from defenses.fdinet_defense import FDINetDefense
from defenses.utils.fdinet.fdinet_feature_extractor import FeatureExtractor
from models.interfaces.model_interface import ModelInterface
from models.defended_model import DefendedModel

logger = logging.getLogger(__name__)

def create_fdinet_defended_model(
    target_model: ModelInterface,
    training_data: Optional[torch.utils.data.DataLoader] = None,
    num_anchor_samples_per_class: int = 10,
    layer_indices: Optional[list] = None,
    detection_threshold: float = 0.5,
    device: Optional[str] = None,
    **kwargs
) -> DefendedModel:
    """
    Creates a model defended by FDINet.
    
    Args:
        target_model: The target model to defend
        training_data: DataLoader containing training data for anchor sample selection
        num_anchor_samples_per_class: Number of anchor samples per class
        layer_indices: Indices of layers to extract features from
        detection_threshold: Threshold for detection
        device: Device to use
        **kwargs: Additional arguments for FDINetDefense
        
    Returns:
        DefendedModel with FDINet defense
    """
    # Create FDINet defense
    fdinet = FDINetDefense(
        num_anchor_samples_per_class=num_anchor_samples_per_class,
        layer_indices=layer_indices,
        detection_threshold=detection_threshold,
        device=device,
        **kwargs
    )
    
    # Create feature extractor
    if hasattr(target_model, 'model'):
        feature_extractor = FeatureExtractor(target_model.model, layer_indices)
        fdinet.set_feature_extractor(feature_extractor.get_extractor_function())
    else:
        logger.warning("Target model does not have a 'model' attribute. FDINet may not work correctly.")
    
    # Initialize with training data if provided
    if training_data is not None:
        # Collect a subset of training data for anchor samples
        training_samples = []
        training_labels = []
        
        # Limit the number of samples to process
        max_samples = num_anchor_samples_per_class * 10  # Collect more than needed to ensure enough per class
        sample_count = 0
        
        for inputs, labels in training_data:
            for input_tensor, label in zip(inputs, labels):
                training_samples.append(input_tensor)
                training_labels.append(label.item())
                sample_count += 1
                if sample_count >= max_samples:
                    break
            if sample_count >= max_samples:
                break
        
        # Initialize FDINet with collected samples
        fdinet.initialize_with_training_data(training_samples, training_labels, target_model)
    
    # Create defended model
    defended_model = DefendedModel(target_model, fdinet, device)
    
    logger.info(f"Created FDINet defended model with {num_anchor_samples_per_class} anchor samples per class")
    
    return defended_model
