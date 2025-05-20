"""
Feature extractor for FDINet defense.

This module provides functionality to extract features from model layers
for use with the FDINet defense mechanism.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Callable
import logging

logger = logging.getLogger(__name__)

class FeatureExtractor:
    """
    Extracts features from specified layers of a PyTorch model.
    
    This class is used by the FDINet defense to extract intermediate layer
    features for calculating Feature Distortion Index (FDI).
    """
    
    def __init__(self, model: nn.Module, layer_names: Optional[List[str]] = None):
        """
        Initializes the feature extractor.
        
        Args:
            model: PyTorch model to extract features from
            layer_names: Optional list of layer names to extract features from.
                        If None, tries to extract from all layers.
        """
        self.model = model
        self.layer_names = layer_names
        self.features = {}
        self.hooks = []
        
        # Register hooks for feature extraction
        self._register_hooks()
        
        logger.info(f"FeatureExtractor initialized for {len(self.hooks)} layers")
    
    def _register_hooks(self):
        """
        Registers forward hooks on model layers to extract features.
        """
        # Clear any existing hooks
        self._remove_hooks()
        
        # Function to register hook for a layer
        def _register_hook(layer, name):
            def hook(module, input, output):
                # Store the output features
                self.features[name] = output.detach()
            
            return layer.register_forward_hook(hook)
        
        # If specific layer names are provided, register hooks only for those layers
        if self.layer_names:
            for name, layer in self.model.named_modules():
                if name in self.layer_names:
                    self.hooks.append(_register_hook(layer, name))
        else:
            # Otherwise, register hooks for all suitable layers
            for name, layer in self.model.named_modules():
                # Skip the main model itself
                if name == '':
                    continue
                
                # Register hook for the layer
                self.hooks.append(_register_hook(layer, name))
        
        logger.debug(f"Registered hooks for {len(self.hooks)} layers")
    
    def _remove_hooks(self):
        """
        Removes all registered hooks.
        """
        for hook in self.hooks:
            hook.remove()
        
        self.hooks = []
        logger.debug("Removed all hooks")
    
    def extract_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extracts features from the model for the given input.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary mapping layer names to feature tensors
        """
        # Clear previous features
        self.features = {}
        
        # Forward pass through the model
        with torch.no_grad():
            self.model(x)
        
        # Process features (flatten for easier comparison)
        processed_features = {}
        for name, feature in self.features.items():
            # Handle different output types
            if isinstance(feature, torch.Tensor):
                # Flatten features for easier comparison
                processed_features[name] = feature.view(feature.size(0), -1)
            
        return processed_features
    
    def get_extractor_function(self) -> Callable:
        """
        Returns a function that extracts features from the model.
        
        Returns:
            Function that takes an input tensor and returns a dictionary of features
        """
        def extractor_function(x: torch.Tensor) -> Dict[str, torch.Tensor]:
            return self.extract_features(x)
        
        return extractor_function
    
    def __del__(self):
        """
        Cleanup when the object is deleted.
        """
        self._remove_hooks()
