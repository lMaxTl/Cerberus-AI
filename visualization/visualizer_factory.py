"""
Visualization factory module.

This module provides factory functions for creating visualizers.
"""

import logging
from typing import Dict, Any, Optional, Union, Type

from core.registry import visualizer_registry
from visualization.interfaces.base_visualizer import BaseVisualizer
from models.interfaces.model_interface import ModelInterface
from attacks.interfaces.attack_interface import AttackInterface

logger = logging.getLogger(__name__)

class VisualizerFactory:
    """
    Factory class for creating visualizers.
    
    This class provides methods for creating visualizers based on configuration.
    """
    
    @staticmethod
    def create_visualizer(
        visualizer_type: str,
        config: Dict[str, Any],
        **kwargs
    ) -> BaseVisualizer:
        """
        Create a visualizer based on configuration.
        
        Args:
            visualizer_type: Type of visualizer to create
            config: Configuration dictionary
            **kwargs: Additional keyword arguments to pass to the visualizer
            
        Returns:
            Instantiated visualizer
        """
        # Check if visualizer type is registered
        if visualizer_type not in visualizer_registry.list():
            raise ValueError(f"Visualizer type '{visualizer_type}' not found in registry. "
                           f"Available types: {visualizer_registry.list()}")
        
        # Get visualizer class
        visualizer_class = visualizer_registry.get(visualizer_type)
        
        # Create visualizer
        try:
            visualizer = visualizer_class(**config, **kwargs)
            logger.info(f"Created visualizer of type '{visualizer_type}'")
            return visualizer
        except Exception as e:
            logger.error(f"Error creating visualizer of type '{visualizer_type}': {e}")
            raise
    
    @staticmethod
    def create_model_comparison_visualizer(
        original_model: ModelInterface,
        stolen_model: ModelInterface,
        output_dir: str = './visualizations',
        **kwargs
    ) -> BaseVisualizer:
        """
        Create a model comparison visualizer.
        
        Args:
            original_model: Original model
            stolen_model: Stolen model
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
            
        Returns:
            ModelComparisonVisualizer instance
        """
        config = {
            'original_model': original_model,
            'stolen_model': stolen_model,
            'output_dir': output_dir
        }
        
        return VisualizerFactory.create_visualizer('model_comparison_visualizer', config, **kwargs)
    
    @staticmethod
    def create_detection_visualizer(
        output_dir: str = './visualizations',
        **kwargs
    ) -> BaseVisualizer:
        """
        Create a detection visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
            
        Returns:
            DetectionVisualizer instance
        """
        config = {
            'output_dir': output_dir
        }
        
        return VisualizerFactory.create_visualizer('detection_visualizer', config, **kwargs)
    
    @staticmethod
    def create_attack_visualizer(
        output_dir: str = './visualizations',
        **kwargs
    ) -> BaseVisualizer:
        """
        Create an attack visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
            
        Returns:
            AttackVisualizer instance
        """
        config = {
            'output_dir': output_dir
        }
        
        return VisualizerFactory.create_visualizer('attack_visualizer', config, **kwargs)
