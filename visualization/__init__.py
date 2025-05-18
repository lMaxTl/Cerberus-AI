"""
Visualization module initialization.

This module initializes the visualization components and registers them in the registry.
"""

# Import all visualizers to register them
from visualization.model_comparison_visualizer import ModelComparisonVisualizer
from visualization.detection_visualizer import DetectionVisualizer
from visualization.attack_visualizer import AttackVisualizer

# Import factory for convenience
from visualization.visualizer_factory import VisualizerFactory

__all__ = [
    'ModelComparisonVisualizer',
    'DetectionVisualizer',
    'AttackVisualizer',
    'VisualizerFactory'
]
