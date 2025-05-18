"""
Debug script for ModelComparisonVisualizer validation.

This script provides detailed debugging for the ModelComparisonVisualizer
to identify and fix validation issues.
"""

import os
import sys
import logging
import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualization.visualizer_factory import VisualizerFactory
from models.mnist_model import MNISTModel
from core.resource_manager import ResourceManager

def create_dummy_models():
    """
    Create dummy models for testing.
    
    Returns:
        Tuple of (original_model, stolen_model)
    """
    # Create resource manager
    resource_manager = ResourceManager(device='cpu')
    
    # Create original model
    original_model = MNISTModel(
        input_shape=(1, 32, 32),
        num_classes=10,
        resource_manager=resource_manager
    )
    logger.debug(f"Created original model: {original_model.__class__.__name__}")
    
    # Create stolen model
    stolen_model = MNISTModel(
        input_shape=(1, 32, 32),
        num_classes=10,
        resource_manager=resource_manager
    )
    logger.debug(f"Created stolen model: {stolen_model.__class__.__name__}")
    
    return original_model, stolen_model

def create_dummy_data():
    """
    Create dummy data for testing.
    
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Create dummy training data
    train_data = torch.randn(100, 1, 32, 32)
    train_labels = torch.randint(0, 10, (100,))
    train_dataset = TensorDataset(train_data, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    # Create dummy test data
    test_data = torch.randn(50, 1, 32, 32)
    test_labels = torch.randint(0, 10, (50,))
    test_dataset = TensorDataset(test_data, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    logger.debug(f"Created dummy training data with shape: {train_data.shape}")
    logger.debug(f"Created dummy test data with shape: {test_data.shape}")
    
    # Debug test loader
    for i, (batch_data, batch_labels) in enumerate(test_loader):
        logger.debug(f"Test batch {i} shape: {batch_data.shape}, labels shape: {batch_labels.shape}")
        logger.debug(f"Test batch {i} type: {type(batch_data)}, labels type: {type(batch_labels)}")
        if i == 0:  # Just check the first batch
            break
    
    return train_loader, test_loader

def debug_model_comparison_visualizer():
    """
    Debug the ModelComparisonVisualizer.
    """
    logger.debug("Starting ModelComparisonVisualizer debugging...")
    
    # Create dummy models and data
    original_model, stolen_model = create_dummy_models()
    train_loader, test_loader = create_dummy_data()
    
    # Create output directory
    output_dir = os.path.join(os.getcwd(), 'debug_output', 'model_comparison')
    os.makedirs(output_dir, exist_ok=True)
    
    # Create visualizer
    visualizer = VisualizerFactory.create_model_comparison_visualizer(
        original_model=original_model,
        stolen_model=stolen_model,
        output_dir=output_dir
    )
    logger.debug(f"Created visualizer: {visualizer.__class__.__name__}")
    
    # Debug _extract_data_and_labels method
    logger.debug("Testing _extract_data_and_labels method...")
    try:
        data, labels = visualizer._extract_data_and_labels(test_loader)
        logger.debug(f"Extracted data shape: {data.shape}, labels shape: {labels.shape}")
        logger.debug(f"Extracted data type: {type(data)}, labels type: {type(labels)}")
    except Exception as e:
        logger.error(f"Error in _extract_data_and_labels: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Debug _normalize_input_shape method
    logger.debug("Testing _normalize_input_shape method...")
    try:
        # Test with different input shapes
        test_shapes = [
            torch.randn(10, 1024),  # Flattened
            torch.randn(10, 32, 32),  # No channel
            torch.randn(10, 1, 32, 32),  # Correct shape
            torch.randn(1, 10, 1, 32, 32),  # Extra batch dim
        ]
        
        for i, test_tensor in enumerate(test_shapes):
            logger.debug(f"Test tensor {i} original shape: {test_tensor.shape}")
            normalized = visualizer._normalize_input_shape(test_tensor)
            logger.debug(f"Test tensor {i} normalized shape: {normalized.shape}")
    except Exception as e:
        logger.error(f"Error in _normalize_input_shape: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Debug compare_predictions method
    logger.debug("Testing compare_predictions method...")
    try:
        path = visualizer.compare_predictions(
            test_data=test_loader,
            filename='debug_compare_predictions.png'
        )
        logger.debug(f"compare_predictions successful, saved to: {path}")
    except Exception as e:
        logger.error(f"Error in compare_predictions: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Debug compare_decision_boundaries method
    logger.debug("Testing compare_decision_boundaries method...")
    try:
        path = visualizer.compare_decision_boundaries(
            num_samples=100,
            feature_dim=2,
            filename='debug_compare_decision_boundaries.png'
        )
        logger.debug(f"compare_decision_boundaries successful, saved to: {path}")
    except Exception as e:
        logger.error(f"Error in compare_decision_boundaries: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Debug compare_confidence_distributions method
    logger.debug("Testing compare_confidence_distributions method...")
    try:
        path = visualizer.compare_confidence_distributions(
            test_data=test_loader,
            filename='debug_compare_confidence_distributions.png'
        )
        logger.debug(f"compare_confidence_distributions successful, saved to: {path}")
    except Exception as e:
        logger.error(f"Error in compare_confidence_distributions: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    # Debug plot_feature_importance method
    logger.debug("Testing plot_feature_importance method...")
    try:
        # Create flattened test data for feature importance
        flat_test_data = torch.randn(20, 10)  # 20 samples, 10 features
        flat_test_labels = torch.randint(0, 10, (20,))
        flat_dataset = TensorDataset(flat_test_data, flat_test_labels)
        flat_loader = DataLoader(flat_dataset, batch_size=10)
        
        path = visualizer.plot_feature_importance(
            test_data=flat_loader,
            num_features=5,
            filename='debug_plot_feature_importance.png'
        )
        logger.debug(f"plot_feature_importance successful, saved to: {path}")
    except Exception as e:
        logger.error(f"Error in plot_feature_importance: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    
    logger.debug("ModelComparisonVisualizer debugging complete.")

if __name__ == "__main__":
    import traceback
    try:
        debug_model_comparison_visualizer()
    except Exception as e:
        logger.error(f"Unhandled exception: {e}")
        logger.error(f"Error type: {type(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
