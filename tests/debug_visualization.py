"""
Debug script for visualization modules.

This script focuses on debugging the ModelComparisonVisualizer and AttackVisualizer
to ensure they handle inputs correctly.
"""

import os
import sys
import logging
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from visualization.visualizer_factory import VisualizerFactory
from models.mnist_model import MNISTModel
from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def debug_model_comparison_visualizer():
    """
    Debug the ModelComparisonVisualizer with detailed logging.
    """
    logger.info("Debugging ModelComparisonVisualizer...")
    
    try:
        # Create original model
        original_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
        logger.info(f"Created original model: {original_model.__class__.__name__}")
        logger.info(f"Original model input_shape: {original_model.input_shape}")
        
        # Create stolen model (same architecture but different weights)
        stolen_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
        logger.info(f"Created stolen model: {stolen_model.__class__.__name__}")
        logger.info(f"Stolen model input_shape: {stolen_model.input_shape}")
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'debug_output', 'model_comparison')
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")
        
        # Create visualizer
        visualizer = VisualizerFactory.create_model_comparison_visualizer(
            original_model=original_model,
            stolen_model=stolen_model,
            output_dir=output_dir
        )
        logger.info(f"Created visualizer: {visualizer.__class__.__name__}")
        
        # Create dummy test data
        test_data = torch.randn(50, 1, 32, 32)
        test_labels = torch.randint(0, 10, (50,))
        test_dataset = TensorDataset(test_data, test_labels)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
        logger.info(f"Created test data with shape: {test_data.shape}")
        
        # Test compare_predictions
        try:
            logger.info("Testing compare_predictions...")
            path = visualizer.compare_predictions(
                test_data=test_loader,
                filename='debug_compare_predictions.png'
            )
            logger.info(f"compare_predictions successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in compare_predictions: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Test compare_decision_boundaries
        try:
            logger.info("Testing compare_decision_boundaries...")
            path = visualizer.compare_decision_boundaries(
                num_samples=100,
                feature_dim=2,
                filename='debug_compare_decision_boundaries.png'
            )
            logger.info(f"compare_decision_boundaries successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in compare_decision_boundaries: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Test compare_confidence_distributions
        try:
            logger.info("Testing compare_confidence_distributions...")
            path = visualizer.compare_confidence_distributions(
                test_data=test_loader,
                filename='debug_compare_confidence_distributions.png'
            )
            logger.info(f"compare_confidence_distributions successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in compare_confidence_distributions: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Test plot_feature_importance
        try:
            logger.info("Testing plot_feature_importance...")
            path = visualizer.plot_feature_importance(
                test_data=test_loader,
                num_features=5,
                filename='debug_plot_feature_importance.png'
            )
            logger.info(f"plot_feature_importance successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in plot_feature_importance: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
    except Exception as e:
        logger.error(f"Error during ModelComparisonVisualizer debugging: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")

def create_dummy_attack(original_model, stolen_model):
    """
    Create a dummy attack for testing with detailed logging.
    
    Args:
        original_model: Original model
        stolen_model: Stolen model
        
    Returns:
        Attack instance
    """
    logger.info("Creating dummy attack...")
    
    # Create dummy data for initial seed
    dummy_data = torch.randn(10, 1, 32, 32)
    dummy_labels = torch.randint(0, 10, (10,))
    dummy_dataset = TensorDataset(dummy_data, dummy_labels)
    initial_seed_loader = DataLoader(dummy_dataset, batch_size=2)
    logger.info(f"Created initial seed data with shape: {dummy_data.shape}")
    
    # Create dummy attack
    attack = JacobianBasedAttack(
        target_model=original_model,
        substitute_model=stolen_model,
        substitute_model_class=type(stolen_model),
        substitute_model_args={'input_shape': (1, 32, 32), 'num_classes': 10},
        initial_seed_loader=initial_seed_loader,
        num_classes=10
    )
    logger.info(f"Created attack: {attack.__class__.__name__}")
    
    # Add dummy query history
    query_history = []
    for i in range(20):
        query = {
            'inputs': torch.randn(1, 1, 32, 32),
            'outputs': torch.randn(1, 10)
        }
        query_history.append(query)
    
    attack._query_history = query_history
    logger.info(f"Added query history with {len(query_history)} queries")
    
    # Set attack name for visualization
    attack.attack_name = "Jacobian-Based Attack"
    
    # Add get_query_history method to the attack instance
    def get_query_history():
        return attack._query_history
    
    # Monkey patch the method to the instance
    attack.get_query_history = get_query_history
    logger.info("Added get_query_history method")
    
    # Add get_stolen_model method
    def get_stolen_model():
        return stolen_model
    
    # Monkey patch the method to the instance
    attack.get_stolen_model = get_stolen_model
    logger.info("Added get_stolen_model method")
    
    return attack

def debug_attack_visualizer():
    """
    Debug the AttackVisualizer with detailed logging.
    """
    logger.info("Debugging AttackVisualizer...")
    
    try:
        # Create original model
        original_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
        logger.info(f"Created original model: {original_model.__class__.__name__}")
        
        # Create stolen model
        stolen_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
        logger.info(f"Created stolen model: {stolen_model.__class__.__name__}")
        
        # Create dummy attack
        attack = create_dummy_attack(original_model, stolen_model)
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'debug_output', 'attack')
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")
        
        # Create visualizer
        visualizer = VisualizerFactory.create_attack_visualizer(
            output_dir=output_dir
        )
        logger.info(f"Created visualizer: {visualizer.__class__.__name__}")
        
        # Test plot_query_distribution
        try:
            logger.info("Testing plot_query_distribution...")
            path = visualizer.plot_query_distribution(
                attack=attack,
                data_name='MNIST',
                filename='debug_plot_query_distribution.png'
            )
            logger.info(f"plot_query_distribution successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in plot_query_distribution: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Test plot_decision_boundary_with_queries
        try:
            logger.info("Testing plot_decision_boundary_with_queries...")
            
            # Create proper test loader
            test_data = torch.randn(50, 1, 32, 32)
            test_labels = torch.randint(0, 10, (50,))
            test_dataset = TensorDataset(test_data, test_labels)
            test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
            logger.info(f"Created test data with shape: {test_data.shape}")
            
            # Verify test_loader yields tuples
            for batch in test_loader:
                logger.info(f"Test loader batch type: {type(batch)}")
                logger.info(f"Test loader batch length: {len(batch)}")
                logger.info(f"Test loader batch[0] shape: {batch[0].shape}")
                logger.info(f"Test loader batch[1] shape: {batch[1].shape}")
                break
            
            path = visualizer.plot_decision_boundary_with_queries(
                model=original_model,
                attack=attack,
                test_loader=test_loader,
                data_name='MNIST',
                max_reference_samples=50,
                filename='debug_plot_decision_boundary_with_queries.png'
            )
            logger.info(f"plot_decision_boundary_with_queries successful, saved to: {path}")
        except Exception as e:
            logger.error(f"Error in plot_decision_boundary_with_queries: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
        
    except Exception as e:
        logger.error(f"Error during AttackVisualizer debugging: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")

def main():
    """
    Main function to run debugging.
    """
    logger.info("Starting visualization debugging...")
    
    # Debug ModelComparisonVisualizer
    debug_model_comparison_visualizer()
    
    # Debug AttackVisualizer
    debug_attack_visualizer()
    
    logger.info("Debugging complete.")

if __name__ == "__main__":
    main()
