"""
Validation script for visualization modules.

This script validates the visualization modules by generating sample outputs.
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

def create_dummy_models():
    """
    Create dummy original and stolen models for testing.
    
    Returns:
        Tuple of (original_model, stolen_model)
    """
    # Create original model
    original_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
    
    # Create stolen model (same architecture but different weights)
    stolen_model = MNISTModel(input_shape=(1, 32, 32), num_classes=10)
    
    logger.info("Created dummy original and stolen models")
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
    
    logger.info("Created dummy training and test data")
    return train_loader, test_loader

def create_dummy_attack(original_model, stolen_model):
    """
    Create a dummy attack for testing.
    
    Args:
        original_model: Original model
        stolen_model: Stolen model
        
    Returns:
        Attack instance
    """
    # Create dummy data for initial seed
    dummy_data = torch.randn(10, 1, 32, 32)
    dummy_labels = torch.randint(0, 10, (10,))
    dummy_dataset = TensorDataset(dummy_data, dummy_labels)
    initial_seed_loader = DataLoader(dummy_dataset, batch_size=2)
    
    # Create dummy attack
    attack = JacobianBasedAttack(
        target_model=original_model,
        substitute_model=stolen_model,
        substitute_model_class=type(stolen_model),
        substitute_model_args={'input_shape': (1, 32, 32), 'num_classes': 10},
        initial_seed_loader=initial_seed_loader,
        num_classes=10
    )
    
    # Add dummy query history
    query_history = []
    for i in range(20):
        # Create input tensor with correct shape (no extra batch dimension)
        query = {
            'inputs': torch.randn(1, 32, 32),
            'outputs': torch.randn(1, 10)
        }
        query_history.append(query)
    
    attack._query_history = query_history
    
    # Set attack name for visualization
    attack.attack_name = "Jacobian-Based Attack"
    
    # Add get_query_history method to the attack instance
    def get_query_history():
        return attack._query_history
    
    # Monkey patch the method to the instance
    attack.get_query_history = get_query_history
    
    # Add get_stolen_model method
    def get_stolen_model():
        return stolen_model
    
    # Monkey patch the method to the instance
    attack.get_stolen_model = get_stolen_model
    
    logger.info("Created dummy attack with query history")
    return attack

def validate_model_comparison_visualizer():
    """
    Validate the ModelComparisonVisualizer.
    
    Returns:
        Dictionary with validation results
    """
    logger.info("Validating ModelComparisonVisualizer...")
    results = {
        'compare_predictions': False,
        'compare_decision_boundaries': False,
        'compare_confidence_distributions': False,
        'plot_feature_importance': False,
        'overall': False
    }
    
    try:
        # Create dummy models and data
        original_model, stolen_model = create_dummy_models()
        train_loader, test_loader = create_dummy_data()
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'validation_output', 'model_comparison')
        os.makedirs(output_dir, exist_ok=True)
        
        # Create visualizer
        visualizer = VisualizerFactory.create_model_comparison_visualizer(
            original_model=original_model,
            stolen_model=stolen_model,
            output_dir=output_dir
        )
        
        # Test compare_predictions
        try:
            path = visualizer.compare_predictions(
                test_data=test_loader,
                filename='test_compare_predictions.png'
            )
            results['compare_predictions'] = os.path.exists(path)
            logger.info(f"compare_predictions: {'Success' if results['compare_predictions'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in compare_predictions: {e}")
        
        # Test compare_decision_boundaries
        try:
            path = visualizer.compare_decision_boundaries(
                num_samples=100,
                feature_dim=2,
                filename='test_compare_decision_boundaries.png'
            )
            results['compare_decision_boundaries'] = os.path.exists(path)
            logger.info(f"compare_decision_boundaries: {'Success' if results['compare_decision_boundaries'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in compare_decision_boundaries: {e}")
        
        # Test compare_confidence_distributions
        try:
            path = visualizer.compare_confidence_distributions(
                test_data=test_loader,
                filename='test_compare_confidence_distributions.png'
            )
            results['compare_confidence_distributions'] = os.path.exists(path)
            logger.info(f"compare_confidence_distributions: {'Success' if results['compare_confidence_distributions'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in compare_confidence_distributions: {e}")
        
        # Test plot_feature_importance
        try:
            path = visualizer.plot_feature_importance(
                test_data=test_loader,
                num_features=5,
                filename='test_plot_feature_importance.png'
            )
            results['plot_feature_importance'] = os.path.exists(path)
            logger.info(f"plot_feature_importance: {'Success' if results['plot_feature_importance'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_feature_importance: {e}")
        
        # Overall result
        results['overall'] = all([
            results['compare_predictions'],
            results['compare_decision_boundaries'],
            results['compare_confidence_distributions'],
            results['plot_feature_importance']
        ])
        
        logger.info(f"ModelComparisonVisualizer validation: {'Success' if results['overall'] else 'Failed'}")
        
    except Exception as e:
        logger.error(f"Error during ModelComparisonVisualizer validation: {e}")
    
    return results

def validate_detection_visualizer():
    """
    Validate the DetectionVisualizer.
    
    Returns:
        Dictionary with validation results
    """
    logger.info("Validating DetectionVisualizer...")
    results = {
        'plot_detection_roc': False,
        'plot_precision_recall': False,
        'plot_detection_threshold_analysis': False,
        'plot_query_patterns': False,
        'plot_l2_distance_distributions': False,
        'plot_detection_over_time': False,
        'compare_detection_methods': False,
        'overall': False
    }
    
    try:
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'validation_output', 'detection')
        os.makedirs(output_dir, exist_ok=True)
        
        # Create visualizer
        visualizer = VisualizerFactory.create_detection_visualizer(
            output_dir=output_dir
        )
        
        # Create dummy data
        y_true = np.random.randint(0, 2, 100)
        y_scores = np.random.rand(100)
        
        # Test plot_detection_roc
        try:
            path = visualizer.plot_detection_roc(
                y_true=y_true,
                y_scores=y_scores,
                detection_name='Test Detection',
                filename='test_plot_detection_roc.png'
            )
            results['plot_detection_roc'] = os.path.exists(path)
            logger.info(f"plot_detection_roc: {'Success' if results['plot_detection_roc'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_detection_roc: {e}")
        
        # Test plot_precision_recall
        try:
            path = visualizer.plot_precision_recall(
                y_true=y_true,
                y_scores=y_scores,
                detection_name='Test Detection',
                filename='test_plot_precision_recall.png'
            )
            results['plot_precision_recall'] = os.path.exists(path)
            logger.info(f"plot_precision_recall: {'Success' if results['plot_precision_recall'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_precision_recall: {e}")
        
        # Test plot_detection_threshold_analysis
        try:
            path = visualizer.plot_detection_threshold_analysis(
                y_true=y_true,
                y_scores=y_scores,
                detection_name='Test Detection',
                filename='test_plot_detection_threshold_analysis.png'
            )
            results['plot_detection_threshold_analysis'] = os.path.exists(path)
            logger.info(f"plot_detection_threshold_analysis: {'Success' if results['plot_detection_threshold_analysis'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_detection_threshold_analysis: {e}")
        
        # Test plot_query_patterns
        try:
            normal_queries = np.random.rand(50, 10)
            attack_queries = np.random.rand(30, 10)
            
            path = visualizer.plot_query_patterns(
                normal_queries=normal_queries,
                attack_queries=attack_queries,
                detection_name='Test Detection',
                filename='test_plot_query_patterns.png'
            )
            results['plot_query_patterns'] = os.path.exists(path)
            logger.info(f"plot_query_patterns: {'Success' if results['plot_query_patterns'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_query_patterns: {e}")
        
        # Test plot_l2_distance_distributions
        try:
            data_groups = [
                (np.random.rand(100), 'Group A'),
                (np.random.rand(100), 'Group B'),
                (np.random.rand(100), 'Group C'),
                (np.random.rand(100), 'Group D')
            ]
            
            path = visualizer.plot_l2_distance_distributions(
                data_groups=data_groups,
                plot_title='Test L2 Distances',
                filename='test_plot_l2_distance_distributions.png'
            )
            results['plot_l2_distance_distributions'] = os.path.exists(path)
            logger.info(f"plot_l2_distance_distributions: {'Success' if results['plot_l2_distance_distributions'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_l2_distance_distributions: {e}")
        
        # Test plot_detection_over_time
        try:
            detection_scores = np.random.rand(100)
            attack_points = [10, 30, 50, 70]
            
            path = visualizer.plot_detection_over_time(
                detection_scores=detection_scores,
                attack_points=attack_points,
                detection_name='Test Detection',
                filename='test_plot_detection_over_time.png'
            )
            results['plot_detection_over_time'] = os.path.exists(path)
            logger.info(f"plot_detection_over_time: {'Success' if results['plot_detection_over_time'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_detection_over_time: {e}")
        
        # Test compare_detection_methods
        try:
            scores_dict = {
                'Method A': np.random.rand(100),
                'Method B': np.random.rand(100),
                'Method C': np.random.rand(100)
            }
            
            path = visualizer.compare_detection_methods(
                y_true=y_true,
                scores_dict=scores_dict,
                filename='test_compare_detection_methods.png'
            )
            results['compare_detection_methods'] = os.path.exists(path)
            logger.info(f"compare_detection_methods: {'Success' if results['compare_detection_methods'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in compare_detection_methods: {e}")
        
        # Overall result
        results['overall'] = all([
            results['plot_detection_roc'],
            results['plot_precision_recall'],
            results['plot_detection_threshold_analysis'],
            results['plot_query_patterns'],
            results['plot_l2_distance_distributions'],
            results['plot_detection_over_time'],
            results['compare_detection_methods']
        ])
        
        logger.info(f"DetectionVisualizer validation: {'Success' if results['overall'] else 'Failed'}")
        
    except Exception as e:
        logger.error(f"Error during DetectionVisualizer validation: {e}")
    
    return results

def validate_attack_visualizer():
    """
    Validate the AttackVisualizer.
    
    Returns:
        Dictionary with validation results
    """
    logger.info("Validating AttackVisualizer...")
    results = {
        'plot_query_distribution': False,
        'plot_decision_boundary_with_queries': False,
        'overall': False
    }
    
    try:
        # Create dummy models, data, and attack
        original_model, stolen_model = create_dummy_models()
        train_loader, test_loader = create_dummy_data()
        attack = create_dummy_attack(original_model, stolen_model)
        
        # Create output directory
        output_dir = os.path.join(os.getcwd(), 'validation_output', 'attack')
        os.makedirs(output_dir, exist_ok=True)
        
        # Create visualizer
        visualizer = VisualizerFactory.create_attack_visualizer(
            output_dir=output_dir
        )
        
        # Test plot_query_distribution
        try:
            path = visualizer.plot_query_distribution(
                attack=attack,
                data_name='MNIST',
                filename='test_plot_query_distribution.png'
            )
            results['plot_query_distribution'] = os.path.exists(path)
            logger.info(f"plot_query_distribution: {'Success' if results['plot_query_distribution'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_query_distribution: {e}")
        
        # Test plot_decision_boundary_with_queries
        try:
            # Ensure test_loader yields tuples of (data, labels)
            test_data = torch.randn(50, 1, 32, 32)
            test_labels = torch.randint(0, 10, (50,))
            test_dataset = TensorDataset(test_data, test_labels)
            proper_test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
            
            path = visualizer.plot_decision_boundary_with_queries(
                model=original_model,
                attack=attack,
                test_loader=proper_test_loader,
                data_name='MNIST',
                max_reference_samples=50,
                filename='test_plot_decision_boundary_with_queries.png'
            )
            results['plot_decision_boundary_with_queries'] = os.path.exists(path)
            logger.info(f"plot_decision_boundary_with_queries: {'Success' if results['plot_decision_boundary_with_queries'] else 'Failed'}")
        except Exception as e:
            logger.error(f"Error in plot_decision_boundary_with_queries: {e}")
        
        # Overall result
        results['overall'] = all([
            results['plot_query_distribution'],
            results['plot_decision_boundary_with_queries']
        ])
        
        logger.info(f"AttackVisualizer validation: {'Success' if results['overall'] else 'Failed'}")
        
    except Exception as e:
        logger.error(f"Error during AttackVisualizer validation: {e}")
    
    return results

def main():
    """
    Main function to run validation tests.
    """
    logger.info("Starting visualization validation...")
    
    # Validate ModelComparisonVisualizer
    model_comparison_results = validate_model_comparison_visualizer()
    
    # Validate DetectionVisualizer
    detection_results = validate_detection_visualizer()
    
    # Validate AttackVisualizer
    attack_results = validate_attack_visualizer()
    
    # Print summary
    logger.info("Validation complete. Summary:")
    logger.info(f"  ModelComparisonVisualizer: {'Success' if model_comparison_results['overall'] else 'Failed'}")
    logger.info(f"  DetectionVisualizer: {'Success' if detection_results['overall'] else 'Failed'}")
    logger.info(f"  AttackVisualizer: {'Success' if attack_results['overall'] else 'Failed'}")
    
    overall_success = (
        model_comparison_results['overall'] and
        detection_results['overall'] and
        attack_results['overall']
    )
    
    logger.info(f"Overall validation: {'Success' if overall_success else 'Failed'}")
    
    return {
        'model_comparison': model_comparison_results,
        'detection': detection_results,
        'attack': attack_results,
        'overall': overall_success
    }

if __name__ == "__main__":
    main()
