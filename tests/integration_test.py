"""
Integration test script for the improved framework.

This script runs a complete integration test of the improved framework,
including model creation, attack execution, and result evaluation.
"""

import logging
import sys
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.factory import ModelFactory, AttackFactory
from core.registry import model_registry, attack_registry
from tests.utils.dummy_model import DummyModel
from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack
from attacks.tramer_linesearch_attack import TramerLineSearchAttack
from attacks.papernot_attack import PapernotAttack

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def create_dummy_data(input_shape=(1, 28, 28), num_classes=10, num_samples=100):
    """
    Creates dummy data for testing.
    
    Args:
        input_shape: Shape of input data (excluding batch dimension)
        num_classes: Number of output classes
        num_samples: Number of samples to generate
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Generate random input data
    train_inputs = torch.randn(num_samples, *input_shape)
    test_inputs = torch.randn(num_samples // 2, *input_shape)
    
    # Generate random labels
    train_labels = torch.randint(0, num_classes, (num_samples,))
    test_labels = torch.randint(0, num_classes, (num_samples // 2,))
    
    # Create datasets and dataloaders
    train_dataset = TensorDataset(train_inputs, train_labels)
    test_dataset = TensorDataset(test_inputs, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    return train_loader, test_loader

def run_integration_test():
    """
    Runs a complete integration test of the improved framework.
    
    Returns:
        Dictionary with test results
    """
    logger.info("Starting integration test...")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Create dummy data
    input_shape = (1, 28, 28)
    num_classes = 10
    train_loader, test_loader = create_dummy_data(input_shape, num_classes)
    logger.info("Created dummy data")
    
    # Ensure models and attacks are registered
    if 'dummy_model' not in model_registry.list():
        logger.info("Registering DummyModel manually...")
        model_registry.register('dummy_model')(DummyModel)
    
    if 'jacobian_based_attack' not in attack_registry.list():
        logger.info("Registering JacobianBasedAttack manually...")
        attack_registry.register('jacobian_based_attack')(JacobianBasedAttack)
    
    if 'tramer_linesearch_attack' not in attack_registry.list():
        logger.info("Registering TramerLineSearchAttack manually...")
        attack_registry.register('tramer_linesearch_attack')(TramerLineSearchAttack)
    
    if 'papernot_attack' not in attack_registry.list():
        logger.info("Registering PapernotAttack manually...")
        attack_registry.register('papernot_attack')(PapernotAttack)
    
    # Create target model
    target_model_config = {
        'model_name': 'dummy_model',
        'args': {
            'input_shape': input_shape,
            'num_classes': num_classes
        }
    }
    
    target_model = ModelFactory.create_model(target_model_config, device=device)
    logger.info("Created target model")
    
    # Train target model
    logger.info("Training target model...")
    target_model.train(train_loader, num_epochs=2, lr=0.01)
    
    # Evaluate target model
    target_accuracy = target_model.evaluate(test_loader)
    logger.info(f"Target model accuracy: {target_accuracy:.2f}%")
    
    # Create and run attack
    attack_config = {
        'attack_type': 'jacobian_based_attack',
        'args': {
            'num_iterations': 2,
            'lambda_param': 0.1
        }
    }
    
    substitute_model_args = {
        'input_shape': input_shape,
        'num_classes': num_classes,
        'device': device
    }
    
    logger.info("Creating and running attack...")
    attack = AttackFactory.create_attack(
        config=attack_config,
        target_model=target_model,
        substitute_model_class=DummyModel,
        substitute_model_args=substitute_model_args,
        initial_seed_loader=train_loader,
        device=device
    )
    
    # Execute attack
    stolen_model = attack.steal_model()
    
    # Evaluate attack
    attack_results = attack.evaluate_attack(test_loader)
    logger.info(f"Attack results: {attack_results}")
    
    # Return test results
    test_results = {
        'target_accuracy': target_accuracy,
        'attack_results': attack_results,
        'success': True
    }
    
    logger.info("Integration test completed successfully")
    return test_results

if __name__ == "__main__":
    try:
        results = run_integration_test()
        print(f"Test results: {results}")
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Integration test failed: {e}")
        sys.exit(1)
