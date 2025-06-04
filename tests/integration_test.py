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
import unittest

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.factory import ModelFactory, AttackFactory
from core.registry import model_registry, attack_registry
from tests.utils.dummy_model import DummyModel, SimpleMNISTModel
from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack
from attacks.blackbox.tramer_linesearch_attack import TramerLineSearchAttack
from attacks.blackbox.papernot_attack import PapernotAttack
from defenses.prada_client_defense import PradaClientDefense
from models.defended_model import DefendedModel
from distributed.distributed_attack_manager import DistributedAttackManager, AttackConfig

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

def test_distributed_prada_client_defense_query_distribution():
    """
    Tests the query distribution and PradaClientDefense tracking in a distributed attack setup.
    """
    logger.info("Starting distributed PradaClientDefense query distribution test...")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    input_shape = (1, 28, 28)
    num_classes = 10
    num_clients = 3
    # num_queries will be defined after PradaClientDefense instantiation to ensure consistency.

    # 1. Setup
    # Simple MNIST model
    target_model = SimpleMNISTModel(num_classes=num_classes, device=device)

    # Wrap with PradaClientDefense
    # Note: The original defense_config['args'] had parameters not directly
    # used by PradaClientDefense constructor. We use direct parameters here.
    prada_defense = PradaClientDefense(
        device=device,
        detection_threshold_delta=0.05,
        min_set_size_for_d_prime=3,    # Min samples in D' for Shapiro-Wilk. Min is 3 for shapiro.
        max_samples_per_class_Gc=50,   # Keep memory low for tests
        history_D_size=50              # Keep memory low for tests
    )
    defended_model = DefendedModel(target_model, prada_defense)

    # DistributedAttackManager
    # Adjust num_queries to ensure enough samples for PRADA's D' set.
    # If min_set_size_for_d_prime is 3, we need at least 3 d_min values in D' per client.
    # Each query (if d_min > 0) adds to D.
    # Let's use num_queries = 15, so each of 3 clients gets 5 queries.
    num_queries = 15
    dummy_data = torch.randn(num_queries, *input_shape).to(device) # Create dummy_data with new num_queries

    dist_attack_config = AttackConfig(num_clients=num_clients)
    manager = DistributedAttackManager(
        attack_config=dist_attack_config,
        coordination_strategy="round_robin"
    )

    logger.info(f"Setup complete: {num_clients} clients, {num_queries} total queries planned.")

    # 2. Execution
    logger.info("Executing queries through DistributedAttackManager...")
    for i in range(num_queries):
        query_input = dummy_data[i:i+1] # Send one sample at a time
        manager.query(defended_model, query_input)

    logger.info("Query execution finished.")

    # 3. Verification
    logger.info("Verifying defense statistics...")

    # Access PradaClientDefense instance
    active_defense = defended_model.defense
    assert isinstance(active_defense, PradaClientDefense), "Active defense is not PradaClientDefense"

    defense_stats = active_defense.get_stats()
    prada_client_stats = defense_stats.get('prada_client_stats', {})

    # Check number of clients tracked
    assert len(prada_client_stats) == num_clients, \
        f"Expected {num_clients} client stats, got {len(prada_client_stats)}. Stats: {prada_client_stats}"

    # Check query distribution
    expected_queries_per_client = num_queries // num_clients
    for client_id_str, client_data in prada_client_stats.items():
        # total_queries in client_stats from PRADA refers to queries processed by PRADA for that client
        assert client_data['total_queries'] == expected_queries_per_client, \
            f"Client {client_id_str}: Expected {expected_queries_per_client} PRADA-processed queries, got {client_data['total_queries']}"

        # Check detection state. With random data and low query count, detection is unlikely
        # unless detection_threshold_delta is very low, or d_min values happen to be non-normal.
        # For this test, the primary goal is to check query distribution.
        # We log the detection state and Shapiro-W value for debugging/observation.
        logger.info(f"Client {client_id_str} detection state: {active_defense.get_client_detection_state(client_id_str)}, "
                    f"Shapiro-W: {client_data.get('last_shapiro_w', 'N/A')}, "
                    f"D size: {client_data.get('total_d_min_in_D', 'N/A')}")
        # Depending on the test's strictness, one might assert not active_defense.get_client_detection_state(client_id_str)
        # if the parameters (delta, data randomness) make detection highly improbable.

    total_queries_manager = manager.get_total_queries()
    assert total_queries_manager == num_queries, \
        f"Manager total queries: Expected {num_queries}, got {total_queries_manager}"

    logger.info("PradaClientDefense query distribution test completed successfully.")
    return {'success': True, 'num_clients': num_clients, 'queries_per_client': expected_queries_per_client}


class TestIntegration(unittest.TestCase):
    def test_main_integration(self):
        results = run_integration_test()
        self.assertTrue(results['success'])

    def test_prada_distributed_integration(self):
        # Ensure SimpleMNISTModel is registered if not already
        if 'simple_mnist_model' not in model_registry.list():
            model_registry.register('simple_mnist_model')(SimpleMNISTModel)

        results = test_distributed_prada_client_defense_query_distribution()
        self.assertTrue(results['success'])

if __name__ == "__main__":
    # This allows running tests via `python tests/integration_test.py`
    unittest.main()
