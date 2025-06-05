"""
Distributed attack manager implementation.

This module provides an implementation of the distributed attack manager
for coordinating multiple clients in model stealing attacks.
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Type
import torch

from distributed.interfaces.coordination_interface import CoordinationInterface
from distributed.round_robin import RoundRobinCoordinator
from models.base_model import BaseModel
from core.factory import BaseFactory
from core.registry import coordination_registry

logger = logging.getLogger(__name__)

class AttackConfig:
    """
    Configuration for distributed attacks.
    """
    
    def __init__(self, num_clients: int = 1):
        """
        Initialize the attack configuration.
        
        Args:
            num_clients: Number of clients participating in the attack
        """
        self.num_clients = num_clients

class DistributedAttackManager:
    """
    Manager for distributed model stealing attacks.
    
    This class coordinates multiple clients in distributed model stealing attacks,
    using a specified coordination strategy.
    """
    
    def __init__(
        self, 
        attack_config: AttackConfig,
        coordination_strategy: str = "round_robin",
        log_dir: Optional[str] = None
    ):
        """
        Initialize the distributed attack manager.
        
        Args:
            attack_config: Configuration for the attack
            coordination_strategy: Name of the coordination strategy to use
            log_dir: Directory for logging
        """
        self.attack_config = attack_config
        self.log_dir = log_dir
        
        # Set up logging
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            file_handler = logging.FileHandler(os.path.join(log_dir, 'distributed_attack.log'))
            file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            logger.addHandler(file_handler)
        
        # Initialize coordination strategy
        self.coordinator = self._create_coordinator(coordination_strategy, attack_config.num_clients)
        
        logger.info(f"Initialized DistributedAttackManager with {attack_config.num_clients} clients "
                   f"and {coordination_strategy} coordination strategy")
    
    def _create_coordinator(self, strategy_name: str, num_clients: int) -> CoordinationInterface:
        """
        Creates a coordination strategy instance.
        
        Args:
            strategy_name: Name of the coordination strategy
            num_clients: Number of clients to coordinate
            
        Returns:
            Coordination strategy instance
        """
        # Try to get the strategy from the registry
        coordinator_class = coordination_registry.get(strategy_name)
        
        if coordinator_class is None:
            logger.warning(f"Coordination strategy '{strategy_name}' not found in registry. Using RoundRobinCoordinator.")
            coordinator_class = RoundRobinCoordinator
        
        return coordinator_class(num_clients=num_clients)
    def query(self, target_model: BaseModel, inputs: Any) -> Any:
        """
        Performs queries to the target model, using a different client for each input.
        
        Args:
            target_model: Target model to query
            inputs: Input data for the query (can be batch or single input)
            
        Returns:
            Model predictions (aggregated if batch input)
        """
        # Handle single input case
        if not hasattr(inputs, '__len__') or (hasattr(inputs, 'dim') and inputs.dim() == 0):
            return self._query_single(target_model, inputs)
        
        # Handle batch inputs - iterate over each input and use different client
        batch_predictions = []
        batch_probabilities = []
        
        # Convert inputs to individual samples
        if hasattr(inputs, 'shape') and len(inputs.shape) > 1:
            # Tensor with batch dimension
            for i in range(inputs.shape[0]):
                single_input = inputs[i:i+1]  # Keep batch dimension with size 1
                prediction = self._query_single(target_model, single_input)
                
                if isinstance(prediction, tuple):
                    batch_predictions.append(prediction[0])
                    if prediction[1] is not None:
                        batch_probabilities.append(prediction[1])
                else:
                    batch_predictions.append(prediction)
        else:
            # List or other iterable
            for single_input in inputs:
                prediction = self._query_single(target_model, single_input)
                
                if isinstance(prediction, tuple):
                    batch_predictions.append(prediction[0])
                    if prediction[1] is not None:
                        batch_probabilities.append(prediction[1])
                else:
                    batch_predictions.append(prediction)
        
        # Concatenate all predictions
        if batch_predictions:
            if isinstance(batch_predictions[0], torch.Tensor):
                combined_predictions = torch.cat(batch_predictions, dim=0)
                combined_probabilities = torch.cat(batch_probabilities, dim=0) if batch_probabilities else None
                return (combined_predictions, combined_probabilities) if combined_probabilities is not None else combined_predictions
            else:
                return batch_predictions
        
        return None
    
    def _query_single(self, target_model: BaseModel, single_input: Any) -> Any:
        """
        Performs a single query to the target model using the next client.
        
        Args:
            target_model: Target model to query
            single_input: Single input data for the query
            
        Returns:
            Model predictions for the single input
        """
        # Get the next client ID for this specific input
        client_id = self.coordinator.get_next_client_id()

        # Set client context if the target model requires it
        if hasattr(target_model, 'set_current_client'):
            target_model.set_current_client(str(client_id))
        
        # Set client context if the target model requires it
        if hasattr(target_model, 'set_current_client'):
            target_model.set_current_client(str(client_id))

        # Perform the query
        start_time = time.time()
        predictions = target_model.predict(single_input, is_attacker_query=True)
        end_time = time.time()
        
        # Register the query
        query_info = {
            'timestamp': time.time(),
            'duration': end_time - start_time,
            'input_shape': self._get_shape(single_input),
            'output_shape': self._get_shape(predictions[0]) if isinstance(predictions, tuple) else self._get_shape(predictions)
        }
        
        self.coordinator.register_query(client_id, query_info)
        
        logger.debug(f"Client {client_id} performed query: {query_info}")
        
        return predictions
    
    def _get_shape(self, data: Any) -> Optional[List[int]]:
        """
        Gets the shape of the data if available.
        
        Args:
            data: Data to get shape from
            
        Returns:
            Shape as a list of integers, or None if not available
        """
        if hasattr(data, 'shape'):
            return list(data.shape)
        return None
    
    def get_total_queries(self) -> int:
        """
        Returns the total number of queries performed by all clients.
        
        Returns:
            Total number of queries
        """
        return self.coordinator.get_total_queries()
    
    def get_client_stats(self) -> Dict[int, Dict[str, Any]]:
        """
        Returns statistics for all clients.
        
        Returns:
            Dictionary mapping client IDs to their statistics
        """
        return self.coordinator.get_client_stats()
    
    def reset(self) -> None:
        """
        Resets the distributed attack manager.
        """
        self.coordinator.reset()
        logger.info("Reset DistributedAttackManager")
    
    def get_manager_info(self) -> Dict[str, Any]:
        """
        Returns information about the distributed attack manager.
        
        Returns:
            Dictionary with manager information
        """
        return {
            'num_clients': self.attack_config.num_clients,
            'coordination_strategy': self.coordinator.strategy_name,
            'total_queries': self.get_total_queries(),
            'client_stats': self.get_client_stats()
        }
