"""
Round Robin coordination strategy implementation.

This module provides an implementation of the Round Robin coordination strategy
for distributed model stealing attacks.
"""

import logging
from typing import Any, Dict

from distributed.base_coordinator import BaseCoordinator
from core.registry import coordination_registry

logger = logging.getLogger(__name__)

@coordination_registry.register("round_robin")
class RoundRobinCoordinator(BaseCoordinator):
    """
    Round Robin coordination strategy.
    
    This strategy assigns queries to clients in a round-robin fashion,
    ensuring that each client gets an equal number of queries.
    """
    
    def __init__(self, num_clients: int = 1):
        """
        Initialize the Round Robin coordinator.
        
        Args:
            num_clients: Number of clients to coordinate
        """
        super().__init__(num_clients)
        logger.info(f"Initialized Round Robin coordinator with {num_clients} clients")
    
    def get_next_client_id(self) -> int:
        """
        Returns the ID of the next client to perform a query.
        
        Returns:
            Client ID
        """
        next_client = self.current_client
        self.current_client = (self.current_client + 1) % self.num_clients
        return next_client
