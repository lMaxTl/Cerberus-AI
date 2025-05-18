"""
Base coordination strategy implementation.

This module provides a base implementation of the CoordinationInterface with common functionality
that can be reused by specific coordination strategy implementations.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Set

from distributed.interfaces.coordination_interface import CoordinationInterface

logger = logging.getLogger(__name__)

class BaseCoordinator(CoordinationInterface):
    """
    Base class for all coordination strategies with common functionality.
    
    This class implements common functionality for all coordination strategies,
    such as query tracking and client management.
    """
    
    def __init__(self, num_clients: int = 1):
        """
        Initialize the base coordinator.
        
        Args:
            num_clients: Number of clients to coordinate
        """
        self.num_clients = num_clients
        self.client_queries: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(num_clients)}
        self.current_client = 0
        self.strategy_name = self.__class__.__name__
        
        logger.info(f"Initialized {self.strategy_name} coordinator with {num_clients} clients")
    
    def register_query(self, client_id: int, query_info: Dict[str, Any]) -> None:
        """
        Registers a query performed by a client.
        
        Args:
            client_id: ID of the client that performed the query
            query_info: Information about the query
        """
        if client_id < 0 or client_id >= self.num_clients:
            raise ValueError(f"Invalid client ID: {client_id}. Must be between 0 and {self.num_clients - 1}")
        
        # Add timestamp if not present
        if 'timestamp' not in query_info:
            query_info['timestamp'] = time.time()
        
        self.client_queries[client_id].append(query_info)
        logger.debug(f"Client {client_id} registered query: {query_info.get('query_id', 'unknown')}")
    
    def get_client_stats(self) -> Dict[int, Dict[str, Any]]:
        """
        Returns statistics for all clients.
        
        Returns:
            Dictionary mapping client IDs to their statistics
        """
        stats = {}
        for client_id in range(self.num_clients):
            client_queries = self.client_queries[client_id]
            stats[client_id] = {
                'query_count': len(client_queries),
                'last_query_time': client_queries[-1]['timestamp'] if client_queries else None
            }
        return stats
    
    def get_total_queries(self) -> int:
        """
        Returns the total number of queries performed by all clients.
        
        Returns:
            Total number of queries
        """
        return sum(len(queries) for queries in self.client_queries.values())
    
    def reset(self) -> None:
        """
        Resets the coordination strategy.
        """
        self.client_queries = {i: [] for i in range(self.num_clients)}
        self.current_client = 0
        logger.info(f"Reset {self.strategy_name} coordinator")
    
    def get_next_client_id(self) -> int:
        """
        Returns the ID of the next client to perform a query.
        
        This method should be overridden by subclasses to implement
        specific coordination strategies.
        
        Returns:
            Client ID
        """
        raise NotImplementedError("Subclasses must implement get_next_client_id()")
    
    def get_coordinator_info(self) -> Dict[str, Any]:
        """
        Returns information about the coordination strategy.
        
        Returns:
            Dictionary with coordination strategy information
        """
        return {
            'strategy_name': self.strategy_name,
            'num_clients': self.num_clients,
            'total_queries': self.get_total_queries(),
            'client_stats': self.get_client_stats()
        }
