"""
Coordination interface module.

This module defines the base interface for all coordination strategies in distributed attacks.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

class CoordinationInterface(ABC):
    """
    Base interface for all coordination strategies in distributed attacks.
    
    Coordination strategies determine how multiple clients collaborate
    in distributed model stealing attacks.
    """
    
    @abstractmethod
    def get_next_client_id(self) -> int:
        """
        Returns the ID of the next client to perform a query.
        
        Returns:
            Client ID
        """
        pass
    
    @abstractmethod
    def register_query(self, client_id: int, query_info: Dict[str, Any]) -> None:
        """
        Registers a query performed by a client.
        
        Args:
            client_id: ID of the client that performed the query
            query_info: Information about the query
        """
        pass
    
    @abstractmethod
    def get_client_stats(self) -> Dict[int, Dict[str, Any]]:
        """
        Returns statistics for all clients.
        
        Returns:
            Dictionary mapping client IDs to their statistics
        """
        pass
    
    @abstractmethod
    def get_total_queries(self) -> int:
        """
        Returns the total number of queries performed by all clients.
        
        Returns:
            Total number of queries
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """
        Resets the coordination strategy.
        """
        pass
