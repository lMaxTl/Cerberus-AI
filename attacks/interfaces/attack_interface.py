"""
Attack interface module.

This module defines the base interface for all model stealing attacks in the framework.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from torch.utils.data import DataLoader

from models.interfaces.model_interface import ModelInterface

class AttackInterface(ABC):
    """
    Base interface for all model stealing attacks.
    
    This interface defines the methods that all attack implementations must provide.
    """
    
    @abstractmethod
    def steal_model(self) -> ModelInterface:
        """
        Executes the model stealing attack.
        
        Returns:
            The stolen model
        """
        pass

    @abstractmethod
    def get_adversarial_examples(self) -> List[Dict[str, Any]]:
        """
        Returns the list of generated adversarial examples.
        
        Returns:
            List of dictionaries with adversarial example information
        """
        pass
    
    @abstractmethod
    def evaluate_attack(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluates the attack by comparing the stolen model to the target model.
        
        Args:
            test_loader: DataLoader with test data
            
        Returns:
            Dictionary with evaluation metrics
        """
        pass
    
    @abstractmethod
    def get_query_count(self) -> int:
        """
        Returns the number of queries made to the target model.
        
        Returns:
            Number of queries
        """
        pass
    
    @abstractmethod
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Returns information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        pass
    
    @abstractmethod
    def get_query_history(self) -> List[Dict[str, Any]]:
        """
        Returns the history of queries made to the target model.
        
        Returns:
            List of dictionaries with query history
        """
        pass

    @abstractmethod
    def get_stolen_model(self) -> ModelInterface:
        """
        Returns the stolen model.
        
        Returns:
            The stolen model
        """
        pass