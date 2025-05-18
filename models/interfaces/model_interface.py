"""
Model interface module.

This module defines the base interface for all machine learning models in the framework.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import torch
from torch.utils.data import DataLoader

class ModelInterface(ABC):
    """Base interface for all ML models."""
    
    @abstractmethod
    def predict(self, inputs: Any, is_attacker_query: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Performs predictions with the model.
        
        Args:
            inputs: Input data for the model
            is_attacker_query: Flag indicating if the query is from an attacker. Defaults to False.
            
        Returns:
            A tuple containing predictions and optional probabilities.
        """
        pass

    @abstractmethod
    def train(self, train_loader: DataLoader, *args, **kwargs) -> None:
        """
        Trains the model.

        Args:
            train_loader: DataLoader for the training data.
            *args: Additional positional arguments for specific implementations.
            **kwargs: Additional keyword arguments for specific implementations
                      (e.g., num_epochs, lr, model-specific hyperparameters).
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """
        Returns information about the model.
        
        Returns:
            Dictionary with model information
        """
        pass
    
    @abstractmethod
    def evaluate(self, test_loader: DataLoader) -> float:
        """
        Evaluates the model on a test dataset.
        
        Args:
            test_loader: DataLoader for the test data.
            
        Returns:
            Accuracy or other evaluation metric.
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        Saves the model.
        
        Args:
            path: Path to save the model
        """
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """
        Loads the model.
        
        Args:
            path: Path to load the model
        """
        pass
    
    @abstractmethod
    def get_parameters(self):
        """
        Returns the parameters of the model.
        
        Returns:
            Model parameters
        """
        pass
    
    def is_classifier(self) -> bool:
        """
        Returns whether the model is a classifier.
        
        Returns:
            True, if the model is a classifier, otherwise False
        """
        return True
