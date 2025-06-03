"""
Base model implementation.

This module provides a base implementation of the ModelInterface with common functionality
that can be reused by specific model implementations.
"""

import os
import logging
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.interfaces.model_interface import ModelInterface
from core.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

class BaseModel(ModelInterface):
    """
    Base class for all models with common functionality.
    
    This class implements common functionality for all models, such as
    device management, saving/loading, and basic evaluation.
    """
    
    def __init__(self, model: nn.Module, device: str = None, resource_manager: Optional[ResourceManager] = None, **kwargs):
        """
        Initialize the base model.
        
        Args:
            model: PyTorch model
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.resource_manager = resource_manager or ResourceManager(preferred_device=device)
        self.device = self.resource_manager.get_device()
        self.model = model.to(self.device)
        self.model_name = kwargs.get('model_name', self.__class__.__name__)
        
        # Default loss function and optimizer
        self.loss_fn = kwargs.get('loss_fn', nn.CrossEntropyLoss())
        self.optimizer = kwargs.get('optimizer', torch.optim.Adam(self.model.parameters()))
        
        logger.debug(f"Initialized {self.model_name} on {self.device}")
    
    def predict(self, inputs: Any, is_attacker_query: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Performs predictions with the model.
        
        Args:
            inputs: Input data for the model
            is_attacker_query: Flag indicating if the query is from an attacker
            
        Returns:
            A tuple containing predictions and optional probabilities
        """
        self.model.eval()
        inputs = self.resource_manager.to_device(inputs)
        
        with torch.no_grad():
            outputs = self.model(inputs)
            
            # Get class predictions
            if isinstance(outputs, tuple):
                outputs = outputs[0]
                
            # Handle different output formats
            if outputs.dim() > 1 and outputs.size(1) > 1:
                # Multi-class classification
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
            else:
                # Binary classification or regression
                probabilities = torch.sigmoid(outputs) if self.is_classifier() else outputs
                if self.is_classifier():
                    # Ensure the comparison result is a tensor before calling .long()
                    comparison_result = probabilities > 0.5
                    predictions = torch.as_tensor(comparison_result, device=self.device).long()
                else:
                    predictions = outputs
        
        return predictions, probabilities
    
    def train(self, train_loader: DataLoader, num_epochs: int = 10, validation_loader: Optional[DataLoader] = None, verbose: int = 1) -> Dict[str, list]:
        """
        Trains the model.
        
        Args:
            train_loader: DataLoader for the training data
            num_epochs: Number of training epochs
            validation_loader: Optional DataLoader for validation data
            verbose: Verbosity level (0: silent, 1: epoch progress, 2: batch progress)
            
        Returns:
            Dictionary with training history (loss, accuracy, etc.)
        """
        self.model.train()
        history = {'train_loss': [], 'train_acc': []}
        
        if validation_loader:
            history['val_loss'] = []
            history['val_acc'] = []
        
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            for i, (inputs, targets) in enumerate(train_loader):
                inputs = self.resource_manager.to_device(inputs)
                targets = self.resource_manager.to_device(targets)
                
                # Forward pass
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                
                # Backward pass and optimize
                loss.backward()
                self.optimizer.step()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)

                comparison_result = (predicted == targets)
                if isinstance(comparison_result, torch.Tensor):
                    correct += comparison_result.sum().item()
                else:
                    correct += int(comparison_result)
                
                if verbose >= 2 and (i+1) % 100 == 0:
                    logger.info(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
            
            epoch_loss = running_loss / len(train_loader)
            epoch_acc = 100.0 * correct / total
            history['train_loss'].append(epoch_loss)
            history['train_acc'].append(epoch_acc)
            
            # Validation phase
            if validation_loader:
                val_loss, val_acc = self._evaluate_internal(validation_loader)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(val_acc)
                
                if verbose >= 1:
                    logger.info(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%, '
                          f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            elif verbose >= 1:
                logger.info(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%')
            
            # Optimize memory after each epoch
            self.resource_manager.optimize_memory()
        
        logger.info(f"Training completed. Final train accuracy: {history['train_acc'][-1]:.2f}%")
        if validation_loader:
            logger.info(f"Final validation accuracy: {history['val_acc'][-1]:.2f}%")
        
        return history
    
    def _evaluate_internal(self, data_loader: DataLoader) -> Tuple[float, float]:
        """
        Internal evaluation method used during training.
        
        Args:
            data_loader: DataLoader for evaluation
            
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs = self.resource_manager.to_device(inputs)
                targets = self.resource_manager.to_device(targets)
                
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += targets.size(0)

                comparison_result = (predicted == targets)
                if isinstance(comparison_result, torch.Tensor):
                    correct += comparison_result.sum().item()
                else:
                    correct += int(comparison_result)
        
        return running_loss / len(data_loader), 100.0 * correct / total
    
    def evaluate(self, test_loader: DataLoader) -> float:
        """
        Evaluates the model on a test dataset.
        
        Args:
            test_loader: DataLoader for the test data
            
        Returns:
            Accuracy as a percentage
        """
        _, accuracy = self._evaluate_internal(test_loader)
        return accuracy
    
    def save(self, path: str) -> None:
        """
        Saves the model.
        
        Args:
            path: Path to save the model
        """
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save model state dict and additional info
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'model_info': self.get_model_info()
        }
        
        torch.save(save_dict, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str) -> None:
        """
        Loads the model.
        
        Args:
            path: Path to load the model
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        logger.info(f"Model loaded from {path}")
    
    def get_parameters(self):
        """
        Returns the parameters of the model.
        
        Returns:
            Model parameters
        """
        return self.model.parameters()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Returns information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': self.model_name,
            'model_type': self.__class__.__name__,
            'device': str(self.device),
            'is_classifier': self.is_classifier(),
            'num_parameters': sum(p.numel() for p in self.model.parameters()),
            'loss_function': self.loss_fn.__class__.__name__
        }
