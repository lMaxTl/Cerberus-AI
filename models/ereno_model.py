"""
ERENO model implementation for the improved framework.

This module provides an implementation of the ERENO model using the improved framework's
model interface.
"""

import os
import logging
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from typing import Any, Dict, List, Optional, Tuple

from models.base_model import BaseModel
from core.registry import model_registry

logger = logging.getLogger(__name__)

class SimpleMLP(nn.Module):
    """
    A simple Multi-Layer Perceptron for tabular data.
    """
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: List[int] = [128, 64],
        dropout_rate: float = 0.3
    ):
        """
        Initialize the SimpleMLP model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            hidden_dims: List of integers specifying the size of each hidden layer
            dropout_rate: Dropout probability
        """
        super(SimpleMLP, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        layers = []
        last_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(last_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h_dim))  # BatchNorm often helps in MLPs
            layers.append(nn.Dropout(self.dropout_rate))
            last_dim = h_dim
        
        # Output layer
        layers.append(nn.Linear(last_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        # Ensure input is flattened correctly if necessary
        x = x.view(x.size(0), -1)
        logits = self.network(x)
        # Use log_softmax for NLLLoss compatibility
        output = F.log_softmax(logits, dim=1)
        return output

@model_registry.register('ereno_model')
class ERENOModel(BaseModel):
    """
    Implementation of the ERENO model using the improved framework's model interface.
    """
    
    def __init__(
        self,
        input_dim: int = 41,
        num_classes: int = 2,
        hidden_dims: List[int] = [128, 64],
        dropout_rate: float = 0.3,
        device: str = None,
        model_path: str = None,
        **kwargs
    ):
        """
        Initialize the ERENO model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout rate
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            model_path: Path to pretrained model weights
            **kwargs: Additional keyword arguments
        """
        # Create MLP model
        mlp_model = SimpleMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            dropout_rate=dropout_rate
        )
        
        # Initialize base model with the MLP
        super().__init__(model=mlp_model, device=device, **kwargs)
        
        self.input_dim = input_dim
        self.input_shape = (input_dim,) 
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # Set loss function
        self.loss_fn = nn.NLLLoss()
        
        # Load pretrained weights if provided
        if model_path:
            self.load(model_path)
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int = 50,
        lr: float = 0.001,
        lr_scheduler_patience: int = 5,
        lr_scheduler_factor: float = 0.1,
        weight_decay: float = 1e-5,
        verbose: int = 1,
        progress_callback: Optional[callable] = None,
        validation_loader: Optional[DataLoader] = None,
        early_stopping: Optional[Any] = None,
        **kwargs
    ) -> None:
        """
        Train the ERENO model.
        
        Args:
            train_loader: DataLoader for training data
            num_epochs: Number of training epochs
            lr: Initial learning rate
            lr_scheduler_patience: Patience for learning rate scheduler
            lr_scheduler_factor: Factor for learning rate scheduler
            weight_decay: L2 regularization factor
            verbose: Verbosity level
            progress_callback: Callback function for progress updates
            validation_loader: Optional DataLoader for validation
            early_stopping: Optional early stopping callback
            **kwargs: Additional keyword arguments
        """
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )
        self.optimizer = optimizer
        
        # Scheduler monitors validation loss if available, otherwise training loss
        monitor_metric = 'val_loss' if validation_loader else 'loss'
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience
        )
        
        if verbose > 0:
            logger.info(f"Starting training for {num_epochs} epochs... Monitoring: {monitor_metric}")
        
        for epoch in range(num_epochs):
            self.model.train()  # Switch to training mode for this epoch
            running_loss = 0.0
            
            for i, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                log_probs = self.model(data)
                loss = self.loss_fn(log_probs, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
            
            avg_train_loss = running_loss / len(train_loader)
            
            # Validation phase (optional)
            avg_val_loss = None
            if validation_loader:
                self.model.eval()  # Switch to eval mode for validation
                val_loss = 0.0
                with torch.no_grad():
                    for data, target in validation_loader:
                        data, target = data.to(self.device), target.to(self.device)
                        log_probs = self.model(data)
                        val_loss += self.loss_fn(log_probs, target).item()
                avg_val_loss = val_loss / len(validation_loader)
                metric_to_monitor = avg_val_loss
                if verbose > 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, "
                               f"Val Loss: {avg_val_loss:.4f}, LR: {current_lr:.6f}")
            else:
                metric_to_monitor = avg_train_loss
                if verbose > 0:
                    current_lr = optimizer.param_groups[0]['lr']
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {avg_train_loss:.4f}, "
                               f"LR: {current_lr:.6f}")
            
            # Step the scheduler based on the monitored metric
            scheduler.step(metric_to_monitor)
            
            # Early stopping check (optional)
            if early_stopping:
                # Pass the monitored metric and the model state
                early_stopping(metric_to_monitor, self.model)
                if early_stopping.early_stop:
                    logger.info(f"Early stopping triggered after epoch {epoch+1}.")
                    break  # Exit the training loop
            
            if progress_callback:
                progress_callback((epoch + 1) / num_epochs)
        
        # After training loop
        # Load best model weights if early stopping was used and found a best state
        if early_stopping and early_stopping.best_model_state is not None:
            logger.info("Loading best model weights found by early stopping.")
            self.model.load_state_dict(early_stopping.best_model_state)
        
        self.model.eval()  # Switch back to evaluation mode
        
        if verbose > 0:
            logger.info("Training finished.")
    
    def predict(
        self,
        inputs: torch.Tensor,
        is_attacker_query: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with the ERENO model.
        
        Args:
            inputs: Input data
            is_attacker_query: Whether this is a query from an attacker
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        self.model.eval()  # Switch to evaluation mode
        
        with torch.no_grad():
            inputs = inputs.to(self.device)
            
            # Handle single sample input
            if inputs.ndim == 1:
                inputs = inputs.unsqueeze(0)  # Shape (1, input_dim)
            
            if inputs.shape[1] != self.input_dim:
                raise ValueError(f"Input tensor features dimension ({inputs.shape[1]}) does not match "
                               f"model input dimension ({self.input_dim})")
            
            log_probs = self.model(inputs)
            probabilities = torch.exp(log_probs)  # Convert log-probabilities to probabilities
            predicted_labels = probabilities.argmax(dim=1)
        
        return predicted_labels, probabilities
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": "ERENO_MLP",
            "dataset_type": "ereno",
            "model_type": "Classification",
            "architecture": "SimpleMLP",
            "input_shape": self.input_shape,  
            "hidden_dims": self.hidden_dims,
            "dropout_rate": self.dropout_rate,
            "output_classes": self.num_classes,
            "loss_function": "NLLLoss",
            "device": str(self.device),
            "data_range": (-10.0, 10.0) 
        }
    
    def is_classifier(self) -> bool:
        """
        Check if the model is a classifier.
        
        Returns:
            True if the model is a classifier
        """
        return True
