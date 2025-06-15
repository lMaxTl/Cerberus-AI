"""
MNIST model implementation for the improved framework.

This module provides an implementation of the MNIST model using the improved framework's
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
from typing import Any, Dict, Optional, Tuple

from models.base_model import BaseModel
from core.registry import model_registry

logger = logging.getLogger(__name__)

class SimpleCNN(nn.Module):
    """
    A simple CNN model for MNIST classification.
    """
    
    def __init__(self):
        """
        Initialize the SimpleCNN model.
        """
        super(SimpleCNN, self).__init__()
        # Layer 1: Conv2d -> ReLU -> MaxPool2d
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(kernel_size=2)

        # Layer 2: Conv2d -> ReLU -> MaxPool2d
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(kernel_size=2)

        # Dropout Layer 1 (after pooling)
        self.dropout1 = nn.Dropout(0.25)

        # Calculate the flattened size after conv and pool layers
        # Input 32x32 -> conv1 (30x30) -> pool1 (15x15) -> conv2 (13x13) -> pool2 (6x6)
        # Flattened size = 6 * 6 * 64 = 2304
        self._fc1_input_size = 6 * 6 * 64

        # Layer 3: Fully Connected -> ReLU -> Dropout
        self.fc1 = nn.Linear(self._fc1_input_size, 200)
        self.dropout2 = nn.Dropout(0.5)

        # Layer 4: Fully Connected (Output)
        self.fc2 = nn.Linear(200, 10)  # 10 output classes for MNIST

    def forward(self, x):
        """
        Forward pass of the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        # Layer 1
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)

        # Layer 2
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)

        # Dropout 1
        x = self.dropout1(x)

        # Flatten
        x = torch.flatten(x, 1)  # Flatten all dimensions except batch

        # Layer 3
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)

        # Layer 4 (Output)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)  # Use log_softmax for NLLLoss compatibility
        return output

@model_registry.register('mnist_model')
class MNISTModel(BaseModel):
    """
    Implementation of the MNIST model using the improved framework's model interface.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, ...] = (1, 32, 32),
        num_classes: int = 10,
        device: str = None,
        model_path: str = None,
        **kwargs
    ):
        """
        Initialize the MNIST model.
        
        Args:
            input_shape: Shape of input data (excluding batch dimension)
            num_classes: Number of output classes
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            model_path: Path to pretrained model weights
            **kwargs: Additional keyword arguments
        """
        # Create CNN model
        cnn_model = SimpleCNN()
        
        # Initialize base model with the CNN
        super().__init__(model=cnn_model, device=device, **kwargs)
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        # Set loss function
        self.loss_fn = nn.NLLLoss()
        
        # Load pretrained weights if provided
        if model_path:
            self.load(model_path)
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int = 100,
        lr: float = 0.001,
        lr_scheduler_patience: int = 10,
        lr_scheduler_factor: float = 0.5,
        verbose: int = 0,
        progress_callback: Optional[callable] = None,
        **kwargs
    ) -> None:
        """
        Train the MNIST model.
        
        Args:
            train_loader: DataLoader for training data
            num_epochs: Number of training epochs
            lr: Initial learning rate
            lr_scheduler_patience: Patience for learning rate scheduler
            lr_scheduler_factor: Factor for learning rate scheduler
            verbose: Verbosity level
            progress_callback: Callback function for progress updates
            **kwargs: Additional keyword arguments
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.optimizer = optimizer
        
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=lr_scheduler_factor,
            patience=lr_scheduler_patience
        )
        
        self.model.train()  # Switch to training mode
        
        if verbose > 0:
            logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            running_loss = 0.0
            for i, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                log_probs = self.model(data)
                loss = self.loss_fn(log_probs, target)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
            
            avg_loss = running_loss / len(train_loader)
            if verbose > 0:
                current_lr = optimizer.param_groups[0]['lr']
                logger.info(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}, "
                           f"Current LR: {current_lr:.6f}")
            
            scheduler.step(avg_loss)
            
            if progress_callback:
                # Report progress after each epoch
                progress_callback((epoch + 1) / num_epochs)
        
        self.model.eval()  # Switch back to evaluation mode
        
        if verbose > 0:
            logger.info("Training finished.")
    
    def predict(
        self,
        inputs: torch.Tensor,
        is_attacker_query: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with the MNIST model.
        
        Args:
            inputs: Input data
            is_attacker_query: Whether this is a query from an attacker
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        self.model.eval()  # Switch to evaluation mode
        
        with torch.no_grad():
            # Ensure inputs are on the correct device
            inputs = inputs.to(self.device)
            
            # Add dimension if only a single image is passed
            if inputs.ndim == 3:  # (1, 32, 32)
                inputs = inputs.unsqueeze(0)  # (1, 1, 32, 32)
            elif inputs.ndim != 4 or inputs.shape[1] != 1 or inputs.shape[2] != 32 or inputs.shape[3] != 32:
                raise ValueError(f"Input tensor must have shape (N, 1, 32, 32) or (1, 32, 32), "
                               f"but got {inputs.shape}")
            
            outputs = self.model(inputs)
            probabilities = torch.softmax(outputs, dim=1)
            predicted_labels = probabilities.argmax(dim=1)
        
        return predicted_labels, probabilities
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": "MNIST_CNN",
            "dataset_type": "mnist",
            "model_type": "Classification",
            "architecture": "SimpleCNN",
            "input_shape": self.input_shape,
            "output_classes": self.num_classes,
            "loss_function": "NLLLoss",
            "data_range": (-1.0, 1.0),
            "device": str(self.device)
        }
    
    def is_classifier(self) -> bool:
        """
        Check if the model is a classifier.
        
        Returns:
            True if the model is a classifier
        """
        return True
