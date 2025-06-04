"""
Dummy model for testing attack implementations.

This module provides a simple model implementation for testing attacks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple, Optional

from models.interfaces.model_interface import ModelInterface
from core.registry import model_registry

@model_registry.register('dummy_model')
class DummyModel(ModelInterface):
    """
    A simple model for testing attack implementations.
    """
    
    def __init__(
        self,
        input_shape: Tuple[int, ...] = (1, 28, 28),
        num_classes: int = 10,
        device: str = None,
        **kwargs
    ):
        """
        Initialize the dummy model.
        
        Args:
            input_shape: Shape of input data (excluding batch dimension)
            num_classes: Number of output classes
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            **kwargs: Additional keyword arguments
        """
        super().__init__()
        
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        
        # Calculate input size
        input_size = 1
        for dim in input_shape:
            input_size *= dim
        
        # Create a simple model
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        ).to(self.device)
        
        # Set loss function
        self.loss_fn = nn.CrossEntropyLoss()
    
    def train(self, train_loader, num_epochs=10, lr=0.01, verbose=1):
        """
        Train the model.
        
        Args:
            train_loader: DataLoader with training data
            num_epochs: Number of training epochs
            lr: Learning rate
            verbose: Verbosity level
        """
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        for epoch in range(num_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
            
            if verbose > 0 and (epoch + 1) % verbose == 0:
                accuracy = 100.0 * correct / total
                print(f'Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}, '
                      f'Accuracy: {accuracy:.2f}%')
    
    def predict(self, inputs, is_attacker_query=False):
        """
        Make predictions with the model.
        
        Args:
            inputs: Input data
            is_attacker_query: Whether this is a query from an attacker
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        self.model.eval()
        inputs = inputs.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(inputs)
            probabilities = F.softmax(outputs, dim=1)
            predicted = outputs.argmax(dim=1)
        
        return predicted, probabilities
    
    def evaluate(self, test_loader):
        """
        Evaluate the model.
        
        Args:
            test_loader: DataLoader with test data
            
        Returns:
            Accuracy percentage
        """
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        
        accuracy = 100.0 * correct / total
        return accuracy
    
    def get_model_info(self):
        """
        Get information about the model.
        
        Returns:
            Dictionary with model information
        """
        return {
            'model_name': 'DummyModel',
            'model_type': 'Classification',
            'input_shape': self.input_shape,
            'output_classes': self.num_classes,
            'loss_function': 'CrossEntropyLoss',
            'device': str(self.device)
        }
    
    def is_classifier(self):
        """
        Check if the model is a classifier.
        
        Returns:
            True if the model is a classifier, False otherwise
        """
        return True

    def save(self, path: str) -> None:
        """Saves the model state_dict."""
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        """Loads the model state_dict."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device) # Ensure model is on the correct device

    def get_parameters(self):
        """Returns the model parameters."""
        return self.model.parameters()

@model_registry.register('simple_mnist_model')
class SimpleMNISTModel(ModelInterface):
    """
    A simple CNN model for MNIST-like data.
    """
    def __init__(self, num_classes=10, device: str = None, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        ).to(self.device)
        self.loss_fn = nn.CrossEntropyLoss()

    def train(self, train_loader, num_epochs=5, lr=0.001, verbose=1):
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        for epoch in range(num_epochs):
            running_loss = 0.0
            correct = 0
            total = 0
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.loss_fn(outputs, targets)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

            if verbose > 0 and (epoch + 1) % verbose == 0:
                accuracy = 100.0 * correct / total
                print(f'Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}, Accuracy: {accuracy:.2f}%')

    def predict(self, inputs, is_attacker_query=False):
        self.model.eval()
        inputs = inputs.to(self.device)
        with torch.no_grad():
            outputs = self.model(inputs)
            probabilities = F.softmax(outputs, dim=1)
            predicted_labels = outputs.argmax(dim=1)
        return predicted_labels, probabilities

    def evaluate(self, test_loader):
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
        return 100.0 * correct / total

    def get_model_info(self):
        return {
            'model_name': 'SimpleMNISTModel',
            'input_shape': (1, 28, 28),
            'output_classes': self.num_classes,
            'device': str(self.device)
        }

    def is_classifier(self):
        return True

    @property
    def input_shape(self):
        return (1,28,28)

    def save(self, path: str) -> None:
        """Saves the model state_dict."""
        torch.save(self.model.state_dict(), path)

    def load(self, path: str) -> None:
        """Loads the model state_dict."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.to(self.device) # Ensure model is on the correct device

    def get_parameters(self):
        """Returns the model parameters."""
        return self.model.parameters()
