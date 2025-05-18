"""
MNIST dataset implementation for the improved framework.

This module provides an implementation of the MNIST dataset using the improved framework's
dataset interface.
"""

import os
import logging
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, random_split, TensorDataset
from typing import Tuple, Any, Optional, List

from data.base_dataset import BaseDataset
from core.registry import dataset_registry

logger = logging.getLogger(__name__)

@dataset_registry.register('mnist_dataset')
class MNISTDataset(BaseDataset):
    """
    Implementation of the MNIST dataset using the improved framework's dataset interface.
    """
    
    def __init__(
        self,
        data_path: str = './data',
        validation_split: float = 0.1,
        download: bool = True,
        normalize: bool = True,
        resize: bool = True,
        target_size: Tuple[int, int] = (32, 32),
        device: str = None,
        **kwargs
    ):
        """
        Initialize the MNIST dataset.
        
        Args:
            data_path: Path to the directory containing the MNIST dataset
            validation_split: Fraction of training data to use for validation
            download: Whether to download the dataset if not found
            normalize: Whether to normalize the data
            resize: Whether to resize the images
            target_size: Target size for resizing
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            **kwargs: Additional keyword arguments
        """
        self.download = download
        self.normalize = normalize
        self.resize = resize
        self.target_size = target_size
        
        # Create transforms
        self.transforms = self._create_transforms()
        
        # Initialize base class
        super().__init__(data_path=data_path, validation_split=validation_split, device=device, **kwargs)
    
    def _create_transforms(self) -> transforms.Compose:
        """
        Create transforms for the MNIST dataset.
        
        Returns:
            Composed transforms
        """
        transform_list = []
        
        # Add resize transform if needed
        if self.resize:
            transform_list.append(transforms.Resize(self.target_size))
        
        # Convert to tensor
        transform_list.append(transforms.ToTensor())
        
        # Add normalization if needed
        if self.normalize:
            transform_list.append(transforms.Normalize((0.1307,), (0.3081,)))
        
        return transforms.Compose(transform_list)
    
    def _prepare_datasets(self) -> None:
        """
        Prepare the train, validation, and test datasets.
        """
        # Create data directory if it doesn't exist
        os.makedirs(self.data_path, exist_ok=True)
        
        try:
            # Load training data
            full_train_dataset = torchvision.datasets.MNIST(
                root=self.data_path,
                train=True,
                download=self.download,
                transform=self.transforms
            )
            
            # Load test data
            self._test_dataset = torchvision.datasets.MNIST(
                root=self.data_path,
                train=False,
                download=self.download,
                transform=self.transforms
            )
            
            # Split training data into train and validation
            self._train_dataset, self._validation_dataset = self._split_train_validation(full_train_dataset)
            
            logger.info(f"MNIST dataset loaded: {len(self._train_dataset)} train, "
                      f"{len(self._validation_dataset)} validation, {len(self._test_dataset)} test")
            
        except Exception as e:
            logger.error(f"Error loading MNIST dataset: {e}")
            # Create empty datasets to avoid errors
            self._train_dataset = TensorDataset(torch.empty(0, 1, *self.target_size), torch.empty(0, dtype=torch.long))
            self._validation_dataset = TensorDataset(torch.empty(0, 1, *self.target_size), torch.empty(0, dtype=torch.long))
            self._test_dataset = TensorDataset(torch.empty(0, 1, *self.target_size), torch.empty(0, dtype=torch.long))
            logger.warning("Created empty datasets due to loading error.")
    
    def get_sample(self, index: int, train: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Args:
            index: Index of the sample
            train: Whether to get from train or test dataset
            
        Returns:
            Tuple of (image, label)
        """
        dataset = self._train_dataset if train else self._test_dataset
        
        if index < 0 or index >= len(dataset):
            raise IndexError(f"Index {index} out of range for {'train' if train else 'test'} dataset with length {len(dataset)}")
        
        image, label = dataset[index]
        
        return image, label
    
    def get_seed_loader(self, seed_size: int, batch_size: int = 64) -> DataLoader:
        """
        Create a DataLoader with a balanced subset of the test dataset.
        
        Args:
            seed_size: Number of samples to include
            batch_size: Batch size for the DataLoader
            
        Returns:
            DataLoader with seed data
        """
        if seed_size > len(self._test_dataset):
            logger.warning(f"Requested seed size {seed_size} is larger than test dataset size {len(self._test_dataset)}. Using full test dataset.")
            seed_size = len(self._test_dataset)
        
        # Get class distribution
        all_labels = torch.tensor([label for _, label in self._test_dataset])
        unique_labels = torch.unique(all_labels)
        num_classes = len(unique_labels)
        
        # Calculate samples per class
        samples_per_class = seed_size // num_classes
        remainder = seed_size % num_classes
        
        # Select balanced samples
        selected_indices = []
        for class_idx in range(num_classes):
            # Find indices for this class
            class_indices = torch.where(all_labels == class_idx)[0]
            
            # Determine how many samples to take from this class
            class_samples = samples_per_class + (1 if class_idx < remainder else 0)
            
            # Randomly select indices
            if len(class_indices) > class_samples:
                selected_class_indices = class_indices[torch.randperm(len(class_indices))[:class_samples]]
            else:
                selected_class_indices = class_indices
            
            selected_indices.extend(selected_class_indices.tolist())
        
        # Create subset dataset
        from torch.utils.data import Subset
        seed_dataset = Subset(self._test_dataset, selected_indices)
        
        # Create DataLoader
        seed_loader = DataLoader(
            seed_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        logger.info(f"Created balanced seed loader with {len(seed_dataset)} samples")
        return seed_loader
    
    def get_dataset_info(self) -> dict:
        """
        Get information about the dataset.
        
        Returns:
            Dictionary with dataset information
        """
        return {
            'name': 'MNIST',
            'type': 'image',
            'classes': 10,
            'image_size': self.target_size,
            'channels': 1,
            'train_samples': len(self._train_dataset),
            'validation_samples': len(self._validation_dataset),
            'test_samples': len(self._test_dataset),
            'normalized': self.normalize
        }
