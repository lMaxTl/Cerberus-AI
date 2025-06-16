"""
Base dataset implementation.

This module provides a base implementation of the DatasetInterface with common functionality
that can be reused by specific dataset implementations.
"""

import logging
import os
import random
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from data.interfaces.data_interface import DatasetInterface
from core.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

class BaseDataset(DatasetInterface):
    """
    Base class for all datasets with common functionality.
    
    This class implements common functionality for all datasets, such as
    data loading, splitting, and preprocessing.
    """
    
    def __init__(self, data_path: str, validation_split: float = 0.1, device: Optional[str] = None, **kwargs):
        """
        Initialize the base dataset.
        
        Args:
            data_path: Path to the dataset
            validation_split: Fraction of training data to use for validation
            device: Device to use ('cpu', 'cuda', or specific GPU index). This can be passed directly or via kwargs.
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.data_path = data_path
        self.validation_split = validation_split
        
        # Prioritize device passed directly, then from kwargs, then default to None (ResourceManager handles default)
        effective_device = device if device is not None else kwargs.get('device')
        self.resource_manager = ResourceManager(preferred_device=effective_device)
        self.device = self.resource_manager.get_device()
        
        self.dataset_name = kwargs.get('dataset_name', self.__class__.__name__)
        self.random_seed = kwargs.get('random_seed', 42)
        
        # Set random seed for reproducibility
        torch.manual_seed(self.random_seed)
        random.seed(self.random_seed)
        
        # Initialize datasets
        self._train_dataset = None
        self._validation_dataset = None
        self._test_dataset = None
        
        # Load and prepare datasets
        self._prepare_datasets()
        
        logger.info(f"Initialized {self.dataset_name} dataset from {self.data_path}")
        logger.info(f"Train: {len(self._train_dataset)}, Validation: {len(self._validation_dataset)}, Test: {len(self._test_dataset)}")
    
    def _prepare_datasets(self) -> None:
        """
        Prepares the train, validation, and test datasets.
        
        This method should be overridden by subclasses to load and prepare the datasets.
        """
        raise NotImplementedError("Subclasses must implement _prepare_datasets()")
    
    def _split_train_validation(self, full_train_dataset: Dataset) -> Tuple[Dataset, Dataset]:
        """
        Splits the training dataset into train and validation sets.
        
        Args:
            full_train_dataset: The full training dataset
            
        Returns:
            Tuple of (train_dataset, validation_dataset)
        """
        # Calculate sizes
        val_size = int(len(full_train_dataset) * self.validation_split)
        train_size = len(full_train_dataset) - val_size
        
        # Split the dataset
        train_dataset, val_dataset = random_split(
            full_train_dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.random_seed)
        )
        
        return train_dataset, val_dataset
    
    def load_data(self, batch_size: int = 64) -> Tuple[DataLoader, DataLoader]:
        """
        Loads the dataset and returns train and test DataLoader.
        
        Args:
            batch_size: The batch size for the DataLoader
            
        Returns:
            Tuple of (train_loader, test_loader)
        """
        train_loader = DataLoader(
            self._train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        test_loader = DataLoader(
            self._test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        return train_loader, test_loader
    
    def get_sample(self, index: int, train: bool = True) -> Tuple[Any, Any]:
        """
        Returns a single sample from the train or test dataset.
        
        Args:
            index: The index of the sample
            train: Whether the sample should be from the train dataset (True) or the test dataset (False)
            
        Returns:
            Tuple of (sample, label)
        """
        dataset = self._train_dataset if train else self._test_dataset
        
        if index < 0 or index >= len(dataset):
            raise IndexError(f"Index {index} out of range for {'train' if train else 'test'} dataset with length {len(dataset)}")
        
        sample = dataset[index]
        
        # Handle different return types
        if isinstance(sample, tuple) and len(sample) == 2:
            return sample
        else:
            raise ValueError(f"Expected sample to be a tuple of (data, label), got {type(sample)}")
    
    @property
    def train_dataset(self) -> Dataset:
        """
        Returns the train dataset.
        
        Returns:
            The train dataset
        """
        return self._train_dataset
    
    @property
    def validation_dataset(self) -> Dataset:
        """
        Returns the validation dataset.
        
        Returns:
            The validation dataset
        """
        return self._validation_dataset
    
    @property
    def test_dataset(self) -> Dataset:
        """
        Returns the test dataset.
        
        Returns:
            The test dataset
        """
        return self._test_dataset
    
    def get_validation_loader(self, batch_size: int = 64) -> DataLoader:
        """
        Creates and returns a DataLoader for the validation dataset.
        
        Args:
            batch_size: The batch size for the DataLoader
            
        Returns:
            A DataLoader for the validation set
        """
        return DataLoader(
            self._validation_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
    
    def get_seed_loader(self, seed_size: int, batch_size: int = 64) -> DataLoader:
        """
        Creates and returns a DataLoader for initial seed data.
        
        Args:
            seed_size: Number of samples to include in the seed dataset
            batch_size: The batch size for the DataLoader
            
        Returns:
            A DataLoader for the seed data
        """
        # Create a subset of the test dataset for seed data
        if seed_size > len(self._test_dataset):
            logger.warning(f"Requested seed size {seed_size} is larger than test dataset size {len(self._test_dataset)}. Using full test dataset.")
            seed_size = len(self._test_dataset)
        
        # Sample random indices without replacement
        indices = torch.randperm(len(self._test_dataset))[:seed_size]
        seed_dataset = Subset(self._test_dataset, indices)
        
        return DataLoader(
            seed_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True if self.device.type == 'cuda' else False
        )
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """
        Returns information about the dataset.
        
        Returns:
            Dictionary with dataset information
        """
        return {
            'dataset_name': self.dataset_name,
            'data_path': self.data_path,
            'train_size': len(self._train_dataset),
            'validation_size': len(self._validation_dataset),
            'test_size': len(self._test_dataset),
            'validation_split': self.validation_split,
            'random_seed': self.random_seed
        }
