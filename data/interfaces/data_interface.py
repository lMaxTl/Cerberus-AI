"""
Data interface module.

This module defines the base interface for all datasets in the framework.
"""

from abc import ABC, abstractmethod
from torch.utils.data import DataLoader, Dataset

class DatasetInterface(ABC):
    """
    Base interface for all datasets defining the data loading and preprocessing.
    """

    @abstractmethod
    def load_data(self, batch_size: int = 64) -> tuple[DataLoader, DataLoader]:
        """
        Loads the dataset and returns train and test DataLoader.

        Args:
            batch_size: The batch size for the DataLoader.

        Returns:
            A tuple containing (train_loader, test_loader).
        """
        pass

    @abstractmethod
    def get_sample(self, index: int, train: bool = True):
        """
        Returns a single sample from the train or test dataset.

        Args:
            index: The index of the sample.
            train: Whether the sample should be from the train dataset (True) or the test dataset (False).

        Returns:
            The sample and the associated label.
        """
        pass

    @property
    @abstractmethod
    def train_dataset(self) -> Dataset:
        """
        Returns the train dataset.
        
        Returns:
            The train dataset
        """
        pass

    @property
    @abstractmethod
    def validation_dataset(self) -> Dataset:
        """
        Returns the validation dataset.
        
        Returns:
            The validation dataset
        """
        pass

    @property
    @abstractmethod
    def test_dataset(self) -> Dataset:
        """
        Returns the test dataset.
        
        Returns:
            The test dataset
        """
        pass

    @abstractmethod
    def get_validation_loader(self, batch_size: int = 64) -> DataLoader:
        """
        Creates and returns a DataLoader for the validation dataset.

        Args:
            batch_size: The batch size for the DataLoader.

        Returns:
            A DataLoader for the validation set.
        """
        pass
    
    @abstractmethod
    def get_seed_loader(self, seed_size: int, batch_size: int = 64) -> DataLoader:
        """
        Creates and returns a DataLoader for initial seed data.
        
        Args:
            seed_size: Number of samples to include in the seed dataset
            batch_size: The batch size for the DataLoader
            
        Returns:
            A DataLoader for the seed data
        """
        pass

    @abstractmethod
    def get_dataset_info(self) -> dict:
        """
        Return information about the dataset.
        
        Returns:
            Dictionary with dataset information
        """
        pass
