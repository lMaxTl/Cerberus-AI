"""
Resource manager module for optimizing resource usage.

This module provides a ResourceManager class for managing device allocation,
memory optimization, and resource tracking.
"""

import gc
import logging
import torch
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

class ResourceManager:
    """
    Manager for optimizing resource usage in the framework.
    
    This class handles device allocation, memory optimization, and resource tracking
    to ensure efficient use of computational resources.
    """
    
    def __init__(self, preferred_device: Optional[str] = None):
        """
        Initialize the resource manager.
        
        Args:
            preferred_device: Preferred device to use ('cpu', 'cuda', or specific GPU index)
        """
        self.device = self._get_device(preferred_device)
        logger.info(f"ResourceManager initialized with device: {self.device}")
        
        # Track memory usage
        self.peak_memory_usage = 0
        self.current_memory_usage = 0
        
        # Update initial memory usage
        self._update_memory_usage()
    
    def _get_device(self, preferred_device: Optional[str] = None) -> torch.device:
        """
        Determines the appropriate device based on availability and preference.
        
        Args:
            preferred_device: Preferred device to use ('cpu', 'cuda', or specific GPU index)
            
        Returns:
            The selected device
        """
        # Default to CPU
        device = torch.device('cpu')
        
        # Check if CUDA is available
        if torch.cuda.is_available():
            if preferred_device is None or preferred_device == 'cuda':
                # Use default CUDA device
                device = torch.device('cuda')
            elif preferred_device.startswith('cuda:') and preferred_device[5:].isdigit():
                # Use specific CUDA device if available
                device_idx = int(preferred_device[5:])
                if device_idx < torch.cuda.device_count():
                    device = torch.device(preferred_device)
                else:
                    logger.warning(f"Requested CUDA device {device_idx} not available. "
                                  f"Using default CUDA device instead.")
                    device = torch.device('cuda')
        # Check if mps is available (Apple)
        elif torch.backends.mps.is_available() and preferred_device == 'mps':
            device = torch.device('mps')
            logger.info("Using Apple MPS device.")
        elif preferred_device is not None and preferred_device != 'cpu':
            logger.warning(f"CUDA not available. Using CPU instead of requested {preferred_device}.")
        
        return device
    
    def get_device(self) -> torch.device:
        """
        Returns the current device.
        
        Returns:
            The current device
        """
        return self.device
    
    def to_device(self, data: Any) -> Any:
        """
        Moves data to the current device.
        
        Args:
            data: Data to move to device
            
        Returns:
            Data on the current device
        """
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        elif isinstance(data, (list, tuple)) and all(isinstance(x, torch.Tensor) for x in data):
            return [x.to(self.device) for x in data]
        else:
            return data
    
    def optimize_memory(self) -> None:
        """
        Optimizes memory usage by clearing unused tensors and running garbage collection.
        """
        # Empty CUDA cache if using CUDA
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        # Run garbage collection
        gc.collect()
        
        # Update memory usage
        self._update_memory_usage()
        
        logger.debug(f"Memory optimized. Current usage: {self.current_memory_usage / 1024**2:.2f} MB")
    
    def _update_memory_usage(self) -> None:
        """
        Updates memory usage statistics.
        """
        if self.device.type == 'cuda':
            # Get current CUDA memory usage
            current_memory = torch.cuda.memory_allocated()
            peak_memory = torch.cuda.max_memory_allocated()
            
            self.current_memory_usage = current_memory
            self.peak_memory_usage = max(self.peak_memory_usage, peak_memory)
            
            # Reset peak memory stats
            torch.cuda.reset_peak_memory_stats()
    
    def get_memory_stats(self) -> dict:
        """
        Returns memory usage statistics.
        
        Returns:
            Dictionary with memory usage statistics
        """
        self._update_memory_usage()
        
        return {
            'current_memory_mb': self.current_memory_usage / 1024**2,
            'peak_memory_mb': self.peak_memory_usage / 1024**2,
            'device': str(self.device)
        }
