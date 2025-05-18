"""
Registry module for component registration and discovery.

This module provides a registry system for dynamically registering and discovering
components such as models, attacks, defenses, and datasets.
"""

import logging
from typing import Any, Dict, Optional, Type, Callable

logger = logging.getLogger(__name__)

class Registry:
    """
    Registry for component registration and discovery.
    
    This class provides a registry system for dynamically registering and discovering
    components such as models, attacks, defenses, and datasets.
    """
    
    def __init__(self, name: str):
        """
        Initialize the registry.
        
        Args:
            name: Name of the registry
        """
        self.name = name
        self._registry: Dict[str, Any] = {}
        logger.debug(f"Created registry: {name}")
    
    def register(self, name: str = None) -> Callable:
        """
        Register a component in the registry.
        
        This method can be used as a decorator to register a component.
        
        Args:
            name: Name to register the component under. If None, uses the class name.
            
        Returns:
            Decorator function
        """
        def decorator(cls: Type) -> Type:
            key = name if name is not None else cls.__name__
            if key in self._registry:
                logger.warning(f"Overwriting existing registration for '{key}' in {self.name} registry")
            self._registry[key] = cls
            logger.debug(f"Registered '{key}' in {self.name} registry")
            return cls
        return decorator
    
    def get(self, name: str) -> Optional[Any]:
        """
        Get a component from the registry.
        
        Args:
            name: Name of the component to get
            
        Returns:
            The component, or None if not found
        """
        if name not in self._registry:
            logger.warning(f"Component '{name}' not found in {self.name} registry")
            return None
        return self._registry[name]
    
    def list(self) -> Dict[str, Any]:
        """
        List all registered components.
        
        Returns:
            Dictionary mapping component names to components
        """
        return self._registry.copy()
    
    def clear(self) -> None:
        """
        Clear the registry.
        """
        self._registry.clear()
        logger.debug(f"Cleared {self.name} registry")

# Create registries for different component types
model_registry = Registry("model")
attack_registry = Registry("attack")
defense_registry = Registry("defense")
dataset_registry = Registry("dataset")
coordination_registry = Registry("coordination")
visualizer_registry = Registry("visualizer")
