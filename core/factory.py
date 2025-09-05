"""
Factory module for creating components.

This module provides factory classes for creating models, attacks, defenses, and datasets
based on configuration.
"""

import importlib
import logging
from typing import Any, Dict, Optional, Type 
from torch.utils.data import DataLoader 

from core.registry import model_registry, attack_registry, defense_registry, dataset_registry
from models.interfaces.model_interface import ModelInterface
from attacks.interfaces.attack_interface import AttackInterface
from defenses.interfaces.defense_interface import DefenseInterface
from data.interfaces.data_interface import DatasetInterface

logger = logging.getLogger(__name__)

class BaseFactory:
    """
    Base factory class with common functionality.
    """
    
    @staticmethod
    def import_class(module_path: str, class_name: str) -> Type:
        """
        Imports a class from a module.
        
        Args:
            module_path: Path to the module
            class_name: Name of the class
            
        Returns:
            The class
            
        Raises:
            ImportError: If the module or class cannot be imported
        """
        try:
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            return cls
        except (ImportError, AttributeError) as e:
            logger.error(f"Failed to import {class_name} from {module_path}: {e}")
            raise ImportError(f"Failed to import {class_name} from {module_path}") from e

class ModelFactory(BaseFactory):
    """
    Factory for creating model instances.
    """
    
    @staticmethod
    def create_model(config: Dict[str, Any], device: Optional[str] = None) -> ModelInterface: 
        """
        Creates a model instance based on configuration.
        
        Args:
            config: Configuration dictionary
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            
        Returns:
            Model instance
            
        Raises:
            ValueError: If the model cannot be created
        """
        model_name = config.get('model_name')
        
        # Try to get from registry first
        if model_name:
            model_class = model_registry.get(model_name)
            if model_class:
                logger.info(f"Creating model '{model_name}' from registry")
                model_args = config.get('args', {})
                if device:
                    model_args['device'] = device
                return model_class(**model_args)
        
        # Fall back to module/class import
        module_path = config.get('module')
        class_name = config.get('class_name')
        
        if not module_path or not class_name:
            raise ValueError("Model configuration must include 'module' and 'class_name' or a registered 'model_name'")
        
        try:
            model_class = BaseFactory.import_class(module_path, class_name)
            model_args = config.get('args', {})
            if device:
                model_args['device'] = device
            return model_class(**model_args)
        except Exception as e:
            logger.error(f"Failed to create model: {e}")
            raise ValueError(f"Failed to create model: {e}") from e

class AttackFactory(BaseFactory):
    """
    Factory for creating attack instances.
    """
    
    @staticmethod
    def create_attack(
        config: Dict[str, Any],
        target_model: ModelInterface,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: Optional[DataLoader] = None,
        distributed_attack_manager: Optional[Any] = None, 
        device: Optional[str] = None, 
        attack_name: Optional[str] = None, 
        benign_user_validation_loader: Optional[DataLoader] = None,
        data_handler: Optional[DatasetInterface] = None,
        experiment_config: Optional[Dict[str, Any]] = None
    ) -> AttackInterface:
        """
        Creates an attack instance based on configuration.
        
        Args:
            config: Configuration dictionary
            target_model: Target model to attack
            substitute_model_class: Class for the substitute model
            substitute_model_args: Arguments for the substitute model
            initial_seed_loader: DataLoader with initial seed data
            distributed_attack_manager: Manager for distributed attacks
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            attack_name: Name for the attack
            benign_user_validation_loader: DataLoader for benign user simulation during attack.
            
        Returns:
            Attack instance
            
        Raises:
            ValueError: If the attack cannot be created
        """
        attack_type = config.get('attack_type')
        
        # Try to get from registry first
        if attack_type:
            attack_class = attack_registry.get(attack_type)
            if attack_class:
                logger.info(f"Creating attack '{attack_type}' from registry")
                attack_args = config.get('args', {})
                return attack_class(
                    target_model=target_model,
                    substitute_model_class=substitute_model_class,
                    substitute_model_args=substitute_model_args,
                    initial_seed_loader=initial_seed_loader,
                    distributed_attack_manager=distributed_attack_manager,
                    device=device,
                    attack_name=attack_name or attack_type,
                    benign_user_validation_loader=benign_user_validation_loader, 
                    data_handler=data_handler,
                    experiment_config=experiment_config,
                    **attack_args
                )
        
        # Fall back to module/class import
        module_path = config.get('module')
        class_name = config.get('class_name')
        
        if not module_path or not class_name:
            raise ValueError("Attack configuration must include 'module' and 'class_name' or a registered 'attack_type'")
        
        try:
            attack_class = BaseFactory.import_class(module_path, class_name)
            attack_args = config.get('args', {})
            return attack_class(
                target_model=target_model,
                substitute_model_class=substitute_model_class,
                substitute_model_args=substitute_model_args,
                initial_seed_loader=initial_seed_loader,
                distributed_attack_manager=distributed_attack_manager,
                device=device,
                attack_name=attack_name or class_name,
                benign_user_validation_loader=benign_user_validation_loader,
                data_handler=data_handler,
                experiment_config=experiment_config,
                **attack_args
            )
        except Exception as e:
            logger.error(f"Failed to create attack: {e}")
            raise ValueError(f"Failed to create attack: {e}") from e

class DatasetFactory(BaseFactory):
    """
    Factory for creating dataset instances.
    """
    
    @staticmethod
    def create_dataset(config: Dict[str, Any], device: Optional[str] = None) -> DatasetInterface:
        """
        Creates a dataset instance based on configuration.
        
        Args:
            config: Configuration dictionary
            device: Device to use for dataset-related operations (e.g., if tensors are moved to device)
            
        Returns:
            Dataset instance
            
        Raises:
            ValueError: If the dataset cannot be created
        """
        dataset_name = config.get('dataset_type')
        
        # Try to get from registry first
        if dataset_name:
            dataset_class = dataset_registry.get(dataset_name)
            if dataset_class:
                logger.info(f"Creating dataset '{dataset_name}' from registry")
                dataset_args = config.get('args', {})
                if device: 
                    dataset_args['device'] = device
                return dataset_class(**dataset_args)
        
        # Fall back to module/class import
        module_path = config.get('module')
        class_name = config.get('class_name')
        
        if not module_path or not class_name:
            raise ValueError("Dataset configuration must include 'module' and 'class_name' or a registered 'dataset_name'")
        
        try:
            dataset_class = BaseFactory.import_class(module_path, class_name)
            dataset_args = config.get('args', {})
            if device: # Pass device to dataset args if provided
                dataset_args['device'] = device
            return dataset_class(**dataset_args)
        except Exception as e:
            logger.error(f"Failed to create dataset: {e}")
            raise ValueError(f"Failed to create dataset: {e}") from e

class DefenseFactory(BaseFactory):
    """
    Factory for creating defense instances.
    """
    
    @staticmethod
    def create_defense(config: Dict[str, Any], device: Optional[str] = None) -> DefenseInterface:
        """
        Creates a defense instance based on configuration.
        
        Args:
            config: Configuration dictionary
            device: Device to use for defense mechanism
            
        Returns:
            Defense instance
            
        Raises:
            ValueError: If the defense cannot be created
        """
        defense_type = config.get('defense_type')
        
        # Try to get from registry first
        if defense_type:
            defense_class = defense_registry.get(defense_type)
            if defense_class:
                logger.info(f"Creating defense '{defense_type}' from registry")
                defense_args = config.get('args', {})
                if device:
                    defense_args['device'] = device
                return defense_class(**defense_args)
        
        # Fall back to module/class import
        module_path = config.get('module')
        class_name = config.get('class_name')
        
        if not module_path or not class_name:
            raise ValueError("Defense configuration must include 'module' and 'class_name' or a registered 'defense_type'")
        
        try:
            defense_class = BaseFactory.import_class(module_path, class_name)
            defense_args = config.get('args', {})
            if device:
                defense_args['device'] = device
            return defense_class(**defense_args)
        except Exception as e:
            logger.error(f"Failed to create defense: {e}")
            raise ValueError(f"Failed to create defense: {e}") from e
