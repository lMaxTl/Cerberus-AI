"""
Validation module for testing attack implementations.

This module provides utilities for validating attack implementations and their integration
with the improved framework.
"""

import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, List, Optional, Tuple, Type

from core.registry import attack_registry
from core.factory import AttackFactory, ModelFactory
from models.interfaces.model_interface import ModelInterface
from attacks.interfaces.attack_interface import AttackInterface

logger = logging.getLogger(__name__)

class AttackValidator:
    """
    Validator for attack implementations.
    
    This class provides methods for validating attack implementations and their integration
    with the improved framework.
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the attack validator.
        
        Args:
            device: Device to use for validation
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"AttackValidator initialized with device: {self.device}")
        
        # Track validation results
        self.validation_results = {}
    
    def validate_attack_registration(self) -> Dict[str, bool]:
        """
        Validates that all attacks are correctly registered.
        
        Returns:
            Dictionary mapping attack names to registration status
        """
        logger.info("Validating attack registration...")
        
        # Get all registered attacks
        registered_attacks = attack_registry.list()
        
        # Check if each attack is properly registered
        registration_status = {}
        for attack_name, attack_class in registered_attacks.items():
            # Check if the class is a subclass of AttackInterface
            is_valid = issubclass(attack_class, AttackInterface)
            registration_status[attack_name] = is_valid
            
            if is_valid:
                logger.info(f"Attack '{attack_name}' is correctly registered")
            else:
                logger.warning(f"Attack '{attack_name}' is registered but does not implement AttackInterface")
        
        self.validation_results['registration'] = registration_status
        return registration_status
    
    def validate_attack_instantiation(self, 
                                     target_model: ModelInterface,
                                     substitute_model_class: Type[ModelInterface],
                                     substitute_model_args: Dict,
                                     initial_seed_loader: Optional[DataLoader] = None) -> Dict[str, bool]:
        """
        Validates that all attacks can be instantiated.
        
        Args:
            target_model: Target model for attacks
            substitute_model_class: Class for substitute model
            substitute_model_args: Arguments for substitute model
            initial_seed_loader: DataLoader with initial seed data
            
        Returns:
            Dictionary mapping attack names to instantiation status
        """
        logger.info("Validating attack instantiation...")
        
        # Get all registered attacks
        registered_attacks = attack_registry.list()
        
        # Try to instantiate each attack
        instantiation_status = {}
        for attack_name, attack_class in registered_attacks.items():
            try:
                # Create minimal configuration for the attack
                attack_config = {
                    'attack_type': attack_name,
                    'args': {}
                }
                
                # Try to instantiate the attack
                attack = AttackFactory.create_attack(
                    config=attack_config,
                    target_model=target_model,
                    substitute_model_class=substitute_model_class,
                    substitute_model_args=substitute_model_args,
                    initial_seed_loader=initial_seed_loader,
                    device=self.device
                )
                
                # Check if the attack was instantiated correctly
                is_valid = isinstance(attack, AttackInterface)
                instantiation_status[attack_name] = is_valid
                
                if is_valid:
                    logger.info(f"Attack '{attack_name}' can be instantiated correctly")
                else:
                    logger.warning(f"Attack '{attack_name}' was instantiated but is not an AttackInterface instance")
                
            except Exception as e:
                logger.error(f"Failed to instantiate attack '{attack_name}': {e}")
                instantiation_status[attack_name] = False
        
        self.validation_results['instantiation'] = instantiation_status
        return instantiation_status
    
    def create_dummy_model(self, input_shape: Tuple[int, ...], num_classes: int) -> ModelInterface:
        """
        Creates a dummy model for validation.
        
        Args:
            input_shape: Shape of input data (excluding batch dimension)
            num_classes: Number of output classes
            
        Returns:
            Dummy model
        """
        # Create a simple model configuration
        model_config = {
            'model_name': 'dummy_model',
            'args': {
                'input_shape': input_shape,
                'num_classes': num_classes
            }
        }
        
        # Create the model
        model = ModelFactory.create_model(model_config, device=self.device)
        return model
    
    def create_dummy_data(self, input_shape: Tuple[int, ...], num_classes: int, num_samples: int = 100) -> DataLoader:
        """
        Creates dummy data for validation.
        
        Args:
            input_shape: Shape of input data (excluding batch dimension)
            num_classes: Number of output classes
            num_samples: Number of samples to generate
            
        Returns:
            DataLoader with dummy data
        """
        # Generate random input data
        inputs = torch.randn(num_samples, *input_shape)
        
        # Generate random labels
        labels = torch.randint(0, num_classes, (num_samples,))
        
        # Create dataset and dataloader
        dataset = TensorDataset(inputs, labels)
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        return dataloader
    
    def validate_all_attacks(self, input_shape: Tuple[int, ...] = (1, 28, 28), num_classes: int = 10) -> Dict[str, Dict[str, bool]]:
        """
        Validates all aspects of all registered attacks.
        
        Args:
            input_shape: Shape of input data for dummy model
            num_classes: Number of output classes for dummy model
            
        Returns:
            Dictionary with validation results
        """
        logger.info(f"Starting comprehensive validation of all attacks...")
        
        # Create dummy model and data
        target_model = self.create_dummy_model(input_shape, num_classes)
        substitute_model_class = type(target_model)
        substitute_model_args = {
            'input_shape': input_shape,
            'num_classes': num_classes,
            'device': self.device
        }
        initial_seed_loader = self.create_dummy_data(input_shape, num_classes)
        
        # Validate registration
        registration_results = self.validate_attack_registration()
        
        # Validate instantiation
        instantiation_results = self.validate_attack_instantiation(
            target_model=target_model,
            substitute_model_class=substitute_model_class,
            substitute_model_args=substitute_model_args,
            initial_seed_loader=initial_seed_loader
        )
        
        # Combine results
        all_results = {
            'registration': registration_results,
            'instantiation': instantiation_results
        }
        
        # Log summary
        logger.info("Attack validation summary:")
        for validation_type, results in all_results.items():
            success_count = sum(1 for status in results.values() if status)
            total_count = len(results)
            logger.info(f"  {validation_type}: {success_count}/{total_count} successful")
        
        return all_results
