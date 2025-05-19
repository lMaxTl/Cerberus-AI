"""
Configuration validator module.

This module provides utilities for validating configuration dictionaries
against schemas to ensure they contain all required fields and have the correct types.
"""

import logging
from typing import Any, Dict, List, Optional, Union, Callable

logger = logging.getLogger(__name__)

class ConfigValidationError(Exception):
    """Exception raised when configuration validation fails."""
    pass

class ConfigValidator:
    """
    Validator for configuration dictionaries.
    
    This class provides methods for validating configuration dictionaries
    against schemas to ensure they contain all required fields and have the correct types.
    """
    
    @staticmethod
    def validate(config: Dict[str, Any], schema: Dict[str, Any]) -> None:
        """
        Validate a configuration dictionary against a schema.
        
        Args:
            config: Configuration dictionary to validate
            schema: Schema dictionary defining required fields and types
            
        Raises:
            ConfigValidationError: If validation fails
        """
        if not isinstance(config, dict):
            raise ConfigValidationError(f"Configuration must be a dictionary, got {type(config)}")
            
        # Check required fields
        for field, field_schema in schema.items():
            if field_schema.get('required', False) and field not in config:
                raise ConfigValidationError(f"Required field '{field}' missing from configuration")
                
        # Validate fields that are present
        for field, value in config.items():
            if field in schema:
                field_schema = schema[field]
                
                # Validate type
                expected_type = field_schema.get('type')
                if expected_type and not isinstance(value, expected_type):
                    raise ConfigValidationError(
                        f"Field '{field}' has incorrect type. Expected {expected_type.__name__}, got {type(value).__name__}"
                    )
                
                # Validate nested schema
                nested_schema = field_schema.get('schema')
                if nested_schema and isinstance(value, dict):
                    try:
                        ConfigValidator.validate(value, nested_schema)
                    except ConfigValidationError as e:
                        raise ConfigValidationError(f"Validation failed for nested field '{field}': {e}")
                
                # Validate list items
                item_schema = field_schema.get('items')
                if item_schema and isinstance(value, list):
                    for i, item in enumerate(value):
                        if isinstance(item_schema, dict) and isinstance(item, dict):
                            try:
                                ConfigValidator.validate(item, item_schema)
                            except ConfigValidationError as e:
                                raise ConfigValidationError(f"Validation failed for item {i} in list '{field}': {e}")
                        elif 'type' in item_schema and not isinstance(item, item_schema['type']):
                            raise ConfigValidationError(
                                f"Item {i} in list '{field}' has incorrect type. "
                                f"Expected {item_schema['type'].__name__}, got {type(item).__name__}"
                            )
                
                # Validate with custom validator
                validator = field_schema.get('validator')
                if validator and callable(validator):
                    if not validator(value):
                        raise ConfigValidationError(f"Custom validation failed for field '{field}'")
    
    @staticmethod
    def create_model_schema() -> Dict[str, Any]:
        """
        Create a schema for model configuration.
        
        Returns:
            Schema dictionary for model configuration
        """
        return {
            'model_name': {'type': str, 'required': True},
            'module': {'type': str, 'required': False},
            'class_name': {'type': str, 'required': False},
            'args': {'type': dict, 'required': False},
            'train_new': {'type': bool, 'required': False},
            'training_epochs': {'type': int, 'required': False},
            'model_filename': {'type': str, 'required': False},
            'verbose': {'type': int, 'required': False}
        }
    
    @staticmethod
    def create_attack_schema() -> Dict[str, Any]:
        """
        Create a schema for attack configuration.
        
        Returns:
            Schema dictionary for attack configuration
        """
        return {
            'attack_type': {'type': str, 'required': True},
            'module': {'type': str, 'required': False},
            'class_name': {'type': str, 'required': False},
            'args': {'type': dict, 'required': False},
            'attack_name': {'type': str, 'required': False},
            'substitute_model_params': {
                'type': dict, 
                'required': True,
                'schema': {
                    'module': {'type': str, 'required': True},
                    'class_name': {'type': str, 'required': True},
                    'args': {'type': dict, 'required': False}
                }
            },
            'distributed_attack_manager': {
                'type': dict,
                'required': False,
                'schema': {
                    'num_clients': {'type': int, 'required': False},
                    'coordination_strategy': {'type': str, 'required': False}
                }
            }
        }
    
    @staticmethod
    def create_defense_schema() -> Dict[str, Any]:
        """
        Create a schema for defense configuration.
        
        Returns:
            Schema dictionary for defense configuration
        """
        return {
            'defense_type': {'type': str, 'required': True},
            'module': {'type': str, 'required': False},
            'class_name': {'type': str, 'required': False},
            'args': {'type': dict, 'required': False},
            'enabled': {'type': bool, 'required': False},
            'initial_benign_batches_for_d_min': {'type': int, 'required': False}
        }
    
    @staticmethod
    def create_dataset_schema() -> Dict[str, Any]:
        """
        Create a schema for dataset configuration.
        
        Returns:
            Schema dictionary for dataset configuration
        """
        return {
            'dataset_type': {'type': str, 'required': True},
            'module': {'type': str, 'required': False},
            'class_name': {'type': str, 'required': False},
            'data_path': {'type': str, 'required': True},
            'args': {'type': dict, 'required': False},
            'batch_size': {'type': int, 'required': True},
            'initial_seed_size': {'type': int, 'required': False}
        }
    
    @staticmethod
    def create_experiment_schema() -> Dict[str, Any]:
        """
        Create a schema for experiment configuration.
        
        Returns:
            Schema dictionary for experiment configuration
        """
        return {
            'experiment_name': {'type': str, 'required': True},
            'device': {'type': str, 'required': False},
            'target_model_params': {
                'type': dict,
                'required': True,
                'schema': ConfigValidator.create_model_schema()
            },
            'data_params': {
                'type': dict,
                'required': True,
                'schema': ConfigValidator.create_dataset_schema()
            },
            'attack_params': {
                'type': dict,
                'required': True,
                'schema': ConfigValidator.create_attack_schema()
            },
            'defense_params': {
                'type': dict,
                'required': False,
                'schema': ConfigValidator.create_defense_schema()
            },
            'phases': {
                'type': dict,
                'required': False
            },
            'visualization': {
                'type': dict,
                'required': False
            }
        }
