"""
ERENO Synthetic Data Generator - data structures
This module contains the main data structures for data generation.
"""

import random
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

from attacks.datafree.ereno.config import (
    USER_PROVIDED_NUMERICAL_FEATURES_INFO, 
    CATEGORICAL_FEATURES_INFO, 
    CLASS_LABELS,
    is_integer_feature,
    get_feature_bounds
)


@dataclass
class DatasetConfig:
    """Configuration for the Dataset Generation."""
    numerical_features: Dict[str, Dict[str, float]]
    categorical_features: Dict[str, Dict[str, List[str]]]
    class_labels: List[str]
    integer_features: List[str]
    
    @classmethod
    def default(cls):
        """Creates a default configuration."""
        return cls(
            numerical_features=USER_PROVIDED_NUMERICAL_FEATURES_INFO,
            categorical_features=CATEGORICAL_FEATURES_INFO,
            class_labels=CLASS_LABELS,
            integer_features=[name for name in USER_PROVIDED_NUMERICAL_FEATURES_INFO.keys() 
                            if is_integer_feature(name)]
        )


class StatisticalDistribution:
    """Helper functions for statistical distributions."""

    @staticmethod
    def generate_from_normal(mean: float, std: float, min_val: float, max_val: float, 
                           is_integer: bool = False) -> float:
        """
        Generates a value from a normal distribution with clipping to min/max.
        """
        if std == 0:
            # If standard deviation is 0, use the mean
            value = mean
        else:
            # Normal distribution with clipping
            value = np.random.normal(mean, std)
            value = np.clip(value, min_val, max_val)
        
        if is_integer:
            return int(round(value))
        return float(value)
    
    @staticmethod
    def generate_from_quartiles(q25: float, q50: float, q75: float, 
                              min_val: float, max_val: float, 
                              is_integer: bool = False) -> float:
        """
        Generates a value based on quartiles using a beta distribution.
        """
        # Normalize quartiles to [0,1]
        range_val = max_val - min_val
        if range_val == 0:
            return min_val if not is_integer else int(min_val)
        
        norm_q25 = (q25 - min_val) / range_val
        norm_q50 = (q50 - min_val) / range_val
        norm_q75 = (q75 - min_val) / range_val

        # Use beta distribution based on quartiles
        # Simple approximation: estimate alpha and beta from quartiles
        if norm_q50 > 0.5:
            alpha = 2.0
            beta = 1.5
        else:
            alpha = 1.5
            beta = 2.0

        # Generate value from beta distribution
        beta_value = np.random.beta(alpha, beta)
        value = min_val + beta_value * range_val
        
        if is_integer:
            return int(round(value))
        return float(value)


class SampleGenerator:
    """Main class for generating individual samples."""
    
    def __init__(self, config: DatasetConfig, random_seed: Optional[int] = None):
        self.config = config
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def generate_numerical_feature(self, feature_name: str) -> float:
        """Generates a value for a numerical feature."""
        if feature_name not in self.config.numerical_features:
            raise ValueError(f"Unknown numerical feature: {feature_name}")

        stats = self.config.numerical_features[feature_name]
        is_int = is_integer_feature(feature_name)

        # Use normal distribution as default
        return StatisticalDistribution.generate_from_normal(
            mean=stats["mean"],
            std=stats["std"],
            min_val=stats["min"],
            max_val=stats["max"],
            is_integer=is_int
        )
    
    def generate_categorical_feature(self, feature_name: str) -> str:
        """Generates a value for a categorical feature."""
        if feature_name not in self.config.categorical_features:
            raise ValueError(f"Unknown categorical feature: {feature_name}")

        values = self.config.categorical_features[feature_name]["values"]
        return random.choice(values)
    
    def generate_class_label(self) -> str:
        """Generates a random class label."""
        return random.choice(self.config.class_labels)
    
    def generate_base_sample(self, target_class: Optional[str] = None) -> Dict[str, Any]:
        """
        Generates a base sample without constraints.

        Args:
            target_class: Desired class label (optional)

        Returns:
            Dictionary with all features and class label
        """
        sample = {}

        # Generate numerical features
        for feature_name in self.config.numerical_features.keys():
            sample[feature_name] = self.generate_numerical_feature(feature_name)

        # Generate categorical features
        for feature_name in self.config.categorical_features.keys():
            sample[feature_name] = self.generate_categorical_feature(feature_name)

        # Set class label
        if target_class is not None:
            sample["@class@"] = target_class
        else:
            sample["@class@"] = self.generate_class_label()
        
        return sample
    
    def validate_sample(self, sample: Dict[str, Any]) -> bool:
        """
        Validates a sample against the configured boundaries.
        
        Args:
            sample: Sample to validate

        Returns:
            True if sample is valid
        """
        # Check numerical features
        for feature_name, value in sample.items():
            if feature_name in self.config.numerical_features:
                stats = self.config.numerical_features[feature_name]
                if not (stats["min"] <= value <= stats["max"]):
                    return False

        # Check categorical features
        for feature_name, value in sample.items():
            if feature_name in self.config.categorical_features:
                valid_values = self.config.categorical_features[feature_name]["values"]
                if value not in valid_values:
                    return False

        # Check class label
        if "@class@" in sample:
            if sample["@class@"] not in self.config.class_labels:
                return False
        
        return True

