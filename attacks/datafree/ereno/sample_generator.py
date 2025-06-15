"""
ERENO Synthetic Data Generator - Sample Generator
This module implements the main logic for batch generation of samples.
"""

import random
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import logging

from attacks.datafree.ereno.data_structures import SampleGenerator, DatasetConfig
from attacks.datafree.ereno.constraints import apply_inter_feature_constraints, validate_constraints
from attacks.datafree.ereno.config import USER_PROVIDED_NUMERICAL_FEATURES_INFO

logger = logging.getLogger(__name__)

class BatchSampleGenerator:
    """Extended class for batch generation of samples with constraints."""
    
    def __init__(self, config: Optional[DatasetConfig] = None, random_seed: Optional[int] = None):
        """
        Initializes the batch sample generator.
        
        Args:
            config: Dataset configuration (uses default if None)
            random_seed: Seed for reproducibility
        """
        self.config = config or DatasetConfig.default()
        self.base_generator = SampleGenerator(self.config, random_seed)
        self.random_seed = random_seed
        
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def generate_sample_with_constraints(self, target_class: Optional[str] = None,
                                       max_attempts: int = 10) -> Dict[str, Any]:
        """
        Generates a single sample with applied constraints.

        Args:
            target_class: Desired class label
            max_attempts: Maximum number of attempts in case of constraint violations

        Returns:
            Generated and validated sample
        """
        for attempt in range(max_attempts):
            # Generate base sample
            sample = self.base_generator.generate_base_sample(target_class)

            # Apply constraints
            constrained_sample = apply_inter_feature_constraints(
                sample, 
                sample["@class@"], 
                self.config.numerical_features
            )

            # Validate sample
            if (self.base_generator.validate_sample(constrained_sample) and 
                validate_constraints(constrained_sample, self.config.numerical_features)):
                return constrained_sample

        # Fallback: Return last sample even if not perfectly validated
        logger.info(f"Warning: Sample after {max_attempts} attempts not fully validated")
        return constrained_sample
    
    def generate_balanced_dataset(self, total_samples: int, 
                                class_distribution: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
        """
        Generates a balanced dataset with specified class distribution.

        Args:
            total_samples: Total number of samples to generate
            class_distribution: Distribution of classes (None for uniform distribution)
            
        Returns:
            List of generated samples
        """
        if class_distribution is None:
            # Uniform distribution
            samples_per_class = total_samples // len(self.config.class_labels)
            class_distribution = {cls: samples_per_class for cls in self.config.class_labels}

            # Distribute remaining samples
            remaining = total_samples - sum(class_distribution.values())
            for i, cls in enumerate(self.config.class_labels[:remaining]):
                class_distribution[cls] += 1
        else:
            # Convert percentages to absolute numbers
            class_distribution = {
                cls: int(total_samples * ratio) 
                for cls, ratio in class_distribution.items()
            }
        
        dataset = []
        
        for class_label, count in class_distribution.items():
            logger.info(f"Generating {count} samples for class '{class_label}'...")
            for i in range(count):
                sample = self.generate_sample_with_constraints(target_class=class_label)
                dataset.append(sample)

                # Progress indicator
                if (i + 1) % max(1, count // 10) == 0:
                    logger.info(f"  {i + 1}/{count} samples generated")

        # Shuffle the dataset
        random.shuffle(dataset)
        return dataset
    
    def generate_class_specific_dataset(self, class_label: str, 
                                      num_samples: int) -> List[Dict[str, Any]]:
        """
        Generates a dataset for a specific class.

        Args:
            class_label: Class label
            num_samples: Number of samples to generate

        Returns:
            List of samples for the specified class
        """
        if class_label not in self.config.class_labels:
            raise ValueError(f"Unknown class label: {class_label}")

        dataset = []
        logger.info(f"Generating {num_samples} samples for class '{class_label}'...")
        
        for i in range(num_samples):
            sample = self.generate_sample_with_constraints(target_class=class_label)
            dataset.append(sample)

            # Progress indicator
            if (i + 1) % max(1, num_samples // 20) == 0:
                logger.info(f"  {i + 1}/{num_samples} samples generated")

        return dataset
    
    def analyze_generated_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyzes a generated dataset and returns statistics.

        Args:
            dataset: Dataset to analyze

        Returns:
            Dictionary with analysis results
        """
        if not dataset:
            return {"error": "Empty dataset"}
        
        df = pd.DataFrame(dataset)
        
        analysis = {
            "total_samples": len(dataset),
            "class_distribution": df["@class@"].value_counts().to_dict(),
            "numerical_stats": {},
            "categorical_stats": {},
            "constraint_violations": 0
        }

        # Analyze numerical features
        for feature in self.config.numerical_features.keys():
            if feature in df.columns:
                analysis["numerical_stats"][feature] = {
                    "mean": float(df[feature].mean()),
                    "std": float(df[feature].std()),
                    "min": float(df[feature].min()),
                    "max": float(df[feature].max()),
                    "median": float(df[feature].median())
                }

        # Analyze categorical features
        for feature in self.config.categorical_features.keys():
            if feature in df.columns:
                analysis["categorical_stats"][feature] = df[feature].value_counts().to_dict()

        # Check for constraint violations
        violations = 0
        for sample in dataset:
            if not validate_constraints(sample, self.config.numerical_features):
                violations += 1
        
        analysis["constraint_violations"] = violations
        analysis["constraint_violation_rate"] = violations / len(dataset)
        
        return analysis
    
    def export_to_csv(self, dataset: List[Dict[str, Any]], filename: str) -> None:
        """
        Exports the dataset as a CSV file.

        Args:
            dataset: Dataset to export
            filename: Filename for the export
        """
        if not dataset:
            raise ValueError("Empty dataset cannot be exported")

        df = pd.DataFrame(dataset)

        # Sort columns: class label last
        columns = [col for col in df.columns if col != "@class@"]
        if "@class@" in df.columns:
            columns.append("@class@")
        
        df = df[columns]
        df.to_csv(filename, index=False)
        logger.info(f"Dataset successfully exported to {filename}")
    
    def export_to_json(self, dataset: List[Dict[str, Any]], filename: str) -> None:
        """
        Exports the dataset as a JSON file.

        Args:
            dataset: Dataset to export
            filename: Filename for the export
        """
        import json
        
        if not dataset:
            raise ValueError("Empty dataset cannot be exported")

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        logger.info(f"Dataset successfully exported to {filename}")
    
    def compare_with_original_stats(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compares the statistics of the generated dataset with the original statistics.

        Args:
            dataset: Generated dataset

        Returns:
            Comparison statistics
        """
        if not dataset:
            return {"error": "Empty dataset"}

        df = pd.DataFrame(dataset)
        comparison = {}
        
        for feature, original_stats in self.config.numerical_features.items():
            if feature in df.columns:
                generated_stats = {
                    "mean": float(df[feature].mean()),
                    "std": float(df[feature].std()),
                    "min": float(df[feature].min()),
                    "max": float(df[feature].max())
                }
                
                comparison[feature] = {
                    "original": {k: v for k, v in original_stats.items() 
                               if k in ["mean", "std", "min", "max"]},
                    "generated": generated_stats,
                    "differences": {
                        "mean_diff": abs(generated_stats["mean"] - original_stats["mean"]),
                        "std_diff": abs(generated_stats["std"] - original_stats["std"]),
                        "range_coverage": (
                            (generated_stats["max"] - generated_stats["min"]) / 
                            (original_stats["max"] - original_stats["min"])
                            if original_stats["max"] != original_stats["min"] else 1.0
                        )
                    }
                }
        
        return comparison

