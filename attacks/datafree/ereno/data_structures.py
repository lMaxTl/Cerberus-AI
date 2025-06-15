"""
ERENO Synthetic Data Generator - Datenstrukturen
Dieses Modul enthält die Hauptdatenstrukturen für die Datengenerierung.
"""

import random
import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from config import (
    USER_PROVIDED_NUMERICAL_FEATURES_INFO, 
    CATEGORICAL_FEATURES_INFO, 
    CLASS_LABELS,
    is_integer_feature,
    get_feature_bounds
)


@dataclass
class DatasetConfig:
    """Konfiguration für die Dataset-Generierung."""
    numerical_features: Dict[str, Dict[str, float]]
    categorical_features: Dict[str, Dict[str, List[str]]]
    class_labels: List[str]
    integer_features: List[str]
    
    @classmethod
    def default(cls):
        """Erstellt eine Standard-Konfiguration."""
        return cls(
            numerical_features=USER_PROVIDED_NUMERICAL_FEATURES_INFO,
            categorical_features=CATEGORICAL_FEATURES_INFO,
            class_labels=CLASS_LABELS,
            integer_features=[name for name in USER_PROVIDED_NUMERICAL_FEATURES_INFO.keys() 
                            if is_integer_feature(name)]
        )


class StatisticalDistribution:
    """Hilfsfunktionen für statistische Verteilungen."""
    
    @staticmethod
    def generate_from_normal(mean: float, std: float, min_val: float, max_val: float, 
                           is_integer: bool = False) -> float:
        """
        Generiert einen Wert aus einer Normalverteilung mit Clipping auf Min/Max.
        """
        if std == 0:
            # Wenn Standardabweichung 0 ist, verwende den Mittelwert
            value = mean
        else:
            # Normalverteilung mit Clipping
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
        Generiert einen Wert basierend auf Quartilen mit einer Beta-Verteilung.
        """
        # Normalisiere die Quartile auf [0,1]
        range_val = max_val - min_val
        if range_val == 0:
            return min_val if not is_integer else int(min_val)
        
        norm_q25 = (q25 - min_val) / range_val
        norm_q50 = (q50 - min_val) / range_val
        norm_q75 = (q75 - min_val) / range_val
        
        # Verwende Beta-Verteilung basierend auf Quartilen
        # Einfache Approximation: alpha und beta aus Quartilen schätzen
        if norm_q50 > 0.5:
            alpha = 2.0
            beta = 1.5
        else:
            alpha = 1.5
            beta = 2.0
            
        # Generiere Wert aus Beta-Verteilung
        beta_value = np.random.beta(alpha, beta)
        value = min_val + beta_value * range_val
        
        if is_integer:
            return int(round(value))
        return float(value)


class SampleGenerator:
    """Hauptklasse für die Generierung einzelner Samples."""
    
    def __init__(self, config: DatasetConfig, random_seed: Optional[int] = None):
        self.config = config
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)
    
    def generate_numerical_feature(self, feature_name: str) -> float:
        """Generiert einen Wert für ein numerisches Feature."""
        if feature_name not in self.config.numerical_features:
            raise ValueError(f"Unbekanntes numerisches Feature: {feature_name}")
        
        stats = self.config.numerical_features[feature_name]
        is_int = is_integer_feature(feature_name)
        
        # Verwende Normalverteilung als Standard
        return StatisticalDistribution.generate_from_normal(
            mean=stats["mean"],
            std=stats["std"],
            min_val=stats["min"],
            max_val=stats["max"],
            is_integer=is_int
        )
    
    def generate_categorical_feature(self, feature_name: str) -> str:
        """Generiert einen Wert für ein kategoriales Feature."""
        if feature_name not in self.config.categorical_features:
            raise ValueError(f"Unbekanntes kategoriales Feature: {feature_name}")
        
        values = self.config.categorical_features[feature_name]["values"]
        return random.choice(values)
    
    def generate_class_label(self) -> str:
        """Generiert ein zufälliges Klassenlabel."""
        return random.choice(self.config.class_labels)
    
    def generate_base_sample(self, target_class: Optional[str] = None) -> Dict[str, Any]:
        """
        Generiert ein Basis-Sample ohne Constraints.
        
        Args:
            target_class: Gewünschtes Klassenlabel (optional)
            
        Returns:
            Dictionary mit allen Features und Klassenlabel
        """
        sample = {}
        
        # Generiere numerische Features
        for feature_name in self.config.numerical_features.keys():
            sample[feature_name] = self.generate_numerical_feature(feature_name)
        
        # Generiere kategoriale Features
        for feature_name in self.config.categorical_features.keys():
            sample[feature_name] = self.generate_categorical_feature(feature_name)
        
        # Setze Klassenlabel
        if target_class is not None:
            sample["@class@"] = target_class
        else:
            sample["@class@"] = self.generate_class_label()
        
        return sample
    
    def validate_sample(self, sample: Dict[str, Any]) -> bool:
        """
        Validiert ein Sample gegen die konfigurierten Grenzen.
        
        Args:
            sample: Zu validierendes Sample
            
        Returns:
            True wenn Sample gültig ist
        """
        # Prüfe numerische Features
        for feature_name, value in sample.items():
            if feature_name in self.config.numerical_features:
                stats = self.config.numerical_features[feature_name]
                if not (stats["min"] <= value <= stats["max"]):
                    return False
        
        # Prüfe kategoriale Features
        for feature_name, value in sample.items():
            if feature_name in self.config.categorical_features:
                valid_values = self.config.categorical_features[feature_name]["values"]
                if value not in valid_values:
                    return False
        
        # Prüfe Klassenlabel
        if "@class@" in sample:
            if sample["@class@"] not in self.config.class_labels:
                return False
        
        return True

