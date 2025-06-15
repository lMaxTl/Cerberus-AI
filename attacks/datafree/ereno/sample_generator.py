"""
ERENO Synthetic Data Generator - Sample Generator
Dieses Modul implementiert die Hauptlogik für die Batch-Generierung von Samples.
"""

import random
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from data_structures import SampleGenerator, DatasetConfig
from constraints import apply_inter_feature_constraints, validate_constraints
from config import USER_PROVIDED_NUMERICAL_FEATURES_INFO


class BatchSampleGenerator:
    """Erweiterte Klasse für die Batch-Generierung von Samples mit Constraints."""
    
    def __init__(self, config: Optional[DatasetConfig] = None, random_seed: Optional[int] = None):
        """
        Initialisiert den Batch-Sample-Generator.
        
        Args:
            config: Dataset-Konfiguration (verwendet Standard wenn None)
            random_seed: Seed für Reproduzierbarkeit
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
        Generiert ein einzelnes Sample mit angewendeten Constraints.
        
        Args:
            target_class: Gewünschtes Klassenlabel
            max_attempts: Maximale Anzahl von Versuchen bei Constraint-Verletzungen
            
        Returns:
            Generiertes und validiertes Sample
        """
        for attempt in range(max_attempts):
            # Generiere Basis-Sample
            sample = self.base_generator.generate_base_sample(target_class)
            
            # Wende Constraints an
            constrained_sample = apply_inter_feature_constraints(
                sample, 
                sample["@class@"], 
                self.config.numerical_features
            )
            
            # Validiere Sample
            if (self.base_generator.validate_sample(constrained_sample) and 
                validate_constraints(constrained_sample, self.config.numerical_features)):
                return constrained_sample
        
        # Fallback: Gib letztes Sample zurück auch wenn nicht perfekt validiert
        print(f"Warnung: Sample nach {max_attempts} Versuchen nicht vollständig validiert")
        return constrained_sample
    
    def generate_balanced_dataset(self, total_samples: int, 
                                class_distribution: Optional[Dict[str, float]] = None) -> List[Dict[str, Any]]:
        """
        Generiert ein ausgewogenes Dataset mit spezifizierter Klassenverteilung.
        
        Args:
            total_samples: Gesamtanzahl der zu generierenden Samples
            class_distribution: Verteilung der Klassen (None für gleichmäßige Verteilung)
            
        Returns:
            Liste von generierten Samples
        """
        if class_distribution is None:
            # Gleichmäßige Verteilung
            samples_per_class = total_samples // len(self.config.class_labels)
            class_distribution = {cls: samples_per_class for cls in self.config.class_labels}
            
            # Verteile übrige Samples
            remaining = total_samples - sum(class_distribution.values())
            for i, cls in enumerate(self.config.class_labels[:remaining]):
                class_distribution[cls] += 1
        else:
            # Konvertiere Prozentangaben zu absoluten Zahlen
            class_distribution = {
                cls: int(total_samples * ratio) 
                for cls, ratio in class_distribution.items()
            }
        
        dataset = []
        
        for class_label, count in class_distribution.items():
            print(f"Generiere {count} Samples für Klasse '{class_label}'...")
            
            for i in range(count):
                sample = self.generate_sample_with_constraints(target_class=class_label)
                dataset.append(sample)
                
                # Fortschrittsanzeige
                if (i + 1) % max(1, count // 10) == 0:
                    print(f"  {i + 1}/{count} Samples generiert")
        
        # Mische das Dataset
        random.shuffle(dataset)
        return dataset
    
    def generate_class_specific_dataset(self, class_label: str, 
                                      num_samples: int) -> List[Dict[str, Any]]:
        """
        Generiert ein Dataset für eine spezifische Klasse.
        
        Args:
            class_label: Klassenlabel
            num_samples: Anzahl der zu generierenden Samples
            
        Returns:
            Liste von Samples der spezifizierten Klasse
        """
        if class_label not in self.config.class_labels:
            raise ValueError(f"Unbekanntes Klassenlabel: {class_label}")
        
        dataset = []
        print(f"Generiere {num_samples} Samples für Klasse '{class_label}'...")
        
        for i in range(num_samples):
            sample = self.generate_sample_with_constraints(target_class=class_label)
            dataset.append(sample)
            
            # Fortschrittsanzeige
            if (i + 1) % max(1, num_samples // 20) == 0:
                print(f"  {i + 1}/{num_samples} Samples generiert")
        
        return dataset
    
    def analyze_generated_dataset(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analysiert ein generiertes Dataset und gibt Statistiken zurück.
        
        Args:
            dataset: Zu analysierendes Dataset
            
        Returns:
            Dictionary mit Analyseergebnissen
        """
        if not dataset:
            return {"error": "Leeres Dataset"}
        
        df = pd.DataFrame(dataset)
        
        analysis = {
            "total_samples": len(dataset),
            "class_distribution": df["@class@"].value_counts().to_dict(),
            "numerical_stats": {},
            "categorical_stats": {},
            "constraint_violations": 0
        }
        
        # Analysiere numerische Features
        for feature in self.config.numerical_features.keys():
            if feature in df.columns:
                analysis["numerical_stats"][feature] = {
                    "mean": float(df[feature].mean()),
                    "std": float(df[feature].std()),
                    "min": float(df[feature].min()),
                    "max": float(df[feature].max()),
                    "median": float(df[feature].median())
                }
        
        # Analysiere kategoriale Features
        for feature in self.config.categorical_features.keys():
            if feature in df.columns:
                analysis["categorical_stats"][feature] = df[feature].value_counts().to_dict()
        
        # Prüfe Constraint-Verletzungen
        violations = 0
        for sample in dataset:
            if not validate_constraints(sample, self.config.numerical_features):
                violations += 1
        
        analysis["constraint_violations"] = violations
        analysis["constraint_violation_rate"] = violations / len(dataset)
        
        return analysis
    
    def export_to_csv(self, dataset: List[Dict[str, Any]], filename: str) -> None:
        """
        Exportiert das Dataset als CSV-Datei.
        
        Args:
            dataset: Zu exportierendes Dataset
            filename: Dateiname für den Export
        """
        if not dataset:
            raise ValueError("Leeres Dataset kann nicht exportiert werden")
        
        df = pd.DataFrame(dataset)
        
        # Sortiere Spalten: Klassenlabel zuletzt
        columns = [col for col in df.columns if col != "@class@"]
        if "@class@" in df.columns:
            columns.append("@class@")
        
        df = df[columns]
        df.to_csv(filename, index=False)
        print(f"Dataset erfolgreich nach {filename} exportiert")
    
    def export_to_json(self, dataset: List[Dict[str, Any]], filename: str) -> None:
        """
        Exportiert das Dataset als JSON-Datei.
        
        Args:
            dataset: Zu exportierendes Dataset
            filename: Dateiname für den Export
        """
        import json
        
        if not dataset:
            raise ValueError("Leeres Dataset kann nicht exportiert werden")
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        print(f"Dataset erfolgreich nach {filename} exportiert")
    
    def compare_with_original_stats(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Vergleicht die Statistiken des generierten Datasets mit den Original-Statistiken.
        
        Args:
            dataset: Generiertes Dataset
            
        Returns:
            Vergleichsstatistiken
        """
        if not dataset:
            return {"error": "Leeres Dataset"}
        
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

