"""
ERENO Synthetic Data Generator - Hauptapplikation
Command-line Interface für die Generierung synthetischer IEC-61850 Daten.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional

from data_structures import DatasetConfig
from sample_generator import BatchSampleGenerator


def parse_class_distribution(distribution_str: str) -> Dict[str, float]:
    """
    Parst eine Klassenverteilung aus einem String.
    Format: "normal:0.5,attack:0.3,other:0.2"
    
    Args:
        distribution_str: String mit Klassenverteilung
        
    Returns:
        Dictionary mit Klassenverteilung
    """
    distribution = {}
    
    for pair in distribution_str.split(','):
        if ':' in pair:
            class_name, ratio_str = pair.split(':', 1)
            try:
                ratio = float(ratio_str)
                distribution[class_name.strip()] = ratio
            except ValueError:
                print(f"Warnung: Ungültiges Verhältnis für Klasse {class_name}: {ratio_str}")
    
    return distribution


def main():
    """Hauptfunktion der Applikation."""
    parser = argparse.ArgumentParser(
        description="ERENO Synthetic Data Generator - Generiert synthetische IEC-61850 Intrusion Detection Daten",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Beispiele:
  %(prog)s --samples 1000 --output dataset.csv
  %(prog)s --samples 500 --class normal --output normal_data.csv
  %(prog)s --samples 2000 --distribution "normal:0.6,attack:0.4" --output mixed_data.csv
  %(prog)s --config my_config.json --samples 1000 --output custom_data.csv
        """
    )
    
    # Grundlegende Optionen
    parser.add_argument('--samples', '-n', type=int, default=1000,
                       help='Anzahl der zu generierenden Samples (Standard: 1000)')
    
    parser.add_argument('--output', '-o', type=str, required=True,
                       help='Ausgabedatei (CSV oder JSON basierend auf Dateierweiterung)')
    
    parser.add_argument('--seed', type=int, default=None,
                       help='Random Seed für Reproduzierbarkeit')
    
    # Klassenoptionen
    parser.add_argument('--class', dest='target_class', type=str, default=None,
                       help='Generiert nur Samples einer spezifischen Klasse')
    
    parser.add_argument('--distribution', type=str, default=None,
                       help='Klassenverteilung im Format "klasse1:ratio1,klasse2:ratio2,..."')
    
    # Analyse-Optionen
    parser.add_argument('--analyze', action='store_true',
                       help='Führt eine Analyse des generierten Datasets durch')
    
    parser.add_argument('--compare', action='store_true',
                       help='Vergleicht die generierten Statistiken mit den Original-Statistiken')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Ausführliche Ausgabe')
    
    args = parser.parse_args()
    
    # Validiere Argumente
    if args.target_class and args.distribution:
        print("Fehler: --class und --distribution können nicht gleichzeitig verwendet werden")
        sys.exit(1)
    
    # Lade Konfiguration
    config = DatasetConfig.default()
    
    # Initialisiere Generator
    generator = BatchSampleGenerator(config, args.seed)
    
    if args.verbose:
        print(f"Generator initialisiert mit Seed: {args.seed}")
        print(f"Verfügbare Klassen: {', '.join(config.class_labels)}")
    
    # Generiere Dataset
    try:
        if args.target_class:
            # Einzelne Klasse
            if args.target_class not in config.class_labels:
                print(f"Fehler: Unbekannte Klasse '{args.target_class}'")
                print(f"Verfügbare Klassen: {', '.join(config.class_labels)}")
                sys.exit(1)
            
            dataset = generator.generate_class_specific_dataset(args.target_class, args.samples)
            
        elif args.distribution:
            # Benutzerdefinierte Verteilung
            class_distribution = parse_class_distribution(args.distribution)
            
            # Validiere Klassen
            invalid_classes = [cls for cls in class_distribution.keys() if cls not in config.class_labels]
            if invalid_classes:
                print(f"Fehler: Unbekannte Klassen: {', '.join(invalid_classes)}")
                print(f"Verfügbare Klassen: {', '.join(config.class_labels)}")
                sys.exit(1)
            
            dataset = generator.generate_balanced_dataset(args.samples, class_distribution)
            
        else:
            # Ausgewogenes Dataset
            dataset = generator.generate_balanced_dataset(args.samples)
        
        print(f"\\n{len(dataset)} Samples erfolgreich generiert!")
        
    except Exception as e:
        print(f"Fehler bei der Datengenerierung: {e}")
        sys.exit(1)
    
    # Exportiere Dataset
    try:
        output_path = Path(args.output)
        
        if output_path.suffix.lower() == '.json':
            generator.export_to_json(dataset, args.output)
        else:
            # Standard: CSV
            generator.export_to_csv(dataset, args.output)
        
    except Exception as e:
        print(f"Fehler beim Export: {e}")
        sys.exit(1)
    
    # Führe Analyse durch falls gewünscht
    if args.analyze or args.verbose:
        print("\\nDataset-Analyse:")
        analysis = generator.analyze_generated_dataset(dataset)
        
        print(f"  Gesamtanzahl Samples: {analysis['total_samples']}")
        print(f"  Constraint-Verletzungen: {analysis['constraint_violations']} ({analysis['constraint_violation_rate']:.2%})")
        
        print("\\n  Klassenverteilung:")
        for class_name, count in analysis['class_distribution'].items():
            percentage = count / analysis['total_samples'] * 100
            print(f"    {class_name}: {count} ({percentage:.1f}%)")
        
        if args.verbose:
            print("\\n  Numerische Feature-Statistiken (erste 5):")
            for i, (feature, stats) in enumerate(list(analysis['numerical_stats'].items())[:5]):
                print(f"    {feature}:")
                print(f"      Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
                print(f"      Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
    
    # Vergleiche mit Original-Statistiken
    if args.compare:
        print("\\nVergleich mit Original-Statistiken:")
        comparison = generator.compare_with_original_stats(dataset)
        
        # Zeige die 5 Features mit den größten Abweichungen
        features_by_mean_diff = sorted(
            [(feat, comp['differences']['mean_diff']) for feat, comp in comparison.items()],
            key=lambda x: x[1], reverse=True
        )
        
        print("  Features mit größten Mittelwert-Abweichungen:")
        for feature, diff in features_by_mean_diff[:5]:
            comp = comparison[feature]
            print(f"    {feature}:")
            print(f"      Original Mean: {comp['original']['mean']:.6f}")
            print(f"      Generated Mean: {comp['generated']['mean']:.6f}")
            print(f"      Differenz: {diff:.6f}")
    
    print(f"\\nFertig! Dataset gespeichert in: {args.output}")


if __name__ == "__main__":
    main()
