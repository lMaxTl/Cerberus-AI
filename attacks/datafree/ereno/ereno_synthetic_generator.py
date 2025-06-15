"""
ERENO Synthetic Data Generator - Command-Line Interface
Command-line interface for generating synthetic IEC-61850 data.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import logging

from data_structures import DatasetConfig
from sample_generator import BatchSampleGenerator

logger = logging.getLogger(__name__)


def parse_class_distribution(distribution_str: str) -> Dict[str, float]:
    """
    Parses a class distribution from a string.
    Format: "normal:0.5,attack:0.3,other:0.2"
    
    Args:
        distribution_str: String with class distribution

    Returns:
        Dictionary with class distribution
    """
    distribution = {}
    
    for pair in distribution_str.split(','):
        if ':' in pair:
            class_name, ratio_str = pair.split(':', 1)
            try:
                ratio = float(ratio_str)
                distribution[class_name.strip()] = ratio
            except ValueError:
                logger.info(f"Warnung: Ungültiges Verhältnis für Klasse {class_name}: {ratio_str}")
    
    return distribution


def main():
    """Main function of the application."""
    parser = argparse.ArgumentParser(
        description="ERENO Synthetic Data Generator - Generates synthetic IEC-61850 Intrusion Detection data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --samples 1000 --output dataset.csv
  %(prog)s --samples 500 --class normal --output normal_data.csv
  %(prog)s --samples 2000 --distribution "normal:0.6,attack:0.4" --output mixed_data.csv
  %(prog)s --config my_config.json --samples 1000 --output custom_data.csv
        """
    )

    # Basic options
    parser.add_argument('--samples', '-n', type=int, default=1000,
                       help='Number of samples to generate (default: 1000)')
    
    parser.add_argument('--output', '-o', type=str, required=True,
                       help='Output file (CSV or JSON based on file extension)')
    
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility')
    
    # Class options
    parser.add_argument('--class', dest='target_class', type=str, default=None,
                       help='Generates samples for a specific class only')
    
    parser.add_argument('--distribution', type=str, default=None,
                       help='Class distribution in the format "class1:ratio1,class2:ratio2,..."')

    # Analysis options
    parser.add_argument('--analyze', action='store_true',
                       help='Performs an analysis of the generated dataset')

    parser.add_argument('--compare', action='store_true',
                       help='Compares the generated statistics with the original statistics')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.target_class and args.distribution:
        logger.info("Error: --class and --distribution cannot be used together")
        sys.exit(1)

    # Load configuration
    config = DatasetConfig.default()

    # Initialize generator
    generator = BatchSampleGenerator(config, args.seed)
    
    if args.verbose:
        logger.info(f"Generator initialized with seed: {args.seed}")
        logger.info(f"Available classes: {', '.join(config.class_labels)}")

    # Generate dataset
    try:
        if args.target_class:
            # Single class
            if args.target_class not in config.class_labels:
                logger.info(f"Error: Unknown class '{args.target_class}'")
                logger.info(f"Available classes: {', '.join(config.class_labels)}")
                sys.exit(1)
            
            dataset = generator.generate_class_specific_dataset(args.target_class, args.samples)
            
        elif args.distribution:
            # Custom distribution
            class_distribution = parse_class_distribution(args.distribution)

            # Validate classes
            invalid_classes = [cls for cls in class_distribution.keys() if cls not in config.class_labels]
            if invalid_classes:
                logger.info(f"Error: Unknown classes: {', '.join(invalid_classes)}")
                logger.info(f"Available classes: {', '.join(config.class_labels)}")
                sys.exit(1)
            
            dataset = generator.generate_balanced_dataset(args.samples, class_distribution)
            
        else:
            # Balanced dataset
            dataset = generator.generate_balanced_dataset(args.samples)
        
        logger.info(f"\\n{len(dataset)} Samples erfolgreich generiert!")
        
    except Exception as e:
        logger.info(f"Fehler bei der Datengenerierung: {e}")
        sys.exit(1)

    # Export dataset
    try:
        output_path = Path(args.output)
        
        if output_path.suffix.lower() == '.json':
            generator.export_to_json(dataset, args.output)
        else:
            # Default: CSV
            generator.export_to_csv(dataset, args.output)
        
    except Exception as e:
        logger.info(f"Error during export: {e}")
        sys.exit(1)

    # Perform analysis if requested
    if args.analyze or args.verbose:
        logger.info("\\nDataset Analysis:")
        analysis = generator.analyze_generated_dataset(dataset)

        logger.info(f"  Total samples: {analysis['total_samples']}")
        logger.info(f"  Constraint violations: {analysis['constraint_violations']} ({analysis['constraint_violation_rate']:.2%})")

        logger.info("\\n  Class distribution:")
        for class_name, count in analysis['class_distribution'].items():
            percentage = count / analysis['total_samples'] * 100
            logger.info(f"    {class_name}: {count} ({percentage:.1f}%)")
        
        if args.verbose:
            logger.info("\\n  Numerical feature statistics (first 5):")
            for i, (feature, stats) in enumerate(list(analysis['numerical_stats'].items())[:5]):
                logger.info(f"    {feature}:")
                logger.info(f"      Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
                logger.info(f"      Range: [{stats['min']:.6f}, {stats['max']:.6f}]")

    # Compare with original statistics
    if args.compare:
        logger.info("\\nComparison with original statistics:")
        comparison = generator.compare_with_original_stats(dataset)

        # Show the 5 features with the largest deviations
        features_by_mean_diff = sorted(
            [(feat, comp['differences']['mean_diff']) for feat, comp in comparison.items()],
            key=lambda x: x[1], reverse=True
        )

        logger.info("  Features with largest mean deviations:")
        for feature, diff in features_by_mean_diff[:5]:
            comp = comparison[feature]
            logger.info(f"    {feature}:")
            logger.info(f"      Original Mean: {comp['original']['mean']:.6f}")
            logger.info(f"      Generated Mean: {comp['generated']['mean']:.6f}")
            logger.info(f"      Difference: {diff:.6f}")

    logger.info(f"\\nDone! Dataset saved to: {args.output}")


if __name__ == "__main__":
    main()
