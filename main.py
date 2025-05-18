"""
Main module for the improved framework.

This module provides the main entry point for the improved framework.
"""

import argparse
import logging
import os
import yaml
import torch
from typing import Dict, Any

from core.factory import ModelFactory, AttackFactory, DatasetFactory
from experiment.experiment_runner import ExperimentRunner

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def parse_args():
    """
    Parse command line arguments.
    
    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(description='Model Stealing Attack Framework')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    parser.add_argument('--output-dir', type=str, default='./output', help='Directory for output files')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    return parser.parse_args()

def main():
    """
    Main entry point for the framework.
    """
    # Parse command line arguments
    args = parse_args()
    
    # Set logging level
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    
    try:
        # Create experiment runner
        experiment_runner = ExperimentRunner(
            config_path=args.config,
            output_dir_base=args.output_dir,
        )
        
        # Run experiment
        results = experiment_runner.run_experiment()
        
        # Log results
        logger.info(f"Experiment completed successfully.")
        
        return 0
    except Exception as e:
        logger.exception(f"Error running experiment: {e}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)
