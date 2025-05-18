"""
Validation script for testing attack implementations.

This script validates the attack implementations and their integration with the improved framework.
"""

import logging
import sys
import os
import torch

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.validation import AttackValidator
from core.registry import attack_registry
from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack
from attacks.tramer_linesearch_attack import TramerLineSearchAttack
from attacks.papernot_attack import PapernotAttack

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """
    Main function to run validation tests.
    """
    logger.info("Starting attack validation...")
    
    # Create validator
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    validator = AttackValidator(device=device)
    
    # Ensure attacks are registered
    if 'jacobian_based_attack' not in attack_registry.list():
        logger.info("Registering JacobianBasedAttack manually...")
        attack_registry.register('jacobian_based_attack')(JacobianBasedAttack)
    
    if 'tramer_linesearch_attack' not in attack_registry.list():
        logger.info("Registering TramerLineSearchAttack manually...")
        attack_registry.register('tramer_linesearch_attack')(TramerLineSearchAttack)
    
    if 'papernot_attack' not in attack_registry.list():
        logger.info("Registering PapernotAttack manually...")
        attack_registry.register('papernot_attack')(PapernotAttack)
    
    # Run validation
    results = validator.validate_all_attacks()
    
    # Print summary
    logger.info("Validation complete. Summary:")
    for validation_type, type_results in results.items():
        success_count = sum(1 for status in type_results.values() if status)
        total_count = len(type_results)
        logger.info(f"  {validation_type}: {success_count}/{total_count} successful")
        
        # Print details for failed validations
        if success_count < total_count:
            logger.info("  Failed validations:")
            for attack_name, status in type_results.items():
                if not status:
                    logger.info(f"    - {attack_name}")
    
    return results

if __name__ == "__main__":
    main()
