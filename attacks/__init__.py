"""
Attack module for the Model Stealing Attack Framework.

This module contains various attack implementations, including both black-box and white-box attacks.
"""
from attacks.blackbox.papernot_attack import PapernotAttack
from attacks.blackbox.prada_attack import PradaAttack
from attacks.blackbox.tramer_linesearch_attack import TramerLineSearchAttack
from attacks.whitebox.jacobian_based_attack import JacobianBasedAttack
from attacks.datafree.datafree_attack import DataFreeAttack