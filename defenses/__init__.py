"""
Defense module for the Model Stealing Attack Framework.

This module contains defense mechanisms and strategies that can be employed
to protect against model stealing attacks.
"""
from .prada_defense import PradaDefense
from .prada_client_defense import PradaClientDefense
from .fdinet_defense import FDINetDefense
from .cluster_defense import ClusterDefense
from .cluster_group_defense import ClusterGroupDefense