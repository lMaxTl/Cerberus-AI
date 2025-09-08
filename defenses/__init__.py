"""
Defense module for the Model Stealing Attack Framework.

This module contains defense mechanisms and strategies that can be employed
to protect against model stealing attacks.
"""
from defenses.prada_defense import PradaDefense
from defenses.prada_client_defense import PradaClientDefense
from defenses.fdinet_defense import FDINetDefense
from defenses.cluster_defense import ClusterDefense
from defenses.cluster_group_defense import ClusterGroupDefense
from defenses.cnn_rf_defense import CNNRFDefense
from defenses.entropy_defense import EntropyDefense
from defenses.tensor_defense import TensorDefense
from defenses.tensor_with_feature_defense import TensorWithFeatureDefense