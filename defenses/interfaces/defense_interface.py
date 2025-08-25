"""
Defense interface module.

This module defines the base interface for all model stealing defense mechanisms in the framework.
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import torch

class DefenseInterface(ABC):
    """
    Abstract Base Class for Model Stealing Detection/Defense Mechanisms.
    Defenses monitor queries made to a target model.
    """

    @abstractmethod
    def monitor_query(self, input_data: torch.Tensor, predicted_class: int, is_attacker_query: bool) -> bool:
        """
        Monitors a single query and its predicted class.

        Updates the internal state of the defense mechanism based on the query.
        This method should be called sequentially for each query in a batch
        if the defense logic depends on the order or relationship between queries.

        Args:
            input_data: The input tensor for the query (potentially preprocessed/flattened,
                        depending on the defense implementation needs, likely on CPU).
            predicted_class: The integer class label predicted by the target model.
            is_attacker_query: True if the query originates from a known attacker, False otherwise.

        Returns:
            bool: True if the query (or the sequence leading up to it) is classified
                  as part of an attack, False otherwise.
        """
        pass

    @abstractmethod
    def get_detection_state(self) -> bool:
        """
        Returns the current overall detection state.

        Returns:
            bool: True if an attack is currently considered detected based on the
                  monitored queries, False otherwise.
        """
        pass

    @abstractmethod
    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """
        Extracts features relevant to the defense for a given query.
        This can be used by meta-learners or DRL agents.

        Args:
            input_data: The input tensor for the query (as processed by monitor_query).
            predicted_class: The integer class label predicted by the target model.

        Returns:
            Optional[Dict[str, Any]]: A dictionary of features (e.g., {'dmin': 0.5, 'shapiro_w': 0.9})
                                      or None if no features are extracted.
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Returns internal statistics of the defense mechanism for analysis.

        Returns:
            Dict[str, Any]: A dictionary containing internal statistics.
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """
        Resets the internal state of the defense mechanism.
        """
        pass

    @abstractmethod
    def get_detection_summary(self) -> Dict[str, int]:
        """
        Returns a summary of detection performance.

        Returns:
            Dict[str, int]: A dictionary with keys 'tp', 'fp', 'tn', 'fn' and their counts.
        """
        pass

    @abstractmethod
    def reset_detection_summary(self) -> None:
        """
        Resets the detection performance summary (TP, FP, TN, FN counts).
        """
        pass

    @abstractmethod
    def get_total_queries(self) -> int:
        """
        Returns the total number of queries monitored.
        
        Returns:
            int: Total number of queries monitored
        """
        pass
    
    @abstractmethod
    def get_total_detected_queries(self) -> int:
        """
        Returns the total number of detected queries.
        
        Returns:
            int: Total number of queries detected as part of an attack
        """
        pass

    @abstractmethod
    def set_last_outputs(self, predictions: Optional[torch.Tensor], probabilities: Optional[torch.Tensor]) -> None:
        """
        Sets the last outputs of the defense mechanism.
        """
        pass
