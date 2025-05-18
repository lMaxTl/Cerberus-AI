"""
Base defense implementation.

This module provides a base implementation of the DefenseInterface with common functionality
that can be reused by specific defense implementations.
"""

import logging
from typing import Optional, Dict, Any, List
import torch
import numpy as np

from defenses.interfaces.defense_interface import DefenseInterface
from core.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

class BaseDefense(DefenseInterface):
    """
    Base class for all model stealing defenses with common functionality.
    
    This class implements common functionality for all defenses, such as
    query tracking, detection statistics, and resource management.
    """
    
    def __init__(self, device: str = None, **kwargs):
        """
        Initialize the base defense.
        
        Args:
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.resource_manager = ResourceManager(preferred_device=device)
        self.device = self.resource_manager.get_device()
        
        self.defense_name = kwargs.get('defense_name', self.__class__.__name__)
        self.detection_threshold = kwargs.get('detection_threshold', 0.5)
        
        # Query tracking
        self.total_queries = 0
        self.detected_queries = 0
        
        # Detection performance tracking
        self.true_positives = 0  # Correctly identified attack queries
        self.false_positives = 0  # Benign queries incorrectly flagged as attacks
        self.true_negatives = 0  # Correctly identified benign queries
        self.false_negatives = 0  # Attack queries incorrectly identified as benign
        
        # Query history for analysis
        self.query_history: List[Dict[str, Any]] = []
        self.store_history = kwargs.get('store_history', False)
        self.max_history_size = kwargs.get('max_history_size', 1000)
        
        logger.info(f"Initialized {self.defense_name} defense on {self.device}")
    
    def monitor_query(self, input_data: torch.Tensor, predicted_class: int, is_attacker_query: bool) -> bool:
        """
        Monitors a single query and its predicted class.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            is_attacker_query: True if the query originates from a known attacker
            
        Returns:
            True if the query is classified as part of an attack, False otherwise
        """
        # Move input to the correct device
        input_data = self.resource_manager.to_device(input_data)
        
        # Increment query counter
        self.total_queries += 1
        
        # Extract features for the query
        features = self.get_query_features(input_data, predicted_class)
        
        # Perform detection (to be implemented by subclasses)
        is_detected = self._detect_attack(input_data, predicted_class, features)
        
        # Update detection statistics
        if is_detected:
            self.detected_queries += 1
            if is_attacker_query:
                self.true_positives += 1
            else:
                self.false_positives += 1
        else:
            if is_attacker_query:
                self.false_negatives += 1
            else:
                self.true_negatives += 1
        
        # Store query in history if enabled
        if self.store_history:
            query_info = {
                'input_hash': hash(input_data.cpu().numpy().tobytes()),
                'predicted_class': predicted_class,
                'is_attacker_query': is_attacker_query,
                'is_detected': is_detected,
                'features': features
            }
            
            self.query_history.append(query_info)
            
            # Limit history size
            if len(self.query_history) > self.max_history_size:
                self.query_history = self.query_history[-self.max_history_size:]
        
        return is_detected
    
    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> bool:
        """
        Detects if a query is part of an attack based on its features.
        
        This method must be implemented by subclasses.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            features: Features extracted for the query
            
        Returns:
            True if the query is classified as part of an attack, False otherwise
        """
        raise NotImplementedError("Subclasses must implement _detect_attack()")
    
    def get_detection_state(self) -> bool:
        """
        Returns the current overall detection state.
        
        Returns:
            True if an attack is currently considered detected, False otherwise
        """
        # Default implementation based on detection ratio
        if self.total_queries == 0:
            return False
        
        detection_ratio = self.detected_queries / self.total_queries
        return detection_ratio >= self.detection_threshold
    
    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """
        Extracts features relevant to the defense for a given query.
        
        This method should be overridden by subclasses to extract specific features.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            
        Returns:
            Dictionary of features or None
        """
        # Default implementation returns basic features
        return {
            'input_norm': torch.norm(input_data).item(),
            'predicted_class': predicted_class
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Returns internal statistics of the defense mechanism for analysis.
        
        Returns:
            Dictionary containing internal statistics
        """
        stats = {
            'total_queries': self.total_queries,
            'detected_queries': self.detected_queries,
            'detection_rate': self.detected_queries / self.total_queries if self.total_queries > 0 else 0,
            'detection_summary': self.get_detection_summary()
        }
        
        # Add precision, recall, F1 score if possible
        if self.true_positives + self.false_positives > 0:
            precision = self.true_positives / (self.true_positives + self.false_positives)
            stats['precision'] = precision
        
        if self.true_positives + self.false_negatives > 0:
            recall = self.true_positives / (self.true_positives + self.false_negatives)
            stats['recall'] = recall
            
        if 'precision' in stats and 'recall' in stats and stats['precision'] + stats['recall'] > 0:
            f1 = 2 * (stats['precision'] * stats['recall']) / (stats['precision'] + stats['recall'])
            stats['f1_score'] = f1
        
        return stats
    
    def reset(self) -> None:
        """
        Resets the internal state of the defense mechanism.
        """
        self.total_queries = 0
        self.detected_queries = 0
        self.query_history = []
        self.reset_detection_summary()
        
        logger.info(f"Reset {self.defense_name} defense state")
    
    def get_detection_summary(self) -> Dict[str, int]:
        """
        Returns a summary of detection performance.
        
        Returns:
            Dictionary with keys 'tp', 'fp', 'tn', 'fn' and their counts
        """
        return {
            'tp': self.true_positives,
            'fp': self.false_positives,
            'tn': self.true_negatives,
            'fn': self.false_negatives
        }
    
    def reset_detection_summary(self) -> None:
        """
        Resets the detection performance summary.
        """
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
    
    def get_total_queries(self) -> int:
        """
        Returns the total number of queries monitored.
        
        Returns:
            Total number of queries monitored
        """
        return self.total_queries
    
    def get_total_detected_queries(self) -> int:
        """
        Returns the total number of detected queries.
        
        Returns:
            Total number of queries detected as part of an attack
        """
        return self.detected_queries
