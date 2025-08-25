"""
Base defense implementation.

This module provides a base implementation of the DefenseInterface with common functionality
that can be reused by specific defense implementations.
"""

import logging
import sys
from typing import Optional, Dict, Any, List
import torch
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve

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
        self.max_history_size = kwargs.get('max_history_size', sys.maxsize)
        
        # Last model outputs (for defenses that need logits/probabilities)
        self._last_predictions: Optional[torch.Tensor] = None
        self._last_probabilities: Optional[torch.Tensor] = None
        
        logger.info(f"Initialized {self.defense_name} defense on {self.device}")
    
    def set_last_outputs(self, predictions: Optional[torch.Tensor], probabilities: Optional[torch.Tensor]) -> None:
        """
        Allows the caller to provide the most recent model outputs (logits or class scores)
        and optional probability vectors for use in the next monitor_query call.
        """
        self._last_predictions = predictions
        self._last_probabilities = probabilities
    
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
        feature_vector = self.get_query_feature_vector(input_data, predicted_class)
        
        # Perform detection (to be implemented by subclasses)
        detection_score = self._detect_attack(input_data, predicted_class, features)
        is_detected = detection_score >= self.detection_threshold
        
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
                'timestamp': np.datetime64('now'),
                'input_hash': hash(input_data.cpu().numpy().tobytes()),
                'predicted_class': predicted_class,
                'is_attacker_query': is_attacker_query,
                'is_detected': is_detected,
                'detection_score': detection_score,
                'features': features,
                'feature_vector': feature_vector
            }
            
            self.query_history.append(query_info)
            
            # Limit history size
            if len(self.query_history) > self.max_history_size:
                self.query_history = self.query_history[-self.max_history_size:]
        
        return is_detected
    
    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        """
        Detects if a query is part of an attack based on its features.
        
        This method must be implemented by subclasses.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            features: Features extracted for the query

        Returns:
            A detection score (float) indicating the likelihood of an attack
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
    
    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        """
        Extracts features as a numerical NumPy array for ML tasks.
        This method should be overridden by subclasses for more meaningful features.
        """
        # Default implementation: [input_norm, predicted_class]
        # Ensure predicted_class is float for the array.
        return np.array([
            torch.norm(input_data).item(),
            float(predicted_class)
        ])
    
    def get_stats(self) -> Dict[str, Any]:
        stats = {
            'defense_name': self.defense_name,
            'total_queries': self.total_queries,
            'detected_queries': self.detected_queries,
            'detection_rate': self.detected_queries / self.total_queries if self.total_queries > 0 else 0.0,
            'detection_summary': self.get_detection_summary(),
            'detection_threshold_used': self.detection_threshold
        }

        if self.store_history and self.query_history:
            # Ensure all items have the required keys before processing
            valid_history = [q for q in self.query_history if 
                             'timestamp' in q and 
                             'is_attacker_query' in q and 
                             'is_detected' in q and
                             'detection_score' in q and
                             'feature_vector' in q]
            
            if len(valid_history) < len(self.query_history):
                logger.warning(f"Some query history items were incomplete and excluded from full stats generation. Found {len(valid_history)} valid items out of {len(self.query_history)}.")

            if not valid_history:
                logger.warning("No valid query history items to generate detailed stats.")
                # Add empty arrays for consistency if no valid history
                stats['roc_fpr'] = np.array([])
                stats['roc_tpr'] = np.array([])
                stats['roc_thresholds'] = np.array([])
                stats['pr_precision'] = np.array([])
                stats['pr_recall'] = np.array([])
                stats['cumulative_true_positives_ts'] = np.array([])
                stats['cumulative_false_positives_ts'] = np.array([])
                stats['actual_attack_indices_ts'] = []
                stats['normal_query_features'] = []
                stats['attack_query_features'] = []
                return stats 

            # Data for t-SNE and L2 norm plots
            stats['normal_query_features'] = [
                q['feature_vector'] for q in valid_history if not q['is_attacker_query'] and q['feature_vector'] is not None
            ]
            stats['attack_query_features'] = [
                q['feature_vector'] for q in valid_history if q['is_attacker_query'] and q['feature_vector'] is not None
            ]

            # Data for time-series plot
            query_history_sorted = sorted(valid_history, key=lambda x: x['timestamp'])
            
            cumulative_true_positives_ts = []
            cumulative_false_positives_ts = []
            actual_attack_indices_ts = []
            current_tp = 0
            current_fp = 0
            for i, query in enumerate(query_history_sorted):
                if query['is_detected']:
                    if query['is_attacker_query']:
                        current_tp += 1
                    else:
                        current_fp += 1
                cumulative_true_positives_ts.append(current_tp)
                cumulative_false_positives_ts.append(current_fp)
                
                if query['is_attacker_query']:
                    actual_attack_indices_ts.append(i) # Store index in sorted list

            stats['cumulative_true_positives_ts'] = np.array(cumulative_true_positives_ts)
            stats['cumulative_false_positives_ts'] = np.array(cumulative_false_positives_ts)
            stats['actual_attack_indices_ts'] = actual_attack_indices_ts

            # Data for ROC and Precision-Recall curves
            y_true = np.array([q['is_attacker_query'] for q in query_history_sorted], dtype=int)
            y_scores = np.array([q['detection_score'] for q in query_history_sorted], dtype=float)

            if len(np.unique(y_true)) > 1 and len(y_scores) > 1 : # Need at least two classes for roc_curve
                fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
                precision, recall, pr_thresholds = precision_recall_curve(y_true, y_scores)
                
                stats['roc_fpr'] = fpr
                stats['roc_tpr'] = tpr
                stats['roc_thresholds'] = roc_thresholds
                stats['pr_precision'] = precision
                stats['pr_recall'] = recall
                # pr_thresholds are for precision/recall, often one less element than p/r.
                # Store them if needed, or derive points based on p/r.
            else:
                logger.warning(f"Not enough data diversity to compute ROC/PR curves for {self.defense_name}. "
                               f"Need at least one positive and one negative sample. y_true unique: {np.unique(y_true)}")
                stats['roc_fpr'] = np.array([0, 1]) # Default non-informative
                stats['roc_tpr'] = np.array([0, 1]) # Default non-informative
                stats['pr_precision'] = np.array([0,1])
                stats['pr_recall'] = np.array([1,0])

        # Add overall precision, recall, F1 score (based on the fixed self.detection_threshold)
        tp = self.true_positives
        fp = self.false_positives
        tn = self.true_negatives
        fn = self.false_negatives

        if tp + fp > 0:
            stats['overall_precision'] = tp / (tp + fp)
        else:
            stats['overall_precision'] = 0.0
        
        if tp + fn > 0:
            stats['overall_recall'] = tp / (tp + fn)
        else:
            stats['overall_recall'] = 0.0
            
        if 'overall_precision' in stats and 'overall_recall' in stats and \
           stats['overall_precision'] + stats['overall_recall'] > 0:
            p = stats['overall_precision']
            r = stats['overall_recall']
            stats['overall_f1_score'] = 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0
        else:
            stats['overall_f1_score'] = 0.0
        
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
