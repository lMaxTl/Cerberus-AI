"""
FDINet defense implementation.

This module provides an implementation of the Feature Distortion Index (FDI) defense
mechanism as described in the paper "FDINet: Protecting against DNN Model Extraction
using Feature Distortion Index" by Yao et al.
"""

import torch
import numpy as np
from typing import Optional, Dict, Any, List
import logging
from collections import defaultdict

from defenses.base_defense import BaseDefense
from core.registry import defense_registry
from core.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

@defense_registry.register('fdinet_defense')
class FDINetDefense(BaseDefense):
    """
    Implementation of the FDINet defense mechanism based on Feature Distortion Index (FDI).
    
    FDINet measures the feature distribution deviation between received queries and training data
    by calculating the Feature Distortion Index (FDI) and using it to train a binary classifier
    that can identify malicious queries.
    """
    
    def __init__(self,
                 num_anchor_samples_per_class: int = 10,
                 layer_indices: Optional[List[int]] = None,
                 detection_threshold: float = 0.5,
                 batch_size: int = 32,
                 device: Optional[str] = None,
                 defense_name: str = "FDINet_Defense",
                 **kwargs):
        """
        Initializes the FDINet defense.
        
        Args:
            num_anchor_samples_per_class: Number of high-confidence samples to select from
                                          training set as anchor samples for each class.
            layer_indices: Indices of layers to extract features from. If None, uses all layers.
            detection_threshold: Threshold for detection (0.5 means majority voting).
            batch_size: Batch size for processing.
            device: Device to use ('cpu', 'cuda', or specific GPU index).
            defense_name: Name of this defense instance.
            **kwargs: Additional keyword arguments for BaseDefense.
        """
        super().__init__(device=device, defense_name=defense_name, **kwargs)
        
        self.num_anchor_samples_per_class = num_anchor_samples_per_class
        self.layer_indices = layer_indices
        self.detection_threshold = detection_threshold
        self.batch_size = batch_size
        
        # Anchor samples per class
        self.anchor_samples = {}  # {class_label: [(tensor, layer_features), ...]}
        
        # Training data for the binary classifier
        self.positive_samples = []  # List of FDI vectors from benign queries
        self.negative_samples = []  # List of FDI vectors from malicious queries
        
        # Binary classifier (decision boundary)
        self.classifier = None
        
        # Feature extractor function (to be set by the model)
        self.feature_extractor = None
        
        # Track if the defense is initialized
        self.is_initialized = False
        
        # Track FDI values for analysis
        self.fdi_history = []
        self.max_fdi_history = 1000
        
        logger.info(f"{self.defense_name} initialized: "
                   f"anchor_samples_per_class={self.num_anchor_samples_per_class}, "
                   f"detection_threshold={self.detection_threshold}")
    
    def set_feature_extractor(self, feature_extractor):
        """
        Sets the feature extractor function.
        
        Args:
            feature_extractor: Function that extracts features from input data.
                              Should return a dictionary of {layer_name: features}.
        """
        self.feature_extractor = feature_extractor
        logger.info(f"Feature extractor set for {self.defense_name}")
    
    def initialize_with_training_data(self, 
                                     training_data: List[torch.Tensor],
                                     training_labels: List[int],
                                     model):
        """
        Initializes the defense with training data to select anchor samples.
        
        Args:
            training_data: List of training samples.
            training_labels: List of corresponding labels.
            model: The victim model to extract features from.
        """
        if self.feature_extractor is None:
            logger.error("Feature extractor not set. Cannot initialize FDINet defense.")
            return
        
        logger.info(f"Initializing {self.defense_name} with training data...")
        
        # Group training data by class
        class_data = defaultdict(list)
        for data, label in zip(training_data, training_labels):
            class_data[label].append(data)
        
        # Select anchor samples for each class
        for class_label, samples in class_data.items():
            # Select high-confidence samples (here we just take the first K samples)
            # In a real implementation, you would select based on prediction confidence
            selected_samples = samples[:self.num_anchor_samples_per_class]
            
            # Extract features for anchor samples
            anchor_features = []
            for sample in selected_samples:
                sample_tensor = self.resource_manager.to_device(sample)
                features = self.feature_extractor(sample_tensor)
                anchor_features.append((sample_tensor, features))
            
            self.anchor_samples[class_label] = anchor_features
        
        self.is_initialized = True
        logger.info(f"{self.defense_name} initialized with anchor samples for {len(self.anchor_samples)} classes")
    
    def calculate_fdi(self, input_data: torch.Tensor, predicted_class: int) -> List[float]:
        """
        Calculates the Feature Distortion Index (FDI) for the input data.
        
        FDI is defined as the L2-norm of the difference between the feature vectors
        of the input data and the anchor samples of the predicted class.
        
        Args:
            input_data: The input tensor for the query.
            predicted_class: The predicted class for the input data.
            
        Returns:
            List of FDI values for each layer.
        """
        if not self.is_initialized:
            logger.warning("FDINet defense not initialized. Cannot calculate FDI.")
            return [0.0]
        
        if predicted_class not in self.anchor_samples:
            logger.warning(f"No anchor samples for class {predicted_class}. Cannot calculate FDI.")
            return [0.0]
        
        # Extract features for the input data
        input_features = self.feature_extractor(input_data)
        
        # Calculate FDI for each layer
        fdi_values = []
        
        # Use specified layers or all layers
        layers = self.layer_indices if self.layer_indices else list(input_features.keys())
        
        for layer_idx in layers:
            if layer_idx not in input_features:
                continue
                
            layer_fdi = []
            
            # Calculate FDI against each anchor sample
            for _, anchor_features in self.anchor_samples[predicted_class]:
                if layer_idx not in anchor_features:
                    continue
                    
                # Calculate L2 norm of the difference
                diff = input_features[layer_idx] - anchor_features[layer_idx]
                l2_norm = torch.norm(diff, p=2).item()
                layer_fdi.append(l2_norm)
            
            # Take the minimum FDI (closest anchor sample)
            if layer_fdi:
                fdi_values.append(min(layer_fdi))
            else:
                fdi_values.append(0.0)
        
        return fdi_values
    
    def train_classifier(self, positive_samples: List[List[float]], negative_samples: List[List[float]]):
        """
        Trains the binary classifier using positive and negative FDI vectors.
        
        Args:
            positive_samples: List of FDI vectors from benign queries.
            negative_samples: List of FDI vectors from malicious queries.
        """
        # In a real implementation, you would train a more sophisticated classifier
        # Here we use a simple threshold-based approach for demonstration
        
        # Store samples for training
        self.positive_samples = positive_samples
        self.negative_samples = negative_samples
        
        # For simplicity, we'll use a cross-entropy minimization approach
        # In a real implementation, you would use a proper ML classifier
        
        # This is a placeholder for the classifier
        # In the paper, they use cross-entropy minimization
        self.classifier = {
            'positive_mean': np.mean(positive_samples, axis=0) if positive_samples else np.array([]),
            'negative_mean': np.mean(negative_samples, axis=0) if negative_samples else np.array([]),
            'is_trained': True
        }
        
        logger.info(f"Trained classifier with {len(positive_samples)} positive and {len(negative_samples)} negative samples")
    
    def predict_with_classifier(self, fdi_vector: List[float]) -> float:
        """
        Predicts whether the query is malicious using the trained classifier.
        
        Args:
            fdi_vector: FDI vector for the query.
            
        Returns:
            Score between 0 and 1, where higher values indicate higher likelihood of being malicious.
        """
        if not self.classifier or not self.classifier.get('is_trained', False):
            logger.warning("Classifier not trained. Cannot predict.")
            return 0.0
        
        # Convert to numpy array
        fdi_vector_np = np.array(fdi_vector)
        
        # Calculate distance to positive and negative means
        pos_dist = np.linalg.norm(fdi_vector_np - self.classifier['positive_mean']) if len(self.classifier['positive_mean']) > 0 else float('inf')
        neg_dist = np.linalg.norm(fdi_vector_np - self.classifier['negative_mean']) if len(self.classifier['negative_mean']) > 0 else float('inf')
        
        # Calculate score (closer to negative means higher score)
        if pos_dist + neg_dist > 0:
            score = neg_dist / (pos_dist + neg_dist)
        else:
            score = 0.5
        
        return score
    
    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> bool:
        """
        Detects if a query is part of an attack based on its FDI.
        
        Args:
            input_data: The input tensor for the query.
            predicted_class: The integer class label predicted by the target model.
            features: Features extracted for the query.
            
        Returns:
            True if the query is classified as part of an attack, False otherwise.
        """
        if not self.is_initialized:
            logger.warning("FDINet defense not initialized. Cannot detect attack.")
            return False
        
        # Calculate FDI for the query
        fdi_vector = self.calculate_fdi(input_data, predicted_class)
        
        # Store FDI for analysis
        if len(self.fdi_history) >= self.max_fdi_history:
            self.fdi_history.pop(0)
        self.fdi_history.append((fdi_vector, predicted_class))
        
        # If classifier is not trained, we can't detect attacks
        if not self.classifier or not self.classifier.get('is_trained', False):
            return False
        
        # Predict with classifier
        score = self.predict_with_classifier(fdi_vector)
        
        # Detect attack if score exceeds threshold
        is_attack = score >= self.detection_threshold
        
        return is_attack
    
    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """
        Extracts features relevant to FDINet for a given query.
        
        Args:
            input_data: The input tensor for the query.
            predicted_class: The integer class label predicted by the target model.
            
        Returns:
            Dictionary of features or None.
        """
        if not self.is_initialized:
            return {'fdinet_initialized': False}
        
        # Calculate FDI for the query
        fdi_vector = self.calculate_fdi(input_data, predicted_class)
        
        # Calculate detection score if classifier is trained
        score = 0.0
        if self.classifier and self.classifier.get('is_trained', False):
            score = self.predict_with_classifier(fdi_vector)
        
        features = {
            'fdinet_initialized': True,
            'fdinet_fdi_vector': fdi_vector,
            'fdinet_detection_score': score,
            'fdinet_predicted_class': predicted_class
        }
        
        return features
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Returns internal statistics of the FDINet defense mechanism.
        
        Returns:
            Dictionary containing internal statistics.
        """
        stats = super().get_stats()
        
        stats.update({
            'fdinet_initialized': self.is_initialized,
            'fdinet_num_anchor_samples_per_class': self.num_anchor_samples_per_class,
            'fdinet_detection_threshold': self.detection_threshold,
            'fdinet_num_classes_with_anchors': len(self.anchor_samples),
            'fdinet_classifier_trained': self.classifier is not None and self.classifier.get('is_trained', False),
            'fdinet_num_positive_samples': len(self.positive_samples),
            'fdinet_num_negative_samples': len(self.negative_samples),
            'fdinet_fdi_history_size': len(self.fdi_history)
        })
        
        return stats
    
    def reset(self) -> None:
        """
        Resets the internal state of the FDINet defense.
        """
        super().reset()
        
        # Keep anchor samples but reset other state
        self.positive_samples = []
        self.negative_samples = []
        self.classifier = None
        self.fdi_history = []
        
        logger.info(f"{self.defense_name} state has been reset (anchor samples preserved)")
    
    def full_reset(self) -> None:
        """
        Fully resets the internal state of the FDINet defense, including anchor samples.
        """
        super().reset()
        
        self.anchor_samples = {}
        self.positive_samples = []
        self.negative_samples = []
        self.classifier = None
        self.fdi_history = []
        self.is_initialized = False
        
        logger.info(f"{self.defense_name} state has been fully reset (including anchor samples)")
