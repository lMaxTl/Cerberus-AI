import logging
import os
import time
from typing import Optional, Dict, Any, List, Tuple
import glob

import numpy as np
import pandas as pd
import torch

from defenses.base_defense import BaseDefense
from core.registry import defense_registry

logger = logging.getLogger(__name__)


@defense_registry.register('tensor_defense')
class TensorDefense(BaseDefense):
    """
    Tensor-based defense using RandomForest model trained on flattened tensor data.

    This defense loads the saved RandomForest model that was trained on tensor data
    and applies it to incoming query tensors to detect model stealing attacks.
    
    The defense flattens input tensors and applies the pre-trained RF model to
    classify queries as benign or attack based on the tensor features.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        model_path: str = 'rf_tensor_attack_detection_model.joblib',
        detection_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)
        
        self.model_path = model_path
        self.rf_model = None
        self.tensor_shape = None
        self.expected_tensor_size = None
        
        # Load the tensor RF model
        self._load_tensor_model()
        
        if self.rf_model is not None:
            logger.info(f"TensorDefense: Successfully loaded tensor RF model from {model_path}")
        else:
            logger.warning(f"TensorDefense: Failed to load tensor RF model from {model_path}")

    def _load_tensor_model(self) -> None:
        """Load the RandomForest model trained on tensor data."""
        if not os.path.exists(self.model_path):
            logger.error(f"TensorDefense: Model file not found: {self.model_path}")
            return
        
        try:
            import joblib
            self.rf_model = joblib.load(self.model_path)
            
            # If the model was saved with additional metadata, extract it
            if isinstance(self.rf_model, dict):
                model_data = self.rf_model
                self.rf_model = model_data.get('model')
                self.tensor_shape = model_data.get('tensor_shape')
                self.expected_tensor_size = model_data.get('expected_tensor_size')
                
                logger.info(f"TensorDefense: Loaded model with metadata - tensor_shape: {self.tensor_shape}")
            
            # Verify model is valid
            if self.rf_model is None or not hasattr(self.rf_model, 'predict_proba'):
                logger.error(f"TensorDefense: Invalid model in {self.model_path}")
                self.rf_model = None
                return
                
            logger.debug(f"TensorDefense: Model loaded successfully")
            
        except ImportError:
            logger.error("TensorDefense: joblib not available, cannot load model")
        except Exception as e:
            logger.error(f"TensorDefense: Error loading tensor model: {e}")
            self.rf_model = None

    def _prepare_tensor_features(self, input_data: torch.Tensor) -> Optional[np.ndarray]:
        """
        Prepare tensor features for the RF model by flattening the input tensor.
        
        Args:
            input_data: Input tensor to process
            
        Returns:
            Flattened numpy array ready for RF model, or None if processing fails
        """
        try:
            # Move to CPU and convert to numpy
            tensor_np = input_data.detach().cpu().numpy()
            
            # Handle batch dimension - take first sample if batch
            if tensor_np.ndim > 3:  # Assuming max 3D for individual samples (C, H, W)
                tensor_np = tensor_np[0]
            
            # Flatten the tensor
            flattened = tensor_np.reshape(-1)
            
            # Store tensor info for validation
            if self.tensor_shape is None:
                self.tensor_shape = tensor_np.shape
                self.expected_tensor_size = flattened.shape[0]
                logger.debug(f"TensorDefense: Set expected tensor shape: {self.tensor_shape}, size: {self.expected_tensor_size}")
            
            # Validate tensor size consistency
            elif self.expected_tensor_size is not None and flattened.shape[0] != self.expected_tensor_size:
                logger.warning(f"TensorDefense: Tensor size mismatch. Expected {self.expected_tensor_size}, got {flattened.shape[0]}")
                # Resize/pad if necessary
                if flattened.shape[0] < self.expected_tensor_size:
                    # Pad with zeros
                    padded = np.zeros(self.expected_tensor_size)
                    padded[:flattened.shape[0]] = flattened
                    flattened = padded
                else:
                    # Truncate
                    flattened = flattened[:self.expected_tensor_size]
            
            # Ensure proper data type
            flattened = flattened.astype(np.float32)
            
            # Reshape for sklearn (1, n_features)
            feature_vector = flattened.reshape(1, -1)
            
            return feature_vector
            
        except Exception as e:
            logger.error(f"TensorDefense: Error preparing tensor features: {e}")
            return None

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """Extract features for the current query."""
        features = {
            'predicted_class': predicted_class,
            'tensor_norm': torch.norm(input_data).item(),
            'tensor_shape': list(input_data.shape),
            'tensor_mean': torch.mean(input_data).item(),
            'tensor_std': torch.std(input_data).item(),
            'tensor_min': torch.min(input_data).item(),
            'tensor_max': torch.max(input_data).item()
        }
        
        return features

    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        """Get feature vector from tensor data for the RF model."""
        return self._prepare_tensor_features(input_data)

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        """
        Detect attack using the tensor-trained RandomForest model.
        
        Args:
            input_data: Input tensor for the query
            predicted_class: Predicted class label
            features: Additional features (not used for tensor-based detection)
            
        Returns:
            Detection score (probability of attack)
        """
        if self.rf_model is None:
            logger.warning("TensorDefense: No model available for detection")
            return 0.0
        
        # Prepare tensor features
        tensor_features = self._prepare_tensor_features(input_data)
        
        if tensor_features is None:
            logger.warning("TensorDefense: Failed to prepare tensor features")
            return 0.0
        
        try:
            # Get probability predictions
            probabilities = self.rf_model.predict_proba(tensor_features)
            
            # Extract attack probability (class 1)
            if probabilities.shape[1] > 1:
                attack_prob = float(probabilities[0, 1])
            else:
                # Only one class predicted
                classes = self.rf_model.classes_
                if len(classes) > 0 and classes[0] == 1:
                    attack_prob = float(probabilities[0, 0])  # Attack class
                else:
                    attack_prob = 0.0  # Benign class
            
            logger.debug(f"TensorDefense: Attack probability: {attack_prob:.3f}")
            
            return attack_prob
            
        except Exception as e:
            logger.error(f"TensorDefense: Error during attack detection: {e}")
            return 0.0

    def reset(self) -> None:
        """Reset defense state."""
        super().reset()
        logger.info("TensorDefense state reset")

    def get_info(self) -> Dict[str, Any]:
        """Get information about the defense."""
        info = {
            'defense_type': 'tensor_rf',
            'model_loaded': self.rf_model is not None,
            'model_path': self.model_path,
            'expected_tensor_shape': self.tensor_shape,
            'expected_tensor_size': self.expected_tensor_size,
            'detection_threshold': self.detection_threshold
        }
        
        if self.rf_model is not None:
            try:
                info.update({
                    'model_type': type(self.rf_model).__name__,
                    'n_estimators': getattr(self.rf_model, 'n_estimators', 'Unknown'),
                    'n_features': getattr(self.rf_model, 'n_features_in_', 'Unknown'),
                    'classes': list(getattr(self.rf_model, 'classes_', []))
                })
            except Exception as e:
                logger.debug(f"TensorDefense: Could not extract model info: {e}")
        
        return info

    def get_stats(self) -> Dict[str, Any]:
        """Get detection statistics including tensor-specific metrics."""
        stats = super().get_stats()
        
        # Add tensor-specific statistics
        stats.update({
            'model_info': self.get_info(),
            'total_tensor_queries': self.total_queries
        })
        
        # Add feature statistics if available from query history
        if self.store_history and self.query_history:
            tensor_norms = []
            tensor_means = []
            tensor_stds = []
            
            for query in self.query_history:
                if 'features' in query and query['features']:
                    features = query['features']
                    if 'tensor_norm' in features:
                        tensor_norms.append(features['tensor_norm'])
                    if 'tensor_mean' in features:
                        tensor_means.append(features['tensor_mean'])
                    if 'tensor_std' in features:
                        tensor_stds.append(features['tensor_std'])
            
            if tensor_norms:
                stats['tensor_statistics'] = {
                    'norm_mean': np.mean(tensor_norms),
                    'norm_std': np.std(tensor_norms),
                    'norm_min': np.min(tensor_norms),
                    'norm_max': np.max(tensor_norms),
                    'mean_mean': np.mean(tensor_means) if tensor_means else 0,
                    'std_mean': np.mean(tensor_stds) if tensor_stds else 0
                }
        
        return stats