import logging
import os
import time
from typing import Optional, Dict, Any, List, Tuple
import glob

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from defenses.base_defense import BaseDefense
from core.registry import defense_registry

logger = logging.getLogger(__name__)


@defense_registry.register('tensor_with_feature_defense')
class TensorWithFeatureDefense(BaseDefense):
    """
    Advanced tensor-based defense using RandomForest model trained on both tensor data and stateless features.

    This defense combines flattened tensor data with computed stateless features to detect model stealing attacks.
    It loads the saved RandomForest model that was trained on the combined feature set (tensor + stateless)
    and applies it to incoming queries.
    
    The stateless features include:
    - predicted_class: The predicted class for the query
    - top1_prob: Probability of the top-1 prediction
    - top1_class: Class of the top-1 prediction
    - top2_prob: Probability of the top-2 prediction  
    - margin: Difference between top-1 and top-2 probabilities
    - entropy: Entropy of the prediction distribution
    - energy: Energy (negative log sum of exponentials) of the prediction
    """

    def __init__(
        self,
        device: Optional[str] = None,
        model_path: str = 'rf_tensor_stateless_attack_detection_model.joblib',
        detection_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)
        
        self.model_path = model_path
        self.rf_model = None
        self.tensor_shape = None
        self.expected_tensor_size = None
        self.expected_total_features = None
        
        # Define the exact order of stateless features as used during training
        self.stateless_features = ['predicted_class', 'top1_prob', 'top1_class', 'top2_prob', 'margin', 'entropy', 'energy']
        
        # Load the combined RF model
        self._load_combined_model()
        
        if self.rf_model is not None:
            logger.info(f"TensorWithFeatureDefense: Successfully loaded combined RF model from {model_path}")
            logger.info(f"TensorWithFeatureDefense: Using stateless features: {self.stateless_features}")
        else:
            logger.warning(f"TensorWithFeatureDefense: Failed to load combined RF model from {model_path}")

    def _load_combined_model(self) -> None:
        """Load the RandomForest model trained on tensor data + stateless features."""
        if not os.path.exists(self.model_path):
            logger.error(f"TensorWithFeatureDefense: Model file not found: {self.model_path}")
            return
        
        try:
            import joblib
            self.rf_model = joblib.load(self.model_path)
            
            # If the model was saved with additional metadata, extract it
            if isinstance(self.rf_model, dict):
                model_data = self.rf_model
                self.rf_model = model_data.get('model')
                self.tensor_shape = model_data.get('tensor_shape')
                self.expected_tensor_size = model_data.get('tensor_size')
                self.expected_total_features = model_data.get('total_features')
                
                logger.info(f"TensorWithFeatureDefense: Loaded model with metadata")
                logger.info(f"  - tensor_shape: {self.tensor_shape}")
                logger.info(f"  - tensor_size: {self.expected_tensor_size}")
                logger.info(f"  - total_features: {self.expected_total_features}")
            
            # Verify model is valid
            if self.rf_model is None or not hasattr(self.rf_model, 'predict_proba'):
                logger.error(f"TensorWithFeatureDefense: Invalid model in {self.model_path}")
                self.rf_model = None
                return
            
            # Get expected feature count from model
            if hasattr(self.rf_model, 'n_features_in_'):
                self.expected_total_features = self.rf_model.n_features_in_
                # Assuming tensor features + stateless features
                self.expected_tensor_size = self.expected_total_features - len(self.stateless_features)
                logger.info(f"TensorWithFeatureDefense: Model expects {self.expected_total_features} features")
                logger.info(f"  - Tensor features: {self.expected_tensor_size}")
                logger.info(f"  - Stateless features: {len(self.stateless_features)}")
                
            logger.debug(f"TensorWithFeatureDefense: Combined model loaded successfully")
            
        except ImportError:
            logger.error("TensorWithFeatureDefense: joblib not available, cannot load model")
        except Exception as e:
            logger.error(f"TensorWithFeatureDefense: Error loading combined model: {e}")
            self.rf_model = None

    def _prepare_tensor_features(self, input_data: torch.Tensor) -> Optional[np.ndarray]:
        """
        Prepare tensor features by flattening the input tensor.
        
        Args:
            input_data: Input tensor to process
            
        Returns:
            Flattened numpy array of tensor features, or None if processing fails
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
                if self.expected_tensor_size is None:
                    self.expected_tensor_size = flattened.shape[0]
                logger.debug(f"TensorWithFeatureDefense: Set expected tensor shape: {self.tensor_shape}, size: {self.expected_tensor_size}")
            
            # Validate tensor size consistency
            elif self.expected_tensor_size is not None and flattened.shape[0] != self.expected_tensor_size:
                logger.warning(f"TensorWithFeatureDefense: Tensor size mismatch. Expected {self.expected_tensor_size}, got {flattened.shape[0]}")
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
            
            return flattened
            
        except Exception as e:
            logger.error(f"TensorWithFeatureDefense: Error preparing tensor features: {e}")
            return None

    def _compute_stateless_features(self, input_data: torch.Tensor, predicted_class: int, model_output: Optional[torch.Tensor] = None) -> Optional[np.ndarray]:
        """
        Compute stateless features from the input data and model predictions.
        
        Args:
            input_data: Input tensor for the query
            predicted_class: Predicted class label
            model_output: Raw model output logits/probabilities (if available)
            
        Returns:
            Array of stateless features in the expected order, or None if computation fails
        """
        try:
            # If we don't have model output, we need to estimate it
            # For now, we'll create dummy probabilities based on predicted_class
            if model_output is None:
                # Create a dummy probability distribution with high confidence for predicted class
                num_classes = 10  # Assuming MNIST (10 classes), could be made configurable
                probs = torch.zeros(num_classes)
                probs[predicted_class] = 0.9
                # Distribute remaining probability among other classes
                remaining_prob = 0.1 / (num_classes - 1)
                for i in range(num_classes):
                    if i != predicted_class:
                        probs[i] = remaining_prob
                logits = torch.log(probs + 1e-8)  # Convert to logits
            else:
                # Use provided model output
                if model_output.dim() == 1:
                    logits = model_output
                else:
                    logits = model_output[0]  # Take first sample if batch
            
            # Convert to probabilities
            probs = F.softmax(logits, dim=0)
            
            # Sort probabilities to get top-k
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            
            # Extract features in the exact order used during training
            features = []
            
            # 1. predicted_class
            features.append(float(predicted_class))
            
            # 2. top1_prob
            top1_prob = float(sorted_probs[0])
            features.append(top1_prob)
            
            # 3. top1_class
            top1_class = int(sorted_indices[0])
            features.append(float(top1_class))
            
            # 4. top2_prob
            top2_prob = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
            features.append(top2_prob)
            
            # 5. margin (difference between top-1 and top-2)
            margin = top1_prob - top2_prob
            features.append(margin)
            
            # 6. entropy
            # H = -sum(p * log(p))
            entropy = -torch.sum(probs * torch.log(probs + 1e-8)).item()
            features.append(entropy)
            
            # 7. energy (negative log sum of exponentials)
            # Energy = -log(sum(exp(logits)))
            energy = -torch.logsumexp(logits, dim=0).item()
            features.append(energy)
            
            # Convert to numpy array with consistent data type
            feature_array = np.array(features, dtype=np.float32)
            
            # Handle any NaN values
            feature_array = np.nan_to_num(feature_array, nan=0.0, posinf=10.0, neginf=-10.0)
            
            logger.debug(f"TensorWithFeatureDefense: Computed stateless features: {dict(zip(self.stateless_features, feature_array))}")
            
            return feature_array
            
        except Exception as e:
            logger.error(f"TensorWithFeatureDefense: Error computing stateless features: {e}")
            return None

    def _prepare_combined_features(self, input_data: torch.Tensor, predicted_class: int, model_output: Optional[torch.Tensor] = None) -> Optional[np.ndarray]:
        """
        Prepare the combined feature vector (tensor + stateless features) for the RF model.
        
        Args:
            input_data: Input tensor for the query
            predicted_class: Predicted class label
            model_output: Raw model output logits/probabilities (if available)
            
        Returns:
            Combined feature vector ready for RF model, or None if preparation fails
        """
        try:
            # Get tensor features
            tensor_features = self._prepare_tensor_features(input_data)
            if tensor_features is None:
                return None
            
            # Get stateless features
            stateless_features = self._compute_stateless_features(input_data, predicted_class, model_output)
            if stateless_features is None:
                return None
            
            # Combine features: tensor features first, then stateless features
            combined_features = np.concatenate([tensor_features, stateless_features])
            
            # Validate total feature count
            if self.expected_total_features is not None and len(combined_features) != self.expected_total_features:
                logger.warning(f"TensorWithFeatureDefense: Feature count mismatch. Expected {self.expected_total_features}, got {len(combined_features)}")
                # Resize if necessary
                if len(combined_features) < self.expected_total_features:
                    # Pad with zeros
                    padded = np.zeros(self.expected_total_features, dtype=np.float32)
                    padded[:len(combined_features)] = combined_features
                    combined_features = padded
                else:
                    # Truncate
                    combined_features = combined_features[:self.expected_total_features]
            
            # Reshape for sklearn (1, n_features)
            feature_vector = combined_features.reshape(1, -1)
            
            logger.debug(f"TensorWithFeatureDefense: Combined feature vector shape: {feature_vector.shape}")
            
            return feature_vector
            
        except Exception as e:
            logger.error(f"TensorWithFeatureDefense: Error preparing combined features: {e}")
            return None

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """Extract features for the current query (for logging/analysis)."""
        features = {
            'predicted_class': predicted_class,
            'tensor_norm': torch.norm(input_data).item(),
            'tensor_shape': list(input_data.shape),
            'tensor_mean': torch.mean(input_data).item(),
            'tensor_std': torch.std(input_data).item(),
            'tensor_min': torch.min(input_data).item(),
            'tensor_max': torch.max(input_data).item()
        }
        
        # Add computed stateless features
        try:
            stateless_vals = self._compute_stateless_features(input_data, predicted_class)
            if stateless_vals is not None:
                for i, feat_name in enumerate(self.stateless_features):
                    features[f'stateless_{feat_name}'] = float(stateless_vals[i])
        except Exception as e:
            logger.debug(f"TensorWithFeatureDefense: Could not compute stateless features for logging: {e}")
        
        return features

    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        """Get combined feature vector from tensor data and stateless features for the RF model."""
        return self._prepare_combined_features(input_data, predicted_class)

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        """
        Detect attack using the combined RandomForest model (tensor + stateless features).
        
        Args:
            input_data: Input tensor for the query
            predicted_class: Predicted class label
            features: Additional features (not used directly, computed from inputs)
            
        Returns:
            Detection score (probability of attack)
        """
        if self.rf_model is None:
            logger.warning("TensorWithFeatureDefense: No model available for detection")
            return 0.0
        
        # Prepare combined features
        combined_features = self._prepare_combined_features(input_data, predicted_class)
        
        if combined_features is None:
            logger.warning("TensorWithFeatureDefense: Failed to prepare combined features")
            return 0.0
        
        try:
            # Get probability predictions
            probabilities = self.rf_model.predict_proba(combined_features)
            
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
            
            logger.debug(f"TensorWithFeatureDefense: Attack probability: {attack_prob:.3f}")
            
            return attack_prob
            
        except Exception as e:
            logger.error(f"TensorWithFeatureDefense: Error during attack detection: {e}")
            return 0.0

    def reset(self) -> None:
        """Reset defense state."""
        super().reset()
        logger.info("TensorWithFeatureDefense state reset")

    def get_info(self) -> Dict[str, Any]:
        """Get information about the defense."""
        info = {
            'defense_type': 'tensor_with_features_rf',
            'model_loaded': self.rf_model is not None,
            'model_path': self.model_path,
            'expected_tensor_shape': self.tensor_shape,
            'expected_tensor_size': self.expected_tensor_size,
            'expected_total_features': self.expected_total_features,
            'stateless_features': self.stateless_features,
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
                logger.debug(f"TensorWithFeatureDefense: Could not extract model info: {e}")
        
        return info

    def get_stats(self) -> Dict[str, Any]:
        """Get detection statistics including combined feature metrics."""
        stats = super().get_stats()
        
        # Add combined feature statistics
        stats.update({
            'model_info': self.get_info(),
            'total_combined_queries': self.total_queries,
            'feature_breakdown': {
                'tensor_features': self.expected_tensor_size,
                'stateless_features': len(self.stateless_features),
                'total_features': self.expected_total_features
            }
        })
        
        # Add feature statistics if available from query history
        if self.store_history and self.query_history:
            tensor_norms = []
            tensor_means = []
            stateless_entropies = []
            stateless_margins = []
            
            for query in self.query_history:
                if 'features' in query and query['features']:
                    features = query['features']
                    if 'tensor_norm' in features:
                        tensor_norms.append(features['tensor_norm'])
                    if 'tensor_mean' in features:
                        tensor_means.append(features['tensor_mean'])
                    if 'stateless_entropy' in features:
                        stateless_entropies.append(features['stateless_entropy'])
                    if 'stateless_margin' in features:
                        stateless_margins.append(features['stateless_margin'])
            
            if tensor_norms:
                stats['feature_statistics'] = {
                    'tensor_norm_mean': np.mean(tensor_norms),
                    'tensor_norm_std': np.std(tensor_norms),
                    'tensor_mean_avg': np.mean(tensor_means) if tensor_means else 0,
                    'stateless_entropy_avg': np.mean(stateless_entropies) if stateless_entropies else 0,
                    'stateless_margin_avg': np.mean(stateless_margins) if stateless_margins else 0
                }
        
        return stats
