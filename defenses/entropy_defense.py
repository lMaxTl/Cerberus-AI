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


@defense_registry.register('entropy_defense')
class EntropyDefense(BaseDefense):
    """
    Entropy-based ensemble defense using per-group RandomForest models.

    This defense loads all saved group models from the rf_group_models directory
    and applies OR-logic: if ANY model predicts an attack with probability >= threshold,
    the query is classified as an attack.
    
    Uses only stateless output features:
    - predicted_class, top1_prob, top1_class, top2_prob, margin, entropy, energy
    
    The defense automatically loads all rf_group_*.joblib files and applies them
    to incoming queries using the OR detection strategy.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        rf_models_dir: str = 'rf_group_models',
        detection_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)
        
        self.rf_models_dir = rf_models_dir
        self.group_models: Dict[str, Dict[str, Any]] = {}
        self.expected_features = [
            'predicted_class', 'top1_prob', 'top1_class', 
            'top2_prob', 'margin', 'entropy', 'energy'
        ]
        
        # Load all group models
        self._load_group_models()
        
        logger.info(f"EntropyDefense: Loaded {len(self.group_models)} group models")

    def _load_group_models(self) -> None:
        """Load all rf_group_*.joblib models from the models directory."""
        if not os.path.exists(self.rf_models_dir):
            logger.warning(f"EntropyDefense: Models directory not found: {self.rf_models_dir}")
            return
        
        try:
            import joblib
            model_files = glob.glob(os.path.join(self.rf_models_dir, 'rf_group_*.joblib'))
            
            for model_file in model_files:
                try:
                    model_data = joblib.load(model_file)
                    model_name = os.path.basename(model_file).replace('.joblib', '')
                    
                    # Extract model info
                    model_info = {
                        'model': model_data.get('model'),
                        'feature_names': model_data.get('feature_names', []),
                        'attack_type': model_data.get('attack_type', 'Unknown'),
                        'test_experiment': model_data.get('test_experiment', ''),
                    }
                    
                    if model_info['model'] is not None:
                        self.group_models[model_name] = model_info
                        logger.debug(f"EntropyDefense: Loaded model {model_name} for {model_info['attack_type']}")
                    else:
                        logger.warning(f"EntropyDefense: No model found in {model_file}")
                        
                except Exception as e:
                    logger.error(f"EntropyDefense: Failed to load {model_file}: {e}")
                    
        except ImportError:
            logger.error("EntropyDefense: joblib not available, cannot load models")
        except Exception as e:
            logger.error(f"EntropyDefense: Error loading group models: {e}")

    def _compute_output_features(self) -> Dict[str, Any]:
        """Compute output/prediction features from last predictions and probabilities."""
        feats: Dict[str, Any] = {}
        
        try:
            pred = self._last_predictions
            probs = self._last_probabilities

            # predicted_class from logits or label
            if pred is not None:
                if pred.dim() == 0 or (pred.dim() == 1 and pred.numel() == 1):
                    feats['predicted_class'] = int(pred.detach().cpu().item())
                elif pred.dim() == 2 and pred.size(0) == 1:
                    feats['predicted_class'] = int(torch.argmax(pred[0]).detach().cpu().item())

            # derive probability vector p
            p = None
            if probs is not None and probs.dim() == 2 and probs.size(0) == 1:
                p = probs[0].detach().cpu()
                p = torch.clamp(p, min=1e-12)
                p = p / p.sum()
            elif pred is not None and pred.dim() == 2 and pred.size(0) == 1:
                # fallback softmax from logits
                p = torch.softmax(pred[0].detach().cpu(), dim=0)
                p = torch.clamp(p, min=1e-12)
                p = p / p.sum()

            if p is not None:
                topk = torch.topk(p, k=min(2, p.numel()))
                feats['top1_prob'] = float(topk.values[0].item())
                feats['top1_class'] = int(topk.indices[0].item())
                
                if topk.values.numel() > 1:
                    feats['top2_prob'] = float(topk.values[1].item())
                    feats['margin'] = float((topk.values[0] - topk.values[1]).item())
                else:
                    feats['top2_prob'] = 0.0
                    feats['margin'] = float(topk.values[0].item())
                    
                feats['entropy'] = float(-(p * torch.log(p)).sum().item())
                feats['energy'] = float(-torch.logsumexp(torch.log(p), dim=0).item())
                
        except Exception as e:
            logger.debug(f"EntropyDefense: output feature computation failed: {e}")
            
        return feats

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """Extract features for the current query."""
        out_feats = self._compute_output_features()
        
        # Ensure predicted_class is set
        if 'predicted_class' not in out_feats:
            out_feats['predicted_class'] = predicted_class
            
        return out_feats

    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        """Get feature vector aligned with expected features."""
        feats = self.get_query_features(input_data, predicted_class) or {}
        vec_values = [float(feats.get(name, 0.0)) for name in self.expected_features]
        return np.asarray(vec_values, dtype=np.float32)

    def _apply_group_models(self, features: Dict[str, Any]) -> List[float]:
        """Apply all group models to get probability scores."""
        scores = []
        
        for model_name, model_info in self.group_models.items():
            try:
                model = model_info['model']
                model_features = model_info['feature_names']
                
                # Prepare feature vector for this model
                # Create DataFrame with proper feature names to match training format
                feature_data = {}
                for feat_name in model_features:
                    feature_data[feat_name] = [float(features.get(feat_name, 0.0))]
                
                X = pd.DataFrame(feature_data)
                
                # Get probability of attack class (class 1)
                try:
                    proba = model.predict_proba(X)
                    if proba.shape[1] > 1:
                        score = float(proba[0, 1])  # Probability of class 1 (attack)
                    else:
                        # Only one class predicted
                        classes = model.classes_
                        if len(classes) > 0 and classes[0] == 1:
                            score = float(proba[0, 0])  # Attack class
                        else:
                            score = 0.0  # Benign class
                    
                    scores.append(score)
                    logger.debug(f"EntropyDefense: {model_name} score: {score:.3f}")
                    
                except Exception as e:
                    logger.debug(f"EntropyDefense: Error applying {model_name}: {e}")
                    scores.append(0.0)
                    
            except Exception as e:
                logger.debug(f"EntropyDefense: Error processing {model_name}: {e}")
                scores.append(0.0)
        
        return scores

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        """
        Detect attack using OR-logic across all group models.
        
        Returns 1.0 if ANY model predicts attack with prob >= threshold, else 0.0.
        For compatibility with scoring systems, we return the max probability.
        """
        if len(self.group_models) == 0:
            logger.warning("EntropyDefense: No group models available for detection")
            return 0.0
            
        if features is None:
            features = self.get_query_features(input_data, predicted_class) or {}
        
        # Get scores from all models
        scores = self._apply_group_models(features)
        
        if not scores:
            return 0.0
        
        # OR-logic: if ANY score >= threshold, classify as attack
        max_score = max(scores)
        any_attack = any(score >= self.detection_threshold for score in scores)
        
        logger.debug(f"EntropyDefense: Scores: {scores[:3]}{'...' if len(scores) > 3 else ''}, "
                    f"Max: {max_score:.3f}, OR-result: {any_attack}")
        
        # Return max score for compatibility with continuous scoring
        # OR-logic is implicit when comparing with threshold
        return max_score

    def reset(self) -> None:
        """Reset defense state."""
        super().reset()
        # Clear last outputs
        self._last_predictions = None
        self._last_probabilities = None
        logger.info("EntropyDefense state reset")

    def get_info(self) -> Dict[str, Any]:
        """Get information about loaded models."""
        info = super().get_info()
        info.update({
            'models_loaded': len(self.group_models),
            'models_dir': self.rf_models_dir,
            'expected_features': self.expected_features,
            'detection_strategy': 'OR_ensemble'
        })
        
        if self.group_models:
            model_info = {}
            for model_name, model_data in self.group_models.items():
                model_info[model_name] = {
                    'attack_type': model_data.get('attack_type', 'Unknown'),
                    'feature_count': len(model_data.get('feature_names', []))
                }
            info['loaded_models'] = model_info
            
        return info