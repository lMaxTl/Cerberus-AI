import logging
import os
import time
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import torch

from defenses.base_defense import BaseDefense
from core.registry import defense_registry

logger = logging.getLogger(__name__)


@defense_registry.register('cluster_defense')
class ClusterDefense(BaseDefense):
    """
    RF-based model stealing detection using per-query features:
    - Output/logit features: predicted_class, top1_prob, top2_prob, margin, entropy, energy
    - Cluster/trajectory features computed online from recent flattened inputs:
      pca_x, pca_y, cluster_id, dist_to_centroid, second_dist, switch, switch_rate_w10

    The random-forest model is expected at notebooks/rf_full.joblib by default.

    Usage contract:
    - The caller should invoke `set_last_outputs(predictions, probabilities)` BEFORE `monitor_query`.
      The defense will consume these tensors to build output/logit features.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        rf_model_path: str = 'notebooks/rf_full.joblib',
        max_history: int = 5000,
        kmeans_k_max: int = 8,
        window_switch: int = 10,
        detection_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)

        # Load RF model
        self.rf_model = None
        self.rf_feature_names: List[str] = [
            'timestamp', 'predicted_class', 'top1_prob', 'top1_class', 'top2_prob',
            'margin', 'entropy', 'energy', 'pca_x', 'pca_y', 'cluster_id',
            'dist_to_centroid', 'second_dist', 'switch', 'switch_rate_w10'
        ]
        try:
            import joblib  # local import to avoid hard dependency if not used
            if os.path.exists(rf_model_path):
                self.rf_model = joblib.load(rf_model_path)
                logger.info(f"ClusterDefense: Loaded RF model from {rf_model_path}")
            else:
                logger.warning(f"ClusterDefense: RF model not found at {rf_model_path}. Detection will return 0.0 score.")
        except Exception as e:
            logger.error(f"ClusterDefense: Failed to load RF model from {rf_model_path}: {e}")
            self.rf_model = None

        # Rolling history of flattened inputs and last assigned cluster to compute switch features
        self.max_history = max_history
        self._flat_history: List[np.ndarray] = []
        self._cluster_assignments: List[int] = []
        self.kmeans_k_max = max(2, kmeans_k_max)
        self.window_switch = max(1, window_switch)

    # ----------------------- Feature Extraction -----------------------
    def _compute_output_features(self) -> Dict[str, Any]:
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
            logger.debug(f"ClusterDefense: output feature computation failed: {e}")
        return feats

    def _update_and_compute_cluster_features(self, flat_vec: np.ndarray) -> Dict[str, Any]:
        # Update rolling history
        try:
            self._flat_history.append(np.asarray(flat_vec, dtype=np.float32))
            if len(self._flat_history) > self.max_history:
                self._flat_history = self._flat_history[-self.max_history:]
                # also trim cluster assignments
                if len(self._cluster_assignments) > self.max_history:
                    self._cluster_assignments = self._cluster_assignments[-self.max_history:]
        except Exception:
            pass

        feats: Dict[str, Any] = {
            'pca_x': 0.0, 'pca_y': 0.0, 'cluster_id': 0,
            'dist_to_centroid': 0.0, 'second_dist': 0.0,
            'switch': 0, 'switch_rate_w10': 0.0,
        }

        # Need at least 2 points to compute PCA
        if len(self._flat_history) < 2:
            # tentative append cluster assignment
            self._cluster_assignments.append(0)
            return feats

        try:
            X = np.stack(self._flat_history, axis=0)  # [N, D]
            # Center
            mean_vec = np.mean(X, axis=0)
            Xc = X - mean_vec
            # PCA via SVD on all history
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            comps = Vt[:2].T if Vt.shape[0] >= 2 else Vt.T
            Z = Xc.dot(comps) if comps.shape[1] == 2 else np.pad(Xc.dot(comps), ((0,0),(0, 2 - comps.shape[1])), mode='constant')

            # Simple KMeans-like clustering on Z
            n = Z.shape[0]
            k = max(2, min(self.kmeans_k_max, n))
            rng = np.random.default_rng(0)
            init_idx = rng.choice(np.arange(n), size=k, replace=False)
            centroids = Z[init_idx].copy()
            for _ in range(5):  # few iters
                dists = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                assign = np.argmin(dists, axis=1)
                for j in range(k):
                    mj = assign == j
                    if np.any(mj):
                        centroids[j] = Z[mj].mean(axis=0)

            # Current point metrics = last row
            dists = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            nearest = np.argmin(dists, axis=1)
            min_dist = np.take_along_axis(dists, nearest[:, None], axis=1).squeeze(1)
            d_sorted = np.sort(dists, axis=1)
            second_dist = d_sorted[:, 1] if d_sorted.shape[1] > 1 else d_sorted[:, 0]

            i = n - 1
            feats['pca_x'] = float(Z[i, 0])
            feats['pca_y'] = float(Z[i, 1])
            feats['cluster_id'] = int(nearest[i])
            feats['dist_to_centroid'] = float(min_dist[i])
            feats['second_dist'] = float(second_dist[i])

            # Switch features
            last_assign = int(nearest[i])
            self._cluster_assignments.append(last_assign)
            if len(self._cluster_assignments) >= 2:
                feats['switch'] = int(self._cluster_assignments[-1] != self._cluster_assignments[-2])
            # window rate
            w = min(self.window_switch, len(self._cluster_assignments))
            if w > 1:
                window_switches = 0
                for t in range(1, w):
                    if self._cluster_assignments[-t] != self._cluster_assignments[-t-1]:
                        window_switches += 1
                feats['switch_rate_w10'] = float(window_switches / w)
            else:
                feats['switch_rate_w10'] = 0.0
        except Exception as e:
            logger.debug(f"ClusterDefense: cluster feature computation failed: {e}")
        return feats

    # ----------------------- Overrides -----------------------
    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        try:
            x_cpu = input_data.detach().cpu().numpy()
            flat = np.reshape(np.asarray(x_cpu, dtype=np.float32), (-1,))
        except Exception:
            flat = np.zeros((1,), dtype=np.float32)

        out_feats = self._compute_output_features()
        cluster_feats = self._update_and_compute_cluster_features(flat)
        feats = {**cluster_feats, **out_feats}
        feats['timestamp'] = float(time.time())
        feats['predicted_class'] = int(out_feats.get('predicted_class', predicted_class))
        return feats

    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        feats = self.get_query_features(input_data, predicted_class) or {}
        vec_values = [float(feats.get(name, 0.0)) for name in self.rf_feature_names]
        return np.asarray(vec_values, dtype=np.float32)

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        if self.rf_model is None:
            return 0.0
        try:
            x = self.get_query_feature_vector(input_data, predicted_class)
            if x is None:
                return 0.0
            # Prefer DataFrame with feature names to avoid sklearn warning
            score: float
            if x.shape[0] == len(self.rf_feature_names):
                try:
                    df = pd.DataFrame([x.tolist()], columns=self.rf_feature_names)
                    score = float(self.rf_model.predict_proba(df)[:, 1][0])
                except Exception:
                    score = float(self.rf_model.predict_proba(x.reshape(1, -1))[:, 1][0])
            else:
                score = float(self.rf_model.predict_proba(x.reshape(1, -1))[:, 1][0])
            return score
        except Exception as e:
            logger.debug(f"ClusterDefense: RF scoring failed: {e}")
            return 0.0

    def reset(self) -> None:
        super().reset()
        self._flat_history = []
        self._cluster_assignments = []
        # Clear last outputs stored in BaseDefense
        self._last_predictions = None
        self._last_probabilities = None
        logger.info(f"ClusterDefense state reset")
