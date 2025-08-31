import logging
import os
import time
from typing import Optional, Dict, Any, List, Tuple, cast

import numpy as np
import pandas as pd
import torch

from defenses.base_defense import BaseDefense
from core.registry import defense_registry


logger = logging.getLogger(__name__)


@defense_registry.register('cluster_group_defense')
class ClusterGroupDefense(BaseDefense):
    """
    Stacking-based cluster defense using per-group RandomForest base models and a meta RandomForest.

    Online per-query feature flow:
    1) Compute base features from current query:
       - Output/logit features derived from last outputs provided via set_last_outputs()
       - Input-based cluster/trajectory features computed online from a rolling history
         of flattened inputs (PCA(2D) via SVD + simple KMeans-like clustering + switch metrics)
    2) For each saved per-group RF model, align the base features to the model's expected
       feature columns, predict probability -> one score per group
    3) Stack the group scores in the exact order defined by the saved meta-column list,
       pass to the meta RF estimator, and use its output probability as detection score
    """

    def __init__(
        self,
        device: Optional[str] = None,
        rf_models_dir: str = 'rf_group_models',
        meta_estimator_path: Optional[str] = None,
        meta_columns_json_path: Optional[str] = None,
        max_history: int = 5000,
        kmeans_k_max: int = 8,
        window_switch: int = 10,
        detection_threshold: float = 0.5,
        **kwargs
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)

        # Paths
        self.rf_models_dir = rf_models_dir
        self.meta_estimator_path = meta_estimator_path or os.path.join(self.rf_models_dir, 'rf_ensemble_meta_estimator.joblib')
        self.meta_columns_json_path = meta_columns_json_path or os.path.join(self.rf_models_dir, 'rf_ensemble_meta_columns.json')

        # Rolling history for cluster/trajectory features
        self.max_history = max_history
        self.kmeans_k_max = max(2, kmeans_k_max)
        self.window_switch = max(1, window_switch)
        self._flat_history: List[np.ndarray] = []
        self._cluster_assignments: List[int] = []

        # Feature names we compute online (aligned with notebook training; timestamp excluded)
        self.base_feature_names: List[str] = [
            'predicted_class', 'top1_prob', 'top1_class', 'top2_prob',
            'margin', 'entropy', 'energy', 'pca_x', 'pca_y', 'cluster_id',
            'dist_to_centroid', 'second_dist', 'switch', 'switch_rate_w10'
        ]

        # Load per-group models
        self.group_models: Dict[str, Any] = {}
        self.group_feature_cols: Dict[str, List[str]] = {}
        self._load_group_models()

        # Load meta estimator and column order
        self.meta_estimator = None
        self.meta_score_columns: List[str] = []
        self._load_meta_estimator_and_columns()
        self._load_meta_threshold_if_available()

    # ----------------------- Model Loading -----------------------
    def _load_group_models(self) -> None:
        try:
            import joblib  # local import to avoid hard dependency unless used
        except Exception as e:
            logger.error(f"ClusterGroupDefense: joblib unavailable: {e}")
            return

        if not os.path.isdir(self.rf_models_dir):
            logger.warning(f"ClusterGroupDefense: rf_models_dir not found: {self.rf_models_dir}")
            return

        try:
            for fname in os.listdir(self.rf_models_dir):
                if not fname.startswith('rf_group_') or not fname.endswith('.joblib'):
                    continue
                path = os.path.join(self.rf_models_dir, fname)
                try:
                    obj = joblib.load(path)
                except Exception as e:
                    logger.warning(f"ClusterGroupDefense: failed loading {path}: {e}")
                    continue

                group_name = fname[len('rf_group_'):-len('.joblib')]
                model = obj
                cols: List[str] = []
                if isinstance(obj, dict):
                    model = obj.get('model', None)
                    cols = list(obj.get('feature_names') or obj.get('feature_names_', []))
                else:
                    # Try to infer feature names from estimator if present
                    cols = list(getattr(obj, 'feature_names_in_', []))

                if model is None:
                    logger.warning(f"ClusterGroupDefense: skipping {path} (no estimator found)")
                    continue

                self.group_models[group_name] = model
                self.group_feature_cols[group_name] = cols
            if not self.group_models:
                logger.warning(f"ClusterGroupDefense: no per-group models found in {self.rf_models_dir}")
        except Exception as e:
            logger.error(f"ClusterGroupDefense: error loading group models from {self.rf_models_dir}: {e}")

    def _load_meta_estimator_and_columns(self) -> None:
        try:
            import joblib, json
        except Exception as e:
            logger.error(f"ClusterGroupDefense: joblib/json unavailable: {e}")
            return

        # Load estimator
        if os.path.exists(self.meta_estimator_path):
            try:
                self.meta_estimator = joblib.load(self.meta_estimator_path)
                logger.info(f"ClusterGroupDefense: loaded meta estimator from {self.meta_estimator_path}")
            except Exception as e:
                logger.warning(f"ClusterGroupDefense: failed loading meta estimator {self.meta_estimator_path}: {e}")

        # Load score column order
        if os.path.exists(self.meta_columns_json_path):
            try:
                with open(self.meta_columns_json_path, 'r') as f:
                    data = json.load(f)
                cols = data.get('score_columns', [])
                if isinstance(cols, list):
                    self.meta_score_columns = list(cols)
            except Exception as e:
                logger.warning(f"ClusterGroupDefense: failed loading meta columns json {self.meta_columns_json_path}: {e}")

        # Fallback: try dict-style meta file if columns not loaded
        if not self.meta_score_columns:
            alt_meta_dict = os.path.join(self.rf_models_dir, 'rf_ensemble_meta.joblib')
            if os.path.exists(alt_meta_dict):
                try:
                    obj = joblib.load(alt_meta_dict)
                    cols = obj.get('score_columns', []) if isinstance(obj, dict) else []
                    if isinstance(cols, list) and cols:
                        self.meta_score_columns = list(cols)
                        logger.info(f"ClusterGroupDefense: loaded meta score column order from {alt_meta_dict}")
                except Exception:
                    pass

        if self.meta_estimator is None or not self.meta_score_columns:
            logger.warning("ClusterGroupDefense: meta estimator and/or score columns missing. Will fall back to OR logic.")

    def _load_meta_threshold_if_available(self) -> None:
        """Optionally load a suggested meta threshold produced by the notebook (Youden)."""
        try:
            import json
            thr_path = os.path.join(self.rf_models_dir, 'rf_ensemble_meta_threshold.json')
            if os.path.exists(thr_path):
                with open(thr_path, 'r') as f:
                    data = json.load(f)
                suggested = data.get('suggested_threshold')
                if isinstance(suggested, (int, float)):
                    # Only override default if user didn't pass a custom threshold (heuristic: still default 0.5)
                    if getattr(self, 'detection_threshold', 0.5) == 0.5:
                        self.detection_threshold = float(suggested)
                        logger.info(f"ClusterGroupDefense: using suggested meta threshold {self.detection_threshold:.3f} from {thr_path}")
        except Exception as e:
            logger.debug(f"ClusterGroupDefense: could not load suggested threshold: {e}")

    # ----------------------- Feature Extraction -----------------------
    def _compute_output_features(self) -> Dict[str, Any]:
        feats: Dict[str, Any] = {}
        try:
            pred = self._last_predictions
            probs = self._last_probabilities

            if pred is not None:
                if pred.dim() == 0 or (pred.dim() == 1 and pred.numel() == 1):
                    feats['predicted_class'] = int(pred.detach().cpu().item())
                elif pred.dim() == 2 and pred.size(0) == 1:
                    feats['predicted_class'] = int(torch.argmax(pred[0]).detach().cpu().item())

            p = None
            if probs is not None and probs.dim() == 2 and probs.size(0) == 1:
                p = probs[0].detach().cpu()
                p = torch.clamp(p, min=1e-12)
                p = p / p.sum()
            elif pred is not None and pred.dim() == 2 and pred.size(0) == 1:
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
            logger.debug(f"ClusterGroupDefense: output feature computation failed: {e}")
        return feats

    def _update_and_compute_cluster_features(self, flat_vec: np.ndarray) -> Dict[str, Any]:
        # Update rolling history
        try:
            self._flat_history.append(np.asarray(flat_vec, dtype=np.float32))
            if len(self._flat_history) > self.max_history:
                self._flat_history = self._flat_history[-self.max_history:]
                if len(self._cluster_assignments) > self.max_history:
                    self._cluster_assignments = self._cluster_assignments[-self.max_history:]
        except Exception:
            pass

        feats: Dict[str, Any] = {
            'pca_x': 0.0, 'pca_y': 0.0, 'cluster_id': 0,
            'dist_to_centroid': 0.0, 'second_dist': 0.0,
            'switch': 0, 'switch_rate_w10': 0.0,
        }

        if len(self._flat_history) < 2:
            self._cluster_assignments.append(0)
            return feats

        try:
            # Ensure float32 arrays and cast to Any for complex numpy indexing (to satisfy strict linters)
            X = np.asarray(np.stack(self._flat_history, axis=0), dtype=np.float32)
            mean_vec = np.mean(X, axis=0)  # type: ignore[arg-type]
            Xc = (X - mean_vec).astype(np.float32, copy=False)  # type: ignore[operator]
            Xc_any = cast(Any, Xc)
            U, S, Vt = np.linalg.svd(Xc_any, full_matrices=False)  # type: ignore[arg-type]
            Vt_any = cast(Any, Vt)
            comps = Vt_any[:2].T if Vt_any.shape[0] >= 2 else Vt_any.T  # type: ignore[index]
            comps_any = cast(Any, comps)
            Z = Xc_any.dot(comps_any) if comps_any.shape[1] == 2 else np.pad(Xc_any.dot(comps_any), ((0,0),(0, 2 - comps_any.shape[1])), mode='constant')  # type: ignore[index]
            Z_any = cast(Any, Z)

            n = int(Z_any.shape[0])  # type: ignore[index]
            k = max(2, min(self.kmeans_k_max, n))
            rng = np.random.default_rng(0)
            init_idx = rng.choice(np.arange(n), size=k, replace=False)
            centroids = Z_any[init_idx].copy()  # type: ignore[index]
            centroids_any = cast(Any, centroids)
            for _ in range(5):
                dists = ((Z_any[:, None, :] - centroids_any[None, :, :]) ** 2).sum(axis=2)  # type: ignore[index]
                assign = np.argmin(dists, axis=1)
                for j in range(k):
                    mj = assign == j
                    if np.any(mj):
                        centroids_any[j] = Z_any[mj].mean(axis=0)  # type: ignore[index]

            dists = ((Z_any[:, None, :] - centroids_any[None, :, :]) ** 2).sum(axis=2)  # type: ignore[index]
            nearest = np.argmin(dists, axis=1)
            min_dist = np.take_along_axis(dists, nearest[:, None], axis=1).squeeze(1)
            d_sorted = np.sort(dists, axis=1)
            second_dist = d_sorted[:, 1] if d_sorted.shape[1] > 1 else d_sorted[:, 0]  # type: ignore[index]

            i = n - 1
            feats['pca_x'] = float(Z_any[i, 0])  # type: ignore[index]
            feats['pca_y'] = float(Z_any[i, 1])  # type: ignore[index]
            feats['cluster_id'] = int(nearest[i])  # type: ignore[index]
            feats['dist_to_centroid'] = float(min_dist[i])  # type: ignore[index]
            feats['second_dist'] = float(second_dist[i])  # type: ignore[index]

            self._cluster_assignments.append(int(nearest[i]))  # type: ignore[index]
            if len(self._cluster_assignments) >= 2:
                feats['switch'] = int(self._cluster_assignments[-1] != self._cluster_assignments[-2])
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
            logger.debug(f"ClusterGroupDefense: cluster feature computation failed: {e}")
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
        feats['predicted_class'] = int(out_feats.get('predicted_class', predicted_class))
        return feats

    def get_query_feature_vector(self, input_data: torch.Tensor, predicted_class: int) -> Optional[np.ndarray]:
        feats = self.get_query_features(input_data, predicted_class) or {}
        vec_values = [float(feats.get(name, 0.0)) for name in self.base_feature_names]
        return np.asarray(vec_values, dtype=np.float32)

    def _score_group_models(self, base_features: Dict[str, Any]) -> Tuple[Dict[str, float], pd.DataFrame]:
        """Returns (per_group_scores, base_df_row)."""
        # Build a one-row DataFrame of base features 
        row = {k: base_features.get(k, 0.0) for k in self.base_feature_names}
        base_df_row = pd.DataFrame([row])

        per_group_scores: Dict[str, float] = {}
        if not self.group_models:
            return per_group_scores, base_df_row

        for grp, clf in self.group_models.items():
            cols = self.group_feature_cols.get(grp, [])
            if not cols:
                # If no column list, use current base feature order
                cols = list(base_df_row.columns)
            X_apply = base_df_row.reindex(columns=cols, fill_value=0)

            # Avoid sklearn warning: if estimator lacks feature_names_in_, pass numpy array
            use_dataframe = hasattr(clf, 'feature_names_in_') and getattr(clf, 'feature_names_in_', None) is not None
            try:
                if use_dataframe:
                    proba = float(clf.predict_proba(X_apply)[:, 1][0])
                else:
                    proba = float(clf.predict_proba(X_apply.to_numpy())[:, 1][0])
            except Exception:
                try:
                    # Final fallback: numpy
                    proba = float(clf.predict_proba(X_apply.to_numpy())[:, 1][0])
                except Exception as e:
                    logger.debug(f"ClusterGroupDefense: group '{grp}' scoring failed: {e}")
                    proba = 0.0
            per_group_scores[f'proba_grp_{grp}'] = proba

        return per_group_scores, base_df_row

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        # Compute/merge features if not provided
        feats = features or (self.get_query_features(input_data, predicted_class) or {})
        per_group_scores, _ = self._score_group_models(feats)

        # If meta estimator available, assemble vector in saved order
        if self.meta_estimator is not None and self.meta_score_columns:
            try:
                meta_row = pd.DataFrame([[per_group_scores.get(c, 0.0) for c in self.meta_score_columns]], columns=self.meta_score_columns)
                use_dataframe_meta = hasattr(self.meta_estimator, 'feature_names_in_') and getattr(self.meta_estimator, 'feature_names_in_', None) is not None
                if use_dataframe_meta:
                    score = float(self.meta_estimator.predict_proba(meta_row)[:, 1][0])
                else:
                    score = float(self.meta_estimator.predict_proba(meta_row.to_numpy())[:, 1][0])
                # Optionally store into features for history/visualization
                feats.update(per_group_scores)
                feats['meta_score'] = score
                return score
            except Exception as e:
                logger.debug(f"ClusterGroupDefense: meta scoring failed, fallback to OR: {e}")

        # Fallback: OR logic (max score across groups)
        score = max(per_group_scores.values()) if per_group_scores else 0.0
        feats.update(per_group_scores)
        feats['meta_score'] = score
        return score

    def reset(self) -> None:
        super().reset()
        self._flat_history = []
        self._cluster_assignments = []
        logger.info("ClusterGroupDefense state reset")


