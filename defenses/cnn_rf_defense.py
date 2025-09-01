import logging
import os
from typing import Optional, Dict, Any, List, Tuple, cast

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from defenses.base_defense import BaseDefense
from core.registry import defense_registry


logger = logging.getLogger(__name__)


class _SmallConv1D(nn.Module):
    """Matches the CNN architecture used in the notebook for PCA time-series embeddings."""

    def __init__(self, in_ch: int = 2, hidden_ch: int = 32, emb_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, hidden_ch, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(hidden_ch)
        self.conv2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(hidden_ch)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.emb = nn.Linear(hidden_ch, emb_dim)
        self.out = nn.Linear(emb_dim, 2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C=2, T)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)  # (B, hidden)
        e = self.emb(x)  # (B, emb_dim)
        logits = self.out(F.relu(e))  # (B, 2)
        return logits, e


@defense_registry.register('cnn_rf_defense')
class CNNRFDefense(BaseDefense):
    """
    Online defense that mirrors the notebook's CNN+RF pipeline:

    - Maintains a rolling history of flattened inputs to compute PCA-based features online
      (re-uses ClusterGroupDefense logic via BaseDefense hooks), from which we obtain
      per-query `pca_x`/`pca_y` values.
    - Builds a sliding window over the latest (pca_x, pca_y) pairs of length `window` and
      feeds it into a pretrained 1D-CNN to extract an embedding.
    - Concatenates this embedding with the classic numeric features used in the notebook
      and scores a saved RandomForest to get the attack probability.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        rf_model_path: Optional[str] = None,
        cnn_state_dict_path: Optional[str] = None,
        window: int = 32,
        max_history: int = 5000,
        detection_threshold: float = 0.5,
        **kwargs: Any,
    ):
        super().__init__(device=device or 'cpu', detection_threshold=detection_threshold, **kwargs)

        # Paths
        self.rf_model_path = rf_model_path or os.path.join(
            os.getcwd(), 'notebooks', 'rf_group_models', 'rf_with_cnn_embeddings.joblib'
        )
        self.cnn_state_dict_path = cnn_state_dict_path

        # Rolling history and window settings
        self.max_history = max_history
        self.window = max(1, int(window))
        self._flat_history: List[np.ndarray] = []  # for PCA/cluster features
        self._cluster_assignments: List[int] = []
        self._pca_hist_x: List[float] = []
        self._pca_hist_y: List[float] = []

        # Feature names to compute online (must match notebook numeric features)
        self.base_feature_names: List[str] = [
            'predicted_class', 'top1_prob', 'top1_class', 'top2_prob',
            'margin', 'entropy', 'energy', 'pca_x', 'pca_y', 'cluster_id',
            'dist_to_centroid', 'second_dist', 'switch', 'switch_rate_w10'
        ]

        # Load RF model and expected feature order
        self.rf_model = None
        self.rf_feature_names: List[str] = []
        self._load_rf_model()

        # Init CNN and load weights
        self.cnn = _SmallConv1D().to(self.device)
        self._load_cnn_weights()

    # ----------------------- Loading -----------------------
    def _load_rf_model(self) -> None:
        try:
            import joblib
        except Exception as e:
            logger.error(f"CNNRFDefense: joblib unavailable: {e}")
            return

        if not self.rf_model_path or not os.path.exists(self.rf_model_path):
            logger.warning(f"CNNRFDefense: RF model path not found: {self.rf_model_path}")
            return

        try:
            obj = joblib.load(self.rf_model_path)
            if isinstance(obj, dict):
                self.rf_model = obj.get('model', None)
                self.rf_feature_names = list(obj.get('feature_names', []))
            else:
                self.rf_model = obj
                self.rf_feature_names = list(getattr(obj, 'feature_names_in_', []))
            if self.rf_model is None:
                logger.warning(f"CNNRFDefense: RF model missing in file: {self.rf_model_path}")
        except Exception as e:
            logger.error(f"CNNRFDefense: failed loading RF model {self.rf_model_path}: {e}")

    def _load_cnn_weights(self) -> None:
        if not self.cnn_state_dict_path or not os.path.exists(self.cnn_state_dict_path):
            logger.warning(
                "CNNRFDefense: cnn_state_dict_path not provided or missing. "
                "Embeddings will be computed with randomly initialized CNN."
            )
            return
        try:
            state = torch.load(self.cnn_state_dict_path, map_location=self.device)
            # Accept plain state_dict or a dict with 'state_dict'
            state_dict = state.get('state_dict', state) if isinstance(state, dict) else state
            self.cnn.load_state_dict(state_dict)
            logger.info(f"CNNRFDefense: loaded CNN weights from {self.cnn_state_dict_path}")
        except Exception as e:
            logger.error(f"CNNRFDefense: failed loading CNN weights: {e}")

    # ----------------------- PCA/Cluster Features -----------------------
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
            logger.debug(f"CNNRFDefense: output feature computation failed: {e}")
        return feats

    def _update_and_compute_cluster_features(self, flat_vec: np.ndarray) -> Dict[str, Any]:
        # This implementation mirrors ClusterGroupDefense for consistency and stability.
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
            k = max(2, min(8, n))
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
            d_sorted_any = cast(Any, np.sort(dists, axis=1))
            second_dist = d_sorted_any[:, 1] if d_sorted_any.shape[1] > 1 else d_sorted_any[:, 0]  # type: ignore[index]

            i = n - 1
            feats['pca_x'] = float(Z_any[i, 0])  # type: ignore[index]
            feats['pca_y'] = float(Z_any[i, 1])  # type: ignore[index]
            feats['cluster_id'] = int(nearest[i])  # type: ignore[index]
            feats['dist_to_centroid'] = float(min_dist[i])  # type: ignore[index]
            feats['second_dist'] = float(second_dist[i])  # type: ignore[index]

            self._cluster_assignments.append(int(nearest[i]))  # type: ignore[index]
            if len(self._cluster_assignments) >= 2:
                feats['switch'] = int(self._cluster_assignments[-1] != self._cluster_assignments[-2])
            w = min(10, len(self._cluster_assignments))
            if w > 1:
                window_switches = 0
                for t in range(1, w):
                    if self._cluster_assignments[-t] != self._cluster_assignments[-t-1]:
                        window_switches += 1
                feats['switch_rate_w10'] = float(window_switches / w)
            else:
                feats['switch_rate_w10'] = 0.0
        except Exception as e:
            logger.debug(f"CNNRFDefense: cluster feature computation failed: {e}")
        return feats

    # ----------------------- Core Overrides -----------------------
    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        try:
            x_cpu = input_data.detach().cpu().numpy()
            flat = np.reshape(np.asarray(x_cpu, dtype=np.float32), (-1,))
        except Exception:
            flat = np.zeros((1,), dtype=np.float32)

        out_feats = self._compute_output_features()
        cluster_feats = self._update_and_compute_cluster_features(flat)

        # Maintain PCA window history for CNN
        try:
            self._pca_hist_x.append(float(cluster_feats.get('pca_x', 0.0)))
            self._pca_hist_y.append(float(cluster_feats.get('pca_y', 0.0)))
            if len(self._pca_hist_x) > self.max_history:
                self._pca_hist_x = self._pca_hist_x[-self.max_history:]
                self._pca_hist_y = self._pca_hist_y[-self.max_history:]
        except Exception:
            pass

        feats = {**cluster_feats, **out_feats}
        feats['predicted_class'] = int(out_feats.get('predicted_class', predicted_class))
        return feats

    def _get_cnn_embedding(self) -> np.ndarray:
        # Build (T, 2) window from last values; pad with zeros if not enough
        T = self.window
        px = np.asarray(self._pca_hist_x[-T:], dtype=np.float32)
        py = np.asarray(self._pca_hist_y[-T:], dtype=np.float32)
        if px.size < T:
            px = np.pad(px, (T - px.size, 0), mode='constant')
            py = np.pad(py, (T - py.size, 0), mode='constant')
        seg = np.stack([px, py], axis=-1)  # (T, 2)
        seg = np.nan_to_num(seg, nan=0.0)
        xb = torch.from_numpy(np.transpose(seg, (1, 0))).unsqueeze(0).to(self.device)  # (1,2,T)
        self.cnn.eval()
        with torch.no_grad():
            _, e = self.cnn(xb)
        return e.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        # Gather base features
        feats = features or (self.get_query_features(input_data, predicted_class) or {})

        # CNN embedding
        try:
            emb = self._get_cnn_embedding()
        except Exception as e:
            logger.debug(f"CNNRFDefense: embedding extraction failed: {e}")
            emb = np.zeros((64,), dtype=np.float32)

        # Build full feature row to align with RF
        base_row = {k: float(feats.get(k, 0.0)) for k in self.base_feature_names}
        emb_arr = np.asarray(emb, dtype=np.float32)
        emb_cols: Dict[str, float] = {}
        flat_any = cast(Any, np.ravel(emb_arr))
        n_vals = int(flat_any.shape[0])  # type: ignore[index]
        for i in range(n_vals):
            v = flat_any[i]  # type: ignore[index]
            try:
                val = float(v.item()) if hasattr(v, 'item') else float(v)
            except Exception:
                val = 0.0
            emb_cols[f'emb_{i}'] = val
        row = {**base_row, **emb_cols}
        base_df_row = pd.DataFrame([row])

        if self.rf_model is None:
            logger.warning("CNNRFDefense: RF model not loaded, returning 0.0 score")
            return 0.0

        try:
            # Align columns to RF expected order
            X_apply = base_df_row
            if self.rf_feature_names:
                X_apply = base_df_row.reindex(columns=self.rf_feature_names, fill_value=0)
            use_df = hasattr(self.rf_model, 'feature_names_in_') and getattr(self.rf_model, 'feature_names_in_', None) is not None
            if use_df:
                score = float(self.rf_model.predict_proba(X_apply)[:, 1][0])
            else:
                score = float(self.rf_model.predict_proba(X_apply.to_numpy())[:, 1][0])
            feats['cnn_rf_score'] = score
            return score
        except Exception as e:
            logger.debug(f"CNNRFDefense: RF scoring failed: {e}")
            return 0.0

    def reset(self) -> None:
        super().reset()
        self._flat_history = []
        self._cluster_assignments = []
        self._pca_hist_x = []
        self._pca_hist_y = []
        logger.info("CNNRFDefense state reset")


