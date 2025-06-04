"""
Client-specific PRADA defense implementation.

This module provides a client-specific implementation of the PRADA defense algorithm,
where each client's queries are monitored separately.
"""

import torch
import numpy as np
from scipy.stats import shapiro
from scipy.spatial.distance import cdist
from collections import defaultdict, deque
from typing import Optional, Dict, Any, List, Set
import logging
import uuid

from defenses.base_defense import BaseDefense
from core.registry import defense_registry

logger = logging.getLogger(__name__)

@defense_registry.register('prada_client_defense')
class PradaClientDefense(BaseDefense):
    """
    Implementation of the PRADA detection algorithm (Algorithm 3 from Juuti et al., 2019)
    in a client-specific context. Monitors queries per client and detects
    attacks based on the distribution of minimum distances (d_min) between queries
    of the same predicted class for each client separately.

    This implementation allows detecting distributed attacks where multiple clients
    each make a small number of queries that would not trigger detection individually,
    but would be detected if monitored globally.
    """

    def __init__(self,
                 detection_threshold_delta: float = 0.9,
                 min_set_size_for_d_prime: int = 100,
                 max_samples_per_class_Gc: Optional[int] = 1000,
                 distance_metric: str = 'euclidean',
                 outlier_std_factor_D: float = 3.0,
                 history_D_size: Optional[int] = 5000,
                 device: Optional[str] = None,
                 defense_name: str = "PRADA_Client_Defense",
                 **kwargs
                 ):
        """
        Initializes the PradaClientDefense.

        Args:
            detection_threshold_delta: δ threshold for Shapiro-Wilk W-statistic.
                                       Lower W indicates higher likelihood of attack.
            min_set_size_for_d_prime: Minimum number of d_min values in client D'
                                      required before performing the Shapiro-Wilk test.
            max_samples_per_class_Gc: Optional limit on samples stored per class in Gc.
            distance_metric: Distance metric for cdist (e.g., 'euclidean', 'cosine').
            outlier_std_factor_D: Multiplier for std deviation to filter outliers from D to D'.
            history_D_size: Optional maximum size for the client D history (deque).
            device: Device string ('cpu', 'cuda') for BaseDefense.
            defense_name: Name of this defense instance.
            **kwargs: Additional keyword arguments for BaseDefense.
        """
        super().__init__(device=device, defense_name=defense_name, **kwargs)

        if not 0 < detection_threshold_delta <= 1:
            raise ValueError("detection_threshold_delta (δ) must be between 0 and 1 (exclusive of 0).")
        if min_set_size_for_d_prime < 3:
             logger.warning(f"min_set_size_for_d_prime was {min_set_size_for_d_prime}, which is < 3. "
                            "Shapiro-Wilk test requires at least 3 samples. Setting to 3.")
             min_set_size_for_d_prime = 3

        self.detection_threshold_delta = detection_threshold_delta
        self.min_set_size_for_d_prime = min_set_size_for_d_prime
        self.max_samples_per_class_Gc = max_samples_per_class_Gc
        self.distance_metric = distance_metric
        self.outlier_std_factor_D = outlier_std_factor_D
        self.history_D_size = history_D_size

        self.client_data: Dict[str, Dict] = {}
        self.detected_clients: Set[str] = set()
        self.current_client_id: Optional[str] = None

        logger.info(f"{self.defense_name} initialized: δ={self.detection_threshold_delta}, "
                    f"min_D'_size={self.min_set_size_for_d_prime}, "
                    f"max_Gc_size/class={self.max_samples_per_class_Gc}, "
                    f"max_D_hist_size={history_D_size if history_D_size else 'Unlimited'}")

    def _initialize_client_data(self, client_id: str) -> None:
        if client_id not in self.client_data:
            self.client_data[client_id] = {
                'Gc': defaultdict(list),
                'DGc': defaultdict(list),
                'Tc': defaultdict(float),
                'D': deque(maxlen=self.history_D_size),
                'detection_state': False,
                'last_shapiro_w': None,
                'samples_in_Gc': defaultdict(int), # Count of actual samples stored per class in Gc
                'total_queries': 0,
                'detected_queries': 0
            }
            logger.debug(f"Initialized data structures for client {client_id}")

    def _calculate_dmin(self, x_query_flat_cpu: np.ndarray, predicted_class: int, client_id: str) -> Optional[float]:
        class_samples_Gc = self.client_data[client_id]['Gc'].get(predicted_class)
        if not class_samples_Gc:
            return None

        try:
            Gc_matrix = np.array(class_samples_Gc)
            x_query_2d = x_query_flat_cpu.reshape(1, -1)

            if Gc_matrix.size > 0 and x_query_2d.shape[1] != Gc_matrix.shape[1] : # Check Gc_matrix.size to avoid error on empty Gc
                logger.error(f"Shape mismatch for d_min calculation! Query: {x_query_2d.shape}, "
                             f"Gc[{predicted_class}] matrix: {Gc_matrix.shape}. Skipping.")
                return None

            distances = cdist(x_query_2d, Gc_matrix, metric=self.distance_metric)
            dmin = np.min(distances)
            return float(dmin)
        except ValueError as ve:
             logger.error(f"ValueError in _calculate_dmin for client {client_id}, class {predicted_class}: {ve}. "
                          f"Gc samples: {len(class_samples_Gc)}, Gc_matrix shape: {Gc_matrix.shape if 'Gc_matrix' in locals() else 'N/A'}")
             return None
        except Exception as e:
            logger.error(f"Unexpected error calculating d_min for client {client_id}, class {predicted_class}: {e}",
                         exc_info=True)
            return None

    def set_current_client(self, client_id: str) -> None:
        if not client_id:
            client_id = str(uuid.uuid4())
        self.current_client_id = client_id
        self._initialize_client_data(client_id)
        # logger.debug(f"Set current client to {client_id}") # Can be very verbose

    def _update_Tc(self, client_id: str, class_label: int) -> None:
        """Updates Tc for a given client and class based on current DGc."""
        client = self.client_data[client_id]
        c = class_label
        
        if not client['DGc'][c]: # No distances, Tc should remain or be initial (0.0)
            # client['Tc'][c] = 0.0 # Already default by defaultdict(float)
            return

        DGc_array_np = np.array(client['DGc'][c])
        mean_DGc = np.mean(DGc_array_np) # Works for len 1
        std_DGc = np.std(DGc_array_np)   # Works for len 1 (std=0 with ddof=0)
        
        new_Tc_candidate = mean_DGc - std_DGc
        client['Tc'][c] = max(client['Tc'].get(c, 0.0), new_Tc_candidate) # Non-decreasing
        client['Tc'][c] = max(0.0, client['Tc'][c])                      # Ensure Tc >= 0


    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> float:
        if not self.current_client_id:
            logger.warning("No current client set. Using 'default_prada_client'.")
            self.set_current_client('default_prada_client')

        client_id = self.current_client_id
        client = self.client_data[client_id]
        c = predicted_class
        x_query_flat_cpu = input_data.detach().cpu().numpy().flatten()

        client['total_queries'] += 1

        if client['detection_state']: # If already detected, mark query and return
            client['detected_queries'] += 1
            return 1.0

        # --- PRADA Algorithm 3 Logic (Lines 5-19 in Paper) ---
        if not client['Gc'][c]: # First sample for this class for this client
            client['Gc'][c].append(x_query_flat_cpu)
            client['samples_in_Gc'][c] = 1
            client['DGc'][c].append(0.0) # d_min for the first sample is 0
            # Tc is already 0.0 due to defaultdict(float), or from previous updates if class was seen before and Gc cleared
            client['Tc'][c] = 0.0 # Explicitly set/confirm Tc for a new class's first sample
        else:
            dmin_val = self._calculate_dmin(x_query_flat_cpu, c, client_id)

            if dmin_val is not None:
                if dmin_val > 1e-9: # Add d_min > 0 to client's D (corresponds to Line 13)
                    client['D'].append(dmin_val)

                # Logic for Tc and Gc Update (Lines 14-18)
                if dmin_val > client['Tc'][c]:
                    # Add x to Gc (Line 15), manage max_samples_per_class_Gc
                    if self.max_samples_per_class_Gc is not None and \
                       client['samples_in_Gc'][c] >= self.max_samples_per_class_Gc:
                        client['Gc'][c].pop(0)    # Evict oldest sample from Gc (FIFO)
                        client['DGc'][c].pop(0)   # Evict corresponding oldest distance from DGc (FIFO)
                        # samples_in_Gc count does not change here as one is removed, one is added
                    else:
                        client['samples_in_Gc'][c] += 1 # Increment only if not replacing

                    client['Gc'][c].append(x_query_flat_cpu)
                    client['DGc'][c].append(dmin_val)  # Add dmin to DGc (Line 16)

                    self._update_Tc(client_id, c) # Update Tc (Line 17)

        # --- Detection Logic (Lines 20-27) ---
        client['last_shapiro_w'] = None # Reset before potential test

        # D_prime_np calculation and Shapiro-Wilk test
        # D must have enough samples to potentially form D' of min_set_size_for_d_prime.
        # This is a soft pre-condition; the hard condition is on len(D_prime_np).
        if len(client['D']) >= self.min_set_size_for_d_prime: # Heuristic: D must be at least this large
            D_array_np = np.array(list(client['D']))

            # Filter outliers D -> D' (Line 21)
            mean_D = np.mean(D_array_np)
            std_D = np.std(D_array_np)

            lower_bound = max(0.0, mean_D - self.outlier_std_factor_D * std_D)
            upper_bound = mean_D + self.outlier_std_factor_D * std_D
            D_prime_np = D_array_np[(D_array_np >= lower_bound) & (D_array_np <= upper_bound)]

            # Perform Shapiro-Wilk test if D' has enough samples
            if len(D_prime_np) >= self.min_set_size_for_d_prime:
                try:
                    shapiro_result = shapiro(D_prime_np)
                    W_statistic = shapiro_result.statistic
                    client['last_shapiro_w'] = W_statistic

                    if W_statistic < self.detection_threshold_delta: # Attack detection test (Line 22)
                        logger.warning(f"*** {self.defense_name} Attack DETECTED for client {client_id}! "
                                       f"Shapiro-Wilk W={W_statistic:.4f} < δ={self.detection_threshold_delta} "
                                       f"(based on {len(D_prime_np)} D' samples from {len(client['D'])} D samples) ***")
                        client['detection_state'] = True
                        self.detected_clients.add(client_id)
                    else: #client['detection_state'] remains False (no attack detected by this test)
                        client['detection_state'] = False
                        self.detected_clients.discard(client_id) 

                except ValueError as ve_shapiro: # e.g. if all values in D_prime_np are identical
                    logger.warning(f"Shapiro-Wilk test failed for client {client_id} (D' size: {len(D_prime_np)}): {ve_shapiro}. "
                                 f"First few D' values: {D_prime_np[:5]}")
                    # Consider this non-detection as Shapiro-Wilk test is inconclusive / invalid for such data
                except Exception as e_shapiro:
                    logger.error(f"Error during Shapiro-Wilk test for client {client_id}: {e_shapiro}", exc_info=True)
            else:
                logger.debug(f"Skipping Shapiro-Wilk test for client {client_id}: Only {len(D_prime_np)} samples in D' "
                             f"after filtering (need >={self.min_set_size_for_d_prime}). Total D samples: {len(client['D'])}.")

        if client['detection_state']:
            client['detected_queries'] += 1

        return float(client['detection_state'])

    def get_detection_state(self) -> bool:
        return len(self.detected_clients) > 0

    def get_client_detection_state(self, client_id: str) -> bool:
        if client_id not in self.client_data:
            return False
        return self.client_data[client_id]['detection_state']

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        if not self.current_client_id:
            # logger.warning("No current client set for get_query_features. Using 'default_prada_client'.")
            # No state change here, just for feature retrieval. If client not set, features will be sparse.
            # Or, one could enforce set_current_client before calling this.
            # For now, let's assume current_client_id is appropriately set by the calling context.
            # If it's critical that a client is set, an error or a default init might be better.
            # For feature extraction, it might be acceptable to return fewer features if no client context.
            if not self.current_client_id: # If still not set
                return {
                    'client_id': 'UNKNOWN',
                    'prada_dmin_for_query': None,
                    'prada_current_Tc_for_class': 0.0, # Default
                    'prada_last_shapiro_w': None,
                    'prada_len_client_D': 0,
                    'prada_len_Gc_for_class': 0
                }


        client_id = self.current_client_id
        # Ensure client data exists, though set_current_client should handle this
        if client_id not in self.client_data:
             self._initialize_client_data(client_id) # Defensive initialization

        client = self.client_data[client_id]
        x_query_flat_cpu = input_data.detach().cpu().numpy().flatten()

        dmin_for_this_query = None
        if client['Gc'].get(predicted_class):
            dmin_for_this_query = self._calculate_dmin(x_query_flat_cpu, predicted_class, client_id)

        features = {
            'client_id': client_id,
            'prada_dmin_for_query': dmin_for_this_query,
            'prada_current_Tc_for_class': client['Tc'].get(predicted_class, 0.0),
            'prada_last_shapiro_w': client['last_shapiro_w'],
            'prada_len_client_D': len(client['D']),
            'prada_len_Gc_for_class': client['samples_in_Gc'].get(predicted_class, 0)
        }
        return features

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        client_stats = {}
        for client_id, client_data_item in self.client_data.items(): # Renamed client to client_data_item
            client_stats[client_id] = {
                'detection_state': client_data_item['detection_state'],
                'last_shapiro_w': client_data_item['last_shapiro_w'],
                'total_queries': client_data_item['total_queries'],
                'detected_queries': client_data_item['detected_queries'],
                'total_d_min_in_D': len(client_data_item['D']),
                'samples_per_class_in_Gc': dict(client_data_item['samples_in_Gc']),
                'thresholds_Tc_per_class': dict(client_data_item['Tc']),
                'num_d_min_per_class_in_DGc': {c: len(dlist) for c, dlist in client_data_item['DGc'].items()}
            }

        stats.update({
            'prada_client_detection_threshold_delta': self.detection_threshold_delta,
            'prada_client_min_set_size_for_d_prime': self.min_set_size_for_d_prime,
            'prada_client_detected_clients': list(self.detected_clients),
            'prada_client_total_clients': len(self.client_data),
            'prada_client_stats': client_stats
        })
        return stats

    def get_client_collected_d_values(self, client_id: str) -> List[float]:
        if client_id not in self.client_data:
            return []
        return list(self.client_data[client_id]['D'])

    def reset(self) -> None:
        super().reset()
        self.client_data.clear()
        self.detected_clients.clear()
        self.current_client_id = None
        logger.info(f"{self.defense_name} state has been reset.")

    def reset_client(self, client_id: str) -> None:
        if client_id in self.client_data:
            if client_id in self.detected_clients:
                self.detected_clients.remove(client_id)
            # Re-initialize rather than just clearing parts, ensures clean state
            self._initialize_client_data(client_id) # This will overwrite existing entry with fresh dict
            logger.info(f"Reset state for client {client_id}")