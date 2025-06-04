import torch
import numpy as np
from scipy.stats import shapiro
from scipy.spatial.distance import cdist
from collections import defaultdict, deque
from typing import Optional, Dict, Any, List 
import logging

from defenses.base_defense import BaseDefense
from core.registry import defense_registry

logger = logging.getLogger(__name__)

@defense_registry.register('prada_defense') 
class PradaDefense(BaseDefense): 
    """
    Implementation of the PRADA detection algorithm (Algorithm 3 from Juuti et al., 2019)
    in a global, server-side context. Monitors all queries globally and detects
    attacks based on the distribution of minimum distances (d_min) between queries
    of the same predicted class.
    """

    def __init__(self,
                 detection_threshold_delta: float = 0.9, 
                 min_set_size_for_d_prime: int = 100,
                 max_samples_per_class_Gc: Optional[int] = 1000, 
                 distance_metric: str = 'euclidean',
                 outlier_std_factor_D: float = 3.0, 
                 history_D_size: Optional[int] = 5000, 
                 device: Optional[str] = None, 
                 defense_name: str = "PRADA_Defense",
                 **kwargs 
                 ):
        """
        Initializes the PradaDefense.

        Args:
            detection_threshold_delta: δ threshold for Shapiro-Wilk W-statistic.
                                       Lower W indicates higher likelihood of attack.
            min_set_size_for_d_prime: Minimum number of d_min values in global D'
                                      required before performing the Shapiro-Wilk test.
            max_samples_per_class_Gc: Optional limit on samples stored per class in Gc.
            distance_metric: Distance metric for cdist (e.g., 'euclidean', 'cosine').
            outlier_std_factor_D: Multiplier for std deviation to filter outliers from D to D'.
            history_D_size: Optional maximum size for the global D history (deque).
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

        self.global_Gc: Dict[int, List[np.ndarray]] = defaultdict(list)
        self.global_DGc: Dict[int, List[float]] = defaultdict(list) 
        self.global_Tc: Dict[int, float] = defaultdict(float)     
        self.global_D: deque[float] = deque(maxlen=history_D_size) 
        
        self._current_attack_detection_state = False 
        self.last_shapiro_w: Optional[float] = None
        self._samples_in_Gc: Dict[int, int] = defaultdict(int)

        logger.info(f"{self.defense_name} initialized: δ={self.detection_threshold_delta}, "
                    f"min_D'_size={self.min_set_size_for_d_prime}, "
                    f"max_Gc_size/class={self.max_samples_per_class_Gc}, "
                    f"max_D_hist_size={history_D_size if history_D_size else 'Unlimited'}")

    def _calculate_dmin(self, x_query_flat_cpu: np.ndarray, predicted_class: int) -> Optional[float]:
        """
        Calculates the minimum distance from x_query_flat_cpu to samples in global_Gc[predicted_class].
        Expects x_query_flat_cpu to be a 1D flattened numpy array.
        """
        class_samples_Gc = self.global_Gc.get(predicted_class)
        if not class_samples_Gc:
            return None 

        try:
            Gc_matrix = np.array(class_samples_Gc)
            
            x_query_2d = x_query_flat_cpu.reshape(1, -1)

            if x_query_2d.shape[1] != Gc_matrix.shape[1] and Gc_matrix.shape[0] > 0:
                logger.error(f"Shape mismatch for d_min calculation! Query: {x_query_2d.shape}, Gc[{predicted_class}] matrix: {Gc_matrix.shape}. Skipping.")
                return None

            distances = cdist(x_query_2d, Gc_matrix, metric=self.distance_metric)
            dmin = np.min(distances)
            return float(dmin)
        except ValueError as ve: 
             logger.error(f"ValueError in _calculate_dmin for class {predicted_class}: {ve}. Gc samples: {len(class_samples_Gc)}")
             return None
        except Exception as e:
            logger.error(f"Unexpected error calculating d_min for class {predicted_class}: {e}", exc_info=True)
            return None

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> bool:
        """
        Implements the core PRADA detection logic for a single query.
        Updates the internal detection state and returns if this query triggers a detection state change.

        Args:
            input_data: The input tensor for the query (auf dem Device der Defense).
            predicted_class: The integer class label predicted by the target model.
            features: Optional pre-extracted features.

        Returns:
            bool: True if an attack is considered detected *after* processing this query, False otherwise.
        """
        c = predicted_class
        x_query_flat_cpu = input_data.detach().cpu().numpy().flatten()

        # --- PRADA Algorithm 3 Logic (Lines 5-19 in Paper) ---
        if not self.global_Gc[c]: 
            self.global_Gc[c].append(x_query_flat_cpu)
            self._samples_in_Gc[c] += 1
            self.global_DGc[c].append(0.0) 
            self.global_Tc[c] = 0.0 
        else:
            dmin_val = self._calculate_dmin(x_query_flat_cpu, c)

            if dmin_val is not None:
                # Add dmin > 0 to global_D (corresponds to Line 13)
                if dmin_val > 1e-9: # Threshold to avoid numerical zero issues
                    self.global_D.append(dmin_val)

                # Logic for Tc and Gc Update (Lines 14-18)
                if dmin_val > self.global_Tc[c]:
                    # Add x to Gc (Line 15), manage max_samples_per_class_Gc
                    if self.max_samples_per_class_Gc is not None:
                        if self._samples_in_Gc[c] >= self.max_samples_per_class_Gc:
                            self.global_Gc[c].pop(0) # Evict oldest (FIFO)
                        else:
                            self._samples_in_Gc[c] += 1
                    else: # No limit, still count
                        self._samples_in_Gc[c] += 1
                    self.global_Gc[c].append(x_query_flat_cpu)

                    self.global_DGc[c].append(dmin_val) # Add dmin to DGc (Line 16)

                    # Update Tc (Line 17)
                    if len(self.global_DGc[c]) >= 2: # Needs at least 2 points for std
                        DGc_array_np = np.array(self.global_DGc[c])
                        mean_DGc = np.mean(DGc_array_np)
                        std_DGc = np.std(DGc_array_np)
                        # Tc = mean(DG_c) - std(DG_c) according to Paper (Formula 2)
                        # The text says Tc = max(Tc, mean(DG_c) - std(DG_c))
                        # This prevents Tc from shrinking.
                        new_Tc_candidate = mean_DGc - std_DGc
                        self.global_Tc[c] = max(self.global_Tc.get(c, 0.0), new_Tc_candidate)
                        self.global_Tc[c] = max(0.0, self.global_Tc[c]) # Ensure Tc >= 0

        # --- Detection Logic (Lines 20-27) ---
        # Only executed if attack has not already been permanently detected
        # (PRADA does not seem to provide a way to reset detection status once it is True)
        # For a more dynamic defense, one could re-evaluate _current_attack_detection_state here.
        # But we follow the paper for now: once detected, it stays that way.

        # The variable self._current_attack_detection_state is updated here
        # The return value of this method is then this updated state.
        # BaseDefense.monitor_query will then update TP/FP/etc. based on this and is_attacker_query.

        # If self._current_attack_detection_state is already True, it remains True.
        if self._current_attack_detection_state:
            return True

        if len(self.global_D) >= self.min_set_size_for_d_prime: # Enough samples in D for D'
            D_array_np = np.array(list(self.global_D)) # Convert deque to numpy array for processing

            # Filter outliers D -> D' (Line 21)
            mean_D = np.mean(D_array_np)
            std_D = np.std(D_array_np)
            lower_bound = max(0.0, mean_D - self.outlier_std_factor_D * std_D)
            upper_bound = mean_D + self.outlier_std_factor_D * std_D
            
            D_prime_np = D_array_np[(D_array_np >= lower_bound) & (D_array_np <= upper_bound)]

            if len(D_prime_np) >= 3: # Shapiro-Wilk needs at least 3 samples
                try:
                    # scipy.stats.shapiro returns (W, p-value)
                    shapiro_result = shapiro(D_prime_np) 
                    W_statistic = shapiro_result.statistic # or shapiro_result[0] depending on scipy version
                    self.last_shapiro_w = W_statistic

                    # Attack detection test (Line 22)
                    if W_statistic < self.detection_threshold_delta:
                        logger.warning(f"*** {self.defense_name} Attack DETECTED! "
                                       f"Shapiro-Wilk W={W_statistic:.4f} < δ={self.detection_threshold_delta} "
                                       f"(based on {len(D_prime_np)} D' samples from {len(self.global_D)} D samples) ***")
                        self._current_attack_detection_state = True
                    else: # If W >= delta, it is (still) not an attack according to PRADA
                        self._current_attack_detection_state = False 
                        logger.debug(f"PRADA: Shapiro-Wilk W={W_statistic:.4f} >= δ={self.detection_threshold_delta}. No attack detected yet.")
                        #pass

                except Exception as e_shapiro:
                    logger.error(f"Error during Shapiro-Wilk test: {e_shapiro}", exc_info=True)
                    self.last_shapiro_w = None
            else:
                logger.debug(f"Skipping Shapiro-Wilk test: Only {len(D_prime_np)} samples in D' after filtering (need >=3). Total D samples: {len(self.global_D)}.")
                self.last_shapiro_w = None
        
        return float(self._current_attack_detection_state)


    def get_detection_state(self) -> bool:
        """Returns the current overall detection state."""
        return self._current_attack_detection_state

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """
        Extracts features relevant to PRADA for a given query.
        This includes d_min for the current query.
        """
        x_query_flat_cpu = input_data.detach().cpu().numpy().flatten()
        
        dmin_for_this_query = None
        if self.global_Gc.get(predicted_class): 
            dmin_for_this_query = self._calculate_dmin(x_query_flat_cpu, predicted_class)

        features = {
            'prada_dmin_for_query': dmin_for_this_query,
            'prada_current_Tc_for_class': self.global_Tc.get(predicted_class, 0.0),
            'prada_last_shapiro_w': self.last_shapiro_w, 
            'prada_len_global_D': len(self.global_D),
            'prada_len_Gc_for_class': self._samples_in_Gc.get(predicted_class, 0)
        }
        return features

    def get_stats(self) -> Dict[str, Any]:
        """Returns internal statistics of the PRADA defense mechanism."""
        stats = super().get_stats() 
        
        stats.update({
            'prada_current_detection_state': self._current_attack_detection_state,
            'prada_last_shapiro_w': self.last_shapiro_w,
            'prada_detection_threshold_delta': self.detection_threshold_delta,
            'prada_min_set_size_for_d_prime': self.min_set_size_for_d_prime,
            'prada_total_d_min_in_global_D': len(self.global_D),
            'prada_collected_d_values_global_D': list(self.global_D),
            'prada_samples_per_class_in_Gc': dict(self._samples_in_Gc),
            'prada_thresholds_Tc_per_class': dict(self.global_Tc),
            # 'prada_d_min_values_DGc_per_class': {c: list(dlist) for c, dlist in self.global_DGc.items()}, # Can be very long
            'prada_num_d_min_per_class_in_DGc': {c: len(dlist) for c, dlist in self.global_DGc.items()}
        })
        return stats

    def get_and_clear_collected_d_values(self) -> List[float]:
        """Returns a copy of the current global D values and clears the internal deque."""
        current_d_values = list(self.global_D)
        self.global_D.clear()
        return current_d_values

    def get_collected_d_values_snapshot(self) -> List[float]:
        """Returns a snapshot (copy) of the current global D values without clearing."""
        return list(self.global_D)
    
    def reset(self) -> None:
        """Resets the internal state of the PRADA defense."""
        super().reset() 
        
        self.global_Gc.clear()
        self.global_DGc.clear()
        self.global_Tc.clear()
        self.global_D.clear()
        self._current_attack_detection_state = False
        self.last_shapiro_w = None
        self._samples_in_Gc.clear()
        logger.info(f"{self.defense_name} state has been reset.")