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

        # Client-specific data structures
        # Each client has its own set of Gc, DGc, Tc, D
        self.client_data: Dict[str, Dict] = {}
        
        # Track detected clients
        self.detected_clients: Set[str] = set()
        
        # Current client being processed
        self.current_client_id: Optional[str] = None
        
        logger.info(f"{self.defense_name} initialized: δ={self.detection_threshold_delta}, "
                    f"min_D'_size={self.min_set_size_for_d_prime}, "
                    f"max_Gc_size/class={self.max_samples_per_class_Gc}, "
                    f"max_D_hist_size={history_D_size if history_D_size else 'Unlimited'}")

    def _initialize_client_data(self, client_id: str) -> None:
        """
        Initialize data structures for a new client.
        
        Args:
            client_id: Unique identifier for the client
        """
        if client_id not in self.client_data:
            self.client_data[client_id] = {
                'Gc': defaultdict(list),           # Client's Gc per class
                'DGc': defaultdict(list),          # Client's DGc per class
                'Tc': defaultdict(float),          # Client's Tc per class
                'D': deque(maxlen=self.history_D_size),  # Client's D history
                'detection_state': False,          # Client's detection state
                'last_shapiro_w': None,            # Client's last Shapiro-W value
                'samples_in_Gc': defaultdict(int), # Count of samples per class in Gc
                'total_queries': 0,                # Total queries from this client
                'detected_queries': 0              # Detected queries from this client
            }
            logger.debug(f"Initialized data structures for client {client_id}")

    def _calculate_dmin(self, x_query_flat_cpu: np.ndarray, predicted_class: int, client_id: str) -> Optional[float]:
        """
        Calculates the minimum distance from x_query_flat_cpu to samples in client_data[client_id]['Gc'][predicted_class].
        Expects x_query_flat_cpu to be a 1D flattened numpy array.
        
        Args:
            x_query_flat_cpu: Flattened query data as numpy array
            predicted_class: Class predicted by the model
            client_id: Client identifier
            
        Returns:
            Minimum distance or None if no samples exist for this class
        """
        class_samples_Gc = self.client_data[client_id]['Gc'].get(predicted_class)
        if not class_samples_Gc:
            return None 

        try:
            Gc_matrix = np.array(class_samples_Gc)
            
            x_query_2d = x_query_flat_cpu.reshape(1, -1)

            if x_query_2d.shape[1] != Gc_matrix.shape[1] and Gc_matrix.shape[0] > 0:
                logger.error(f"Shape mismatch for d_min calculation! Query: {x_query_2d.shape}, "
                             f"Gc[{predicted_class}] matrix: {Gc_matrix.shape}. Skipping.")
                return None

            distances = cdist(x_query_2d, Gc_matrix, metric=self.distance_metric)
            dmin = np.min(distances)
            return float(dmin)
        except ValueError as ve: 
             logger.error(f"ValueError in _calculate_dmin for client {client_id}, class {predicted_class}: {ve}. "
                          f"Gc samples: {len(class_samples_Gc)}")
             return None
        except Exception as e:
            logger.error(f"Unexpected error calculating d_min for client {client_id}, class {predicted_class}: {e}", 
                         exc_info=True)
            return None

    def set_current_client(self, client_id: str) -> None:
        """
        Set the current client being processed.
        
        Args:
            client_id: Unique identifier for the client
        """
        if not client_id:
            client_id = str(uuid.uuid4())  # Generate a random ID if none provided
            
        self.current_client_id = client_id
        self._initialize_client_data(client_id)
        logger.debug(f"Set current client to {client_id}")

    def _detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> bool:
        """
        Implements the core PRADA detection logic for a single query from the current client.
        Updates the internal detection state and returns if this query triggers a detection state change.

        Args:
            input_data: The input tensor for the query (auf dem Device der Defense).
            predicted_class: The integer class label predicted by the target model.
            features: Optional pre-extracted features.

        Returns:
            bool: True if an attack is considered detected *after* processing this query, False otherwise.
        """
        # Ensure we have a current client
        if not self.current_client_id:
            logger.warning("No current client set. Using 'default' client.")
            self.set_current_client('default')
            
        client_id = self.current_client_id
        client = self.client_data[client_id]
        c = predicted_class
        x_query_flat_cpu = input_data.detach().cpu().numpy().flatten()

        # Increment client's query counter
        client['total_queries'] += 1

        # --- PRADA Algorithm 3 Logic (Lines 5-19 in Paper) ---
        if not client['Gc'][c]: 
            client['Gc'][c].append(x_query_flat_cpu)
            client['samples_in_Gc'][c] += 1
            client['DGc'][c].append(0.0) 
            client['Tc'][c] = 0.0 
        else:
            dmin_val = self._calculate_dmin(x_query_flat_cpu, c, client_id)

            if dmin_val is not None:
                # Add dmin > 0 to client's D (corresponds to Line 13)
                if dmin_val > 1e-9:  # Threshold to avoid numerical zero issues
                    client['D'].append(dmin_val)

                # Logic for Tc and Gc Update (Lines 14-18)
                if dmin_val > client['Tc'][c]:
                    # Add x to Gc (Line 15), manage max_samples_per_class_Gc
                    if self.max_samples_per_class_Gc is not None:
                        if client['samples_in_Gc'][c] >= self.max_samples_per_class_Gc:
                            client['Gc'][c].pop(0)  # Evict oldest (FIFO)
                        else:
                            client['samples_in_Gc'][c] += 1
                    else:  # No limit, still count
                        client['samples_in_Gc'][c] += 1
                    client['Gc'][c].append(x_query_flat_cpu)

                    client['DGc'][c].append(dmin_val)  # Add dmin to DGc (Line 16)

                    # Update Tc (Line 17)
                    if len(client['DGc'][c]) >= 2:  # Needs at least 2 points for std
                        DGc_array_np = np.array(client['DGc'][c])
                        mean_DGc = np.mean(DGc_array_np)
                        std_DGc = np.std(DGc_array_np)
                        # Tc = mean(DG_c) - std(DG_c) according to Paper (Formula 2)
                        # The text says Tc = max(Tc, mean(DG_c) - std(DG_c))
                        # This prevents Tc from shrinking.
                        new_Tc_candidate = mean_DGc - std_DGc
                        client['Tc'][c] = max(client['Tc'].get(c, 0.0), new_Tc_candidate)
                        client['Tc'][c] = max(0.0, client['Tc'][c])  # Ensure Tc >= 0

        # --- Detection Logic (Lines 20-27) ---
        # If client's detection_state is already True, it remains True.
        if client['detection_state']:
            return True

        if len(client['D']) >= self.min_set_size_for_d_prime:  # Enough samples in D for D'
            D_array_np = np.array(list(client['D']))  # Convert deque to numpy array for processing

            # Filter outliers D -> D' (Line 21)
            mean_D = np.mean(D_array_np)
            std_D = np.std(D_array_np)
            lower_bound = max(0.0, mean_D - self.outlier_std_factor_D * std_D)
            upper_bound = mean_D + self.outlier_std_factor_D * std_D
            
            D_prime_np = D_array_np[(D_array_np >= lower_bound) & (D_array_np <= upper_bound)]

            if len(D_prime_np) >= 3:  # Shapiro-Wilk needs at least 3 samples
                try:
                    # scipy.stats.shapiro returns (W, p-value)
                    shapiro_result = shapiro(D_prime_np) 
                    W_statistic = shapiro_result.statistic  # or shapiro_result[0] depending on scipy version
                    client['last_shapiro_w'] = W_statistic

                    # Attack detection test (Line 22)
                    if W_statistic < self.detection_threshold_delta:
                        logger.warning(f"*** {self.defense_name} Attack DETECTED for client {client_id}! "
                                       f"Shapiro-Wilk W={W_statistic:.4f} < δ={self.detection_threshold_delta} "
                                       f"(based on {len(D_prime_np)} D' samples from {len(client['D'])} D samples) ***")
                        client['detection_state'] = True
                        self.detected_clients.add(client_id)
                    # else: # If W >= delta, it is (still) not an attack according to PRADA
                        # client['detection_state'] = False 
                        # logger.debug(f"PRADA: Shapiro-Wilk W={W_statistic:.4f} >= δ={self.detection_threshold_delta}. No attack detected yet.")
                        pass

                except Exception as e_shapiro:
                    logger.error(f"Error during Shapiro-Wilk test for client {client_id}: {e_shapiro}", exc_info=True)
                    client['last_shapiro_w'] = None
            else:
                logger.debug(f"Skipping Shapiro-Wilk test for client {client_id}: Only {len(D_prime_np)} samples in D' "
                             f"after filtering (need >=3). Total D samples: {len(client['D'])}.")
                client['last_shapiro_w'] = None
        
        return client['detection_state']

    def monitor_query(self, input_data: torch.Tensor, predicted_class: int, is_attacker_query: bool) -> bool:
        """
        Monitors a single query and its predicted class for the current client.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            is_attacker_query: True if the query originates from a known attacker
            
        Returns:
            True if the query is classified as part of an attack, False otherwise
        """
        # Ensure we have a current client
        if not self.current_client_id:
            logger.warning("No current client set. Using 'default' client.")
            self.set_current_client('default')
            
        # Move input to the correct device
        input_data = self.resource_manager.to_device(input_data)
        
        # Increment global query counter
        self.total_queries += 1
        
        # Extract features for the query
        features = self.get_query_features(input_data, predicted_class)
        
        # Perform detection
        is_detected = self._detect_attack(input_data, predicted_class, features)
        
        # Update detection statistics
        if is_detected:
            self.detected_queries += 1
            self.client_data[self.current_client_id]['detected_queries'] += 1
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
                'client_id': self.current_client_id,
                'input_hash': hash(input_data.cpu().numpy().tobytes()),
                'predicted_class': predicted_class,
                'is_attacker_query': is_attacker_query,
                'is_detected': is_detected,
                'features': features
            }
            
            self.query_history.append(query_info)
            
            # Limit history size
            if len(self.query_history) > self.max_history_size:
                self.query_history = self.query_history[-self.max_history_size:]
        
        return is_detected

    def get_detection_state(self) -> bool:
        """
        Returns the current overall detection state.
        
        Returns:
            True if an attack is currently considered detected for any client, False otherwise
        """
        return len(self.detected_clients) > 0

    def get_client_detection_state(self, client_id: str) -> bool:
        """
        Returns the detection state for a specific client.
        
        Args:
            client_id: Client identifier
            
        Returns:
            True if an attack is currently considered detected for this client, False otherwise
        """
        if client_id not in self.client_data:
            return False
        return self.client_data[client_id]['detection_state']

    def get_query_features(self, input_data: torch.Tensor, predicted_class: int) -> Optional[Dict[str, Any]]:
        """
        Extracts features relevant to PRADA for a given query from the current client.
        
        Args:
            input_data: The input tensor for the query
            predicted_class: The integer class label predicted by the target model
            
        Returns:
            Dictionary of features or None
        """
        if not self.current_client_id:
            logger.warning("No current client set. Using 'default' client.")
            self.set_current_client('default')
            
        client_id = self.current_client_id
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
        """
        Returns internal statistics of the PRADA client defense mechanism.
        
        Returns:
            Dictionary containing internal statistics
        """
        stats = super().get_stats() 
        
        # Add client-specific stats
        client_stats = {}
        for client_id, client in self.client_data.items():
            client_stats[client_id] = {
                'detection_state': client['detection_state'],
                'last_shapiro_w': client['last_shapiro_w'],
                'total_queries': client['total_queries'],
                'detected_queries': client['detected_queries'],
                'total_d_min_in_D': len(client['D']),
                'samples_per_class_in_Gc': dict(client['samples_in_Gc']),
                'thresholds_Tc_per_class': dict(client['Tc']),
                'num_d_min_per_class_in_DGc': {c: len(dlist) for c, dlist in client['DGc'].items()}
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
        """
        Returns a snapshot (copy) of the current D values for a specific client.
        
        Args:
            client_id: Client identifier
            
        Returns:
            List of D values for the client
        """
        if client_id not in self.client_data:
            return []
        return list(self.client_data[client_id]['D'])
    
    def reset(self) -> None:
        """
        Resets the internal state of the PRADA client defense.
        """
        super().reset() 
        
        self.client_data.clear()
        self.detected_clients.clear()
        self.current_client_id = None
        
        logger.info(f"{self.defense_name} state has been reset.")
        
    def reset_client(self, client_id: str) -> None:
        """
        Resets the state for a specific client.
        
        Args:
            client_id: Client identifier
        """
        if client_id in self.client_data:
            if client_id in self.detected_clients:
                self.detected_clients.remove(client_id)
            self._initialize_client_data(client_id)
            logger.info(f"Reset state for client {client_id}")