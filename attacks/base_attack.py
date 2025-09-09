"""
Base attack implementation.

This module provides a base implementation of the AttackInterface with common functionality
that can be reused by specific attack implementations.
"""

import logging
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Type
import torch
import json
import os
import numpy as np
from torch.utils.data import DataLoader

from attacks.interfaces.attack_interface import AttackInterface
from data.interfaces.data_interface import DatasetInterface
from simulators.benign_user import BenignUser
from models.base_model import BaseModel
from core.resource_manager import ResourceManager

logger = logging.getLogger(__name__)

class BaseAttack(AttackInterface):
    """
    Base class for all model stealing attacks with common functionality.
    
    This class implements common functionality for all attacks, such as
    query tracking, evaluation, and resource management.
    """
    
    def __init__(
        self,
        target_model: BaseModel,
        attack_name: str,
        substitute_model_class: Type[BaseModel],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: Optional[DataLoader] = None,
        distributed_attack_manager: Optional[Any] = None,
        device: str = None,
        benign_query_percentage: float = 0.0,
        benign_user_validation_loader: Optional[DataLoader] = None,
        data_handler: Optional[DatasetInterface] = None,
        experiment_config: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """
        Initialize the base attack.
        
        Args:
            target_model: The target model that is being attacked
            attack_name: Name of the attack
            substitute_model_class: The class of the model that is trained as a surrogate
            substitute_model_args: Arguments for the constructor of substitute_model_class
            initial_seed_loader: DataLoader with initial, unlabeled data points
            distributed_attack_manager: Manager for distributed attacks
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            benign_query_percentage: Percentage of queries to be made by benign users.
            benign_user_validation_loader: DataLoader for benign user validation.
            experiment_config: Full experiment configuration to check for dataset_generation phase
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.target_model = target_model
        self.attack_name = attack_name
        self.substitute_model_class = substitute_model_class
        self.substitute_model_args = substitute_model_args
        self.initial_seed_loader = initial_seed_loader
        self.distributed_attack_manager = distributed_attack_manager
        self.benign_query_percentage = benign_query_percentage
        self.benign_user_validation_loader = benign_user_validation_loader
        
        self.resource_manager = ResourceManager(preferred_device=device)
        self.device = self.resource_manager.get_device()

        self.feature_metadata = None
        if data_handler and hasattr(data_handler, 'get_feature_metadata'):
            self.feature_metadata = data_handler.get_feature_metadata()
            
        # Check if dataset generation is enabled
        self.dataset_generation_enabled = self._check_dataset_generation_enabled(experiment_config)
        logger.debug(f"Dataset generation enabled: {self.dataset_generation_enabled}")
        
        # Ensure device is included in substitute model args
        if 'device' not in self.substitute_model_args:
            self.substitute_model_args['device'] = str(self.device)
        
        # Initialize the stolen model
        self.stolen_model = self.substitute_model_class(**self.substitute_model_args)
        
        # Query tracking
        self.query_count = 0
        self.query_history = []
        self.adversarial_examples: List[Dict[str, Any]] = []
        self.store_query_history = kwargs.get('store_query_history', False)
        self.max_query_history = kwargs.get('max_query_history', sys.maxsize) 
        
        # NEW: Query sequence tracking for attack detection
        self.query_sequence_counter = 0
        
        # Performance metrics
        self.metrics = {}

        # Rolling history for online PCA/cluster features (align with live defense)
        # Only initialize if dataset generation is enabled
        if self.dataset_generation_enabled:
            self._flat_history: List[np.ndarray] = []
            self._cluster_assignments: List[int] = []
            self._kmeans_k_max: int = 8
            self._window_switch: int = 10

        if self.benign_query_percentage > 0 and self.benign_user_validation_loader is not None:
            self.benign_user = BenignUser(
                validation_loader=self.benign_user_validation_loader,
                target_model=self.target_model, # This will be wrapped by BenignModelWrapper inside BenignUser
                distributed_manager=self.distributed_attack_manager,
                device=str(self.device)
            )
        else:
            self.benign_user = None

    def _check_dataset_generation_enabled(self, experiment_config: Optional[Dict[str, Any]]) -> bool:
        """
        Checks if dataset generation phase is enabled in the experiment configuration.
        
        Args:
            experiment_config: Full experiment configuration
            
        Returns:
            True if dataset generation is enabled, False otherwise
        """
        if not experiment_config:
            return False
        
        phases = experiment_config.get('phases', {})
        dataset_gen_phase = phases.get('dataset_generation', {})
        
        # Check if the phase exists and is enabled
        return dataset_gen_phase.get('enabled', False)

    def _get_query_sequence_id(self) -> int:
        """
        Returns the next query sequence ID for tracking query patterns.
        
        Returns:
            Next sequence ID
        """
        self.query_sequence_counter += 1
        return self.query_sequence_counter

    def _get_client_id(self) -> str:
        """
        Returns the client ID for distributed attacks or 'local' for local attacks.
        
        Returns:
            Client ID string
        """
        if self.distributed_attack_manager and hasattr(self.distributed_attack_manager, 'get_client_id'):
            try:
                return self.distributed_attack_manager.get_client_id()
            except:
                return 'distributed_unknown'
        return 'local'

    def _compute_output_features(self, predictions: Optional[torch.Tensor], probabilities: Optional[torch.Tensor]) -> Dict[str, Any]:
        """
        Computes minimal output/logit-based features for a single-sample query.
        Returns empty dict if not computable.
        """
        feats: Dict[str, Any] = {}
        try:
            pred = predictions
            probs = probabilities
            # predicted class
            if pred is not None:
                if pred.dim() == 0 or (pred.dim() == 1 and pred.numel() == 1):
                    feats['predicted_class'] = int(pred.detach().cpu().item())
                elif pred.dim() == 2 and pred.size(0) == 1:
                    feats['predicted_class'] = int(torch.argmax(pred[0]).detach().cpu().item())
            # from probabilities
            if probs is not None and probs.dim() == 2 and probs.size(0) == 1:
                p = probs[0].detach().cpu()
                # normalize defensively
                p = torch.clamp(p, min=1e-12)
                p = p / p.sum()
                topk = torch.topk(p, k=min(2, p.numel()))
                feats['top1_prob'] = float(topk.values[0].item())
                feats['top1_class'] = int(topk.indices[0].item())
                if topk.values.numel() > 1:
                    feats['top2_prob'] = float(topk.values[1].item())
                    feats['margin'] = float((topk.values[0] - topk.values[1]).item())
                else:
                    feats['top2_prob'] = float(0.0)
                    feats['margin'] = float(topk.values[0].item())
                # entropy and energy
                feats['entropy'] = float(-(p * torch.log(p)).sum().item())
                feats['energy'] = float(-torch.logsumexp(torch.log(p), dim=0).item())
            return feats
        except Exception:
            return {}

    def _create_enhanced_query_entry(self, 
                                   inputs: torch.Tensor, 
                                   query_type: str, 
                                   query_time: float, 
                                   outputs_shape: Any, 
                                   distributed: bool = False) -> Dict[str, Any]:
        """
        Creates a query history entry. Features are only computed if dataset generation is enabled.
        
        Args:
            inputs: Input tensor
            query_type: Type of query
            query_time: Unused in minimal logging (kept for signature compatibility)
            outputs_shape: Unused in minimal logging (kept for signature compatibility)
            distributed: Unused in minimal logging (kept for signature compatibility)
            
        Returns:
            Query entry dictionary
        """
        entry = {
            'timestamp': time.time(),
            'client_id': self._get_client_id(),
            'attack_name': self.attack_name,
            'is_attack': not query_type.startswith('benign'),
            'query_type': query_type,
            'inputs': inputs.cpu().clone()
        }
            
        return entry

    def _add_features_to_entry(self, entry: Dict[str, Any], 
                              predictions: Optional[torch.Tensor], 
                              probabilities: Optional[torch.Tensor],
                              input_tensor: torch.Tensor) -> None:
        """
        Adds output features and cluster features to a query entry.
        Only called when dataset generation is enabled.
        
        Args:
            entry: Query entry dictionary to modify
            predictions: Model predictions
            probabilities: Model probabilities/confidences
            input_tensor: Input tensor for cluster features
        """
        # Add output features
        out_feats = self._compute_output_features(predictions, probabilities)
        if out_feats:
            entry['output_features'] = out_feats
        
        # Add online cluster features
        try:
            x_cpu = input_tensor.detach().cpu().numpy()
            flat = np.reshape(np.asarray(x_cpu, dtype=np.float32), (-1,))
            cluster_feats = self._update_and_compute_cluster_features(flat)
            if cluster_feats:
                entry.setdefault('features', {}).update(cluster_feats)
        except Exception:
            pass

    def _update_and_compute_cluster_features(self, flat_vec: np.ndarray) -> Dict[str, Any]:
        """
        Updates rolling flat history and computes PCA(2D)/KMeans-like cluster features
        based on all history so far, returning features for the current point.
        Mirrors the online logic used by defenses.
        Only called when dataset generation is enabled.
        """
        if not self.dataset_generation_enabled:
            return {}
            
        feats: Dict[str, Any] = {}
        try:
            # Update history
            try:
                self._flat_history.append(np.asarray(flat_vec, dtype=np.float32))
            except Exception:
                return {}
            if len(self._flat_history) > self.max_query_history:
                self._flat_history = self._flat_history[-self.max_query_history:]
                self._cluster_assignments = self._cluster_assignments[-self.max_query_history:]

            n = len(self._flat_history)
            if n == 0:
                return {}
            X = np.stack(self._flat_history, axis=0)
            mean_vec = np.mean(X, axis=0)
            Xc = X - mean_vec
            # PCA via SVD
            try:
                U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            except Exception:
                return {}
            comps = Vt[:2].T if Vt.shape[0] >= 2 else Vt.T
            Z = Xc.dot(comps) if comps.shape[1] == 2 else np.pad(Xc.dot(comps), ((0,0),(0, 2 - comps.shape[1])), mode='constant')

            # KMeans-like clustering in Z
            k = max(2, min(self._kmeans_k_max, n))
            rng = np.random.default_rng(0)
            init_idx = rng.choice(np.arange(n), size=k, replace=False)
            centroids = Z[init_idx].copy()
            for _ in range(5):
                dists = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
                assign = np.argmin(dists, axis=1)
                for j in range(k):
                    mj = assign == j
                    if np.any(mj):
                        centroids[j] = Z[mj].mean(axis=0)

            dists = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            nearest = np.argmin(dists, axis=1)
            min_dist = np.take_along_axis(dists, nearest[:, None], axis=1).squeeze(1)
            d_sorted = np.sort(dists, axis=1)
            second_dist = d_sorted[:, 1] if d_sorted.shape[1] > 1 else d_sorted[:, 0]

            # Switch features
            i = n - 1
            self._cluster_assignments.append(int(nearest[i]))
            if len(self._cluster_assignments) > self.max_query_history:
                self._cluster_assignments = self._cluster_assignments[-self.max_query_history:]
            last_switch = 1 if len(self._cluster_assignments) >= 2 and self._cluster_assignments[-1] != self._cluster_assignments[-2] else 0
            w = min(self._window_switch, len(self._cluster_assignments))
            window_switches = 0
            for t in range(1, w):
                if self._cluster_assignments[-t] != self._cluster_assignments[-t-1]:
                    window_switches += 1
            switch_rate = window_switches / float(w) if w > 0 else 0.0

            feats['pca_x'] = float(Z[i, 0])
            feats['pca_y'] = float(Z[i, 1])
            feats['cluster_id'] = int(nearest[i])
            feats['dist_to_centroid'] = float(min_dist[i])
            feats['second_dist'] = float(second_dist[i])
            feats['switch'] = int(last_switch)
            feats['switch_rate_w10'] = float(switch_rate)
            return feats
        except Exception:
            return {}
    
    def steal_model(self) -> BaseModel:
        """
        Executes the model stealing attack.
        
        Returns:
            The stolen model
        """
        logger.info(f"Starting {self.attack_name} attack...")
        start_time = time.time()
        
        try:
            # Perform the attack
            self._perform_attack()
            
            # Record execution time
            end_time = time.time()
            execution_time = end_time - start_time
            logger.info(f"{self.attack_name} completed in {execution_time:.2f} seconds with {self.query_count} queries.")
            
            # Update metrics
            self.metrics['execution_time'] = execution_time
            self.metrics['query_count'] = self.query_count
            
        except Exception as e:
            logger.exception(f"Error during {self.attack_name} attack: {e}")
            raise
        
        return self.stolen_model
    
    def _perform_attack(self) -> None:
        """
        Performs the actual attack.
        
        This method must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _perform_attack()")
    
    def query_target(self, inputs: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        original_attack_inputs = inputs
        num_original_attack_queries = original_attack_inputs.size(0)
        
        if num_original_attack_queries == 0:
            logger.debug(f"Attack '{self.attack_name}': query_target received 0 inputs. Returning None.")
            return None, None

        final_predictions: Optional[torch.Tensor] = None
        final_confidences: Optional[torch.Tensor] = None

        if self.benign_user is not None and self.benign_query_percentage > 0:
            attack_input_tensor_idx = 0
            collected_attack_predictions: List[torch.Tensor] = []
            collected_attack_confidences: List[Optional[torch.Tensor]] = []

            if self.benign_query_percentage >= 1.0:
                logger.info(
                    f"Attack '{self.attack_name}' in 'query_target': benign_query_percentage is "
                    f"{self.benign_query_percentage*100:.2f}%. Original attack inputs ({num_original_attack_queries}) will be ignored. "
                    f"An equivalent number of benign queries will be sent instead."
                )
                num_benign_to_send_in_schedule = num_original_attack_queries
                num_attack_to_send_in_schedule = 0
                query_types = ['benign'] * num_benign_to_send_in_schedule
            else:
                # Calculate total queries such that benign queries make up benign_query_percentage
                # N_total = N_attack / (1 - p_benign)
                num_total_queries_in_schedule = round(num_original_attack_queries / (1.0 - self.benign_query_percentage))
                num_benign_to_send_in_schedule = num_total_queries_in_schedule - num_original_attack_queries
                if num_benign_to_send_in_schedule < 0: 
                    num_benign_to_send_in_schedule = 0 # Should not happen if p_benign < 1.0
                
                num_attack_to_send_in_schedule = num_original_attack_queries
                query_types = ['attack'] * num_attack_to_send_in_schedule + ['benign'] * num_benign_to_send_in_schedule
                random.shuffle(query_types)

            logger.debug(
                f"Attack '{self.attack_name}' in 'query_target': Interleaving. "
                f"Original attacks: {num_original_attack_queries}, Scheduled benign: {num_benign_to_send_in_schedule}, "
                f"Scheduled attacks: {num_attack_to_send_in_schedule}, Total schedule: {len(query_types)}"
            )
            
            for query_idx, query_type in enumerate(query_types):
                query_processing_start_time = time.time()
                
                if query_type == 'attack':
                    if attack_input_tensor_idx < num_original_attack_queries:
                        current_input_sample = original_attack_inputs[attack_input_tensor_idx:attack_input_tensor_idx+1]
                        current_input_sample_device = self.resource_manager.to_device(current_input_sample)
                        
                        pred, conf = self.target_model.predict(current_input_sample_device, is_attacker_query=True)
                        
                        if pred is not None: collected_attack_predictions.append(pred)
                        collected_attack_confidences.append(conf if pred is not None else None) 
                        
                        self.query_count += 1
                        attack_input_tensor_idx += 1
                        
                        if self.store_query_history:
                            entry = self._create_enhanced_query_entry(
                                inputs=current_input_sample,
                                query_type='attack_interleaved',
                                query_time=time.time() - query_processing_start_time,
                                outputs_shape=pred.shape if pred is not None else 'None',
                                distributed=False
                            )
                            
                            # Only add features if dataset generation is enabled
                            if self.dataset_generation_enabled:
                                self._add_features_to_entry(entry, pred, conf, current_input_sample)
                                
                            self.query_history.append(entry)
                    else:
                        logger.warning(f"Attack '{self.attack_name}': Scheduled 'attack', but no original attack inputs left. Skipping.")
                        continue

                elif query_type == 'benign':
                    benign_sample_cpu = self.benign_user._get_next_batch(1) 
                    if benign_sample_cpu is not None and benign_sample_cpu.size(0) > 0:
                        benign_sample_device = self.resource_manager.to_device(benign_sample_cpu)
                        benign_pred, benign_conf = self.benign_user.target_model.predict(benign_sample_device, is_attacker_query=False) # is_attacker_query=False for benign
                        # self.query_count += 1
                        if self.store_query_history:
                            entry = self._create_enhanced_query_entry(
                                inputs=benign_sample_cpu,
                                query_type='benign_interleaved',
                                query_time=time.time() - query_processing_start_time,
                                outputs_shape=benign_pred.shape if benign_pred is not None else 'None',
                                distributed=False
                            )
                            
                            # Only add features if dataset generation is enabled
                            if self.dataset_generation_enabled:
                                self._add_features_to_entry(entry, benign_pred, benign_conf, benign_sample_cpu)
                                
                            self.query_history.append(entry)
                    else:
                        logger.warning(f"Attack '{self.attack_name}': Scheduled 'benign', but BenignUser failed to provide a sample. Skipping.")
                        continue
                
                if self.store_query_history and len(self.query_history) > self.max_query_history:
                    self.query_history = self.query_history[-self.max_query_history:]

            if collected_attack_predictions:
                final_predictions = torch.cat(collected_attack_predictions, dim=0)
                # Handle confidences carefully, as some might be None
                # Only concatenate if all entries in collected_attack_confidences are not None and list is not empty
                if all(c is not None for c in collected_attack_confidences) and collected_attack_confidences:
                     final_confidences = torch.cat([c for c in collected_attack_confidences if c is not None], dim=0)
                elif any(c is not None for c in collected_attack_confidences): # Some had confidences, some did not.
                     logger.warning(
                        f"Attack '{self.attack_name}': Not all processed attack queries had associated confidence scores. "
                        f"Collected {len(collected_attack_predictions)} predictions but only some had confidences. "
                        f"Final confidences will be None."
                    )
                     final_confidences = None
                # If no confidences were collected (all were None or list empty), final_confidences remains None

            if num_attack_to_send_in_schedule == 0 and num_original_attack_queries > 0 :
                logger.info(
                    f"Attack '{self.attack_name}': No attack queries were scheduled for the {num_original_attack_queries} original inputs "
                    f"due to benign_query_percentage={self.benign_query_percentage*100:.2f}%. Returning None for predictions/confidences."
                )
            
            return final_predictions, final_confidences

        else: # No benign interleaving (original behavior or benign_percentage is 0)
            inputs_device = self.resource_manager.to_device(original_attack_inputs)
            query_processing_start_time = time.time()
            predictions, confidences = self.target_model.predict(inputs_device, is_attacker_query=True)
            self.query_count += num_original_attack_queries # Increment by the batch size
            
            if self.store_query_history:
                # Create entry per-batch; also update rolling features with the whole batch
                entry = self._create_enhanced_query_entry(
                    inputs=original_attack_inputs,
                    query_type='attack_batch_direct',
                    query_time=time.time() - query_processing_start_time,
                    outputs_shape=predictions.shape if predictions is not None else 'None',
                    distributed=False
                )
                
                # Only add features if dataset generation is enabled
                if self.dataset_generation_enabled:
                    self._add_features_to_entry(entry, predictions, confidences, original_attack_inputs)
                    
                self.query_history.append(entry)
                if len(self.query_history) > self.max_query_history:
                    self.query_history = self.query_history[-self.max_query_history:]
            return predictions, confidences

    def query_target_distributed(self, inputs: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.distributed_attack_manager is None:
            logger.warning(
                f"Attack '{self.attack_name}': No distributed attack manager available for query_target_distributed. "
                f"Falling back to local query_target, which will perform interleaving if configured."
            )
            return self.query_target(inputs)

        original_attack_inputs = inputs
        num_original_attack_queries = original_attack_inputs.size(0)

        if num_original_attack_queries == 0:
            logger.debug(f"Attack '{self.attack_name}': query_target_distributed received 0 inputs. Returning None.")
            return None, None

        final_predictions: Optional[torch.Tensor] = None
        final_confidences: Optional[torch.Tensor] = None

        if self.benign_user is not None and self.benign_query_percentage > 0:
            attack_input_tensor_idx = 0
            collected_attack_predictions: List[torch.Tensor] = []
            collected_attack_confidences: List[Optional[torch.Tensor]] = []

            if self.benign_query_percentage >= 1.0:
                logger.info(
                    f"Attack '{self.attack_name}' in 'query_target_distributed': benign_query_percentage is "
                    f"{self.benign_query_percentage*100:.2f}%. Original attack inputs ({num_original_attack_queries}) will be ignored. "
                    f"An equivalent number of benign queries will be sent via distributed manager."
                )
                num_benign_to_send_in_schedule = num_original_attack_queries
                num_attack_to_send_in_schedule = 0
                query_types = ['benign'] * num_benign_to_send_in_schedule
            else:
                num_total_queries_in_schedule = round(num_original_attack_queries / (1.0 - self.benign_query_percentage))
                num_benign_to_send_in_schedule = num_total_queries_in_schedule - num_original_attack_queries
                if num_benign_to_send_in_schedule < 0:
                    num_benign_to_send_in_schedule = 0
                
                num_attack_to_send_in_schedule = num_original_attack_queries
                query_types = ['attack'] * num_attack_to_send_in_schedule + ['benign'] * num_benign_to_send_in_schedule
                random.shuffle(query_types)

            logger.info(
                f"Attack '{self.attack_name}' in 'query_target_distributed': Interleaving. "
                f"Original attacks: {num_original_attack_queries}, Scheduled benign: {num_benign_to_send_in_schedule}, "
                f"Scheduled attacks: {num_attack_to_send_in_schedule}, Total schedule: {len(query_types)}"
            )

            for query_idx, query_type in enumerate(query_types):
                query_processing_start_time = time.time()
                
                if query_type == 'attack':
                    if attack_input_tensor_idx < num_original_attack_queries:
                        current_input_sample = original_attack_inputs[attack_input_tensor_idx:attack_input_tensor_idx+1]
                        # Device transfer for the single sample before sending to distributed manager
                        current_input_sample_device = self.resource_manager.to_device(current_input_sample) 
                        
                        # Query using distributed manager FOR A SINGLE ATTACK SAMPLE
                        pred, conf = self.distributed_attack_manager.query(self.target_model, current_input_sample_device)
                        
                        if pred is not None: collected_attack_predictions.append(pred)
                        collected_attack_confidences.append(conf if pred is not None else None)
                        
                        self.query_count += 1 # Each call to distributed_attack_manager.query with 1 sample is 1 query
                        attack_input_tensor_idx += 1
                        
                        if self.store_query_history:
                            entry = self._create_enhanced_query_entry(
                                inputs=current_input_sample,
                                query_type='attack_interleaved',
                                query_time=time.time() - query_processing_start_time,
                                outputs_shape=pred.shape if pred is not None else 'None',
                                distributed=True
                            )
                            
                            # Only add features if dataset generation is enabled
                            if self.dataset_generation_enabled:
                                self._add_features_to_entry(entry, pred, conf, current_input_sample)
                                
                            self.query_history.append(entry)
                    else:
                        logger.warning(f"Attack '{self.attack_name}' (distributed): Scheduled 'attack', but no original inputs left. Skipping.")
                        continue


                elif query_type == 'benign':
                    benign_sample_cpu = self.benign_user._get_next_batch(1)
                    if benign_sample_cpu is not None and benign_sample_cpu.size(0) > 0:
                        benign_sample_device = self.resource_manager.to_device(benign_sample_cpu)
                        benign_pred, benign_conf = self.distributed_attack_manager.query(self.benign_user.target_model, benign_sample_device)
                        # self.query_count += 1 
                        if self.store_query_history:
                            entry = self._create_enhanced_query_entry(
                                inputs=benign_sample_cpu,
                                query_type='benign_distributed_interleaved',
                                query_time=time.time() - query_processing_start_time,
                                outputs_shape=benign_pred.shape if benign_pred is not None else 'None',
                                distributed=True
                            )
                            
                            # Only add features if dataset generation is enabled
                            if self.dataset_generation_enabled:
                                self._add_features_to_entry(entry, benign_pred, benign_conf, benign_sample_cpu)
                                
                            self.query_history.append(entry)
                    else:
                        logger.warning(f"Attack '{self.attack_name}' (distributed): Scheduled 'benign', but BenignUser failed to provide sample. Skipping.")
                        continue
                
                if self.store_query_history and len(self.query_history) > self.max_query_history:
                    self.query_history = self.query_history[-self.max_query_history:]

            if collected_attack_predictions:
                final_predictions = torch.cat(collected_attack_predictions, dim=0)
                valid_confs = [c for c in collected_attack_confidences if c is not None]
                if len(valid_confs) == len(collected_attack_predictions) and valid_confs: # Ensure all had confs and list is not empty
                    final_confidences = torch.cat(valid_confs, dim=0)
                elif any(c is not None for c in collected_attack_confidences): # Some had confidences, some did not.
                    logger.warning(
                        f"Attack '{self.attack_name}' (distributed): Not all processed attack queries had associated confidence scores. "
                        f"Collected {len(collected_attack_predictions)} predictions but only some had confidences. "
                        f"Final confidences will be None."
                    )
                    final_confidences = None
            
            if num_attack_to_send_in_schedule == 0 and num_original_attack_queries > 0:
                 logger.info(
                    f"Attack '{self.attack_name}' (distributed): No attack queries were scheduled for {num_original_attack_queries} original inputs "
                    f"due to benign_query_percentage={self.benign_query_percentage*100:.2f}%. Returning None."
                )

            return final_predictions, final_confidences

        else: 
            if num_original_attack_queries == 0:
                return None, None

            inputs_device = self.resource_manager.to_device(original_attack_inputs)
            query_processing_start_time = time.time()
            predictions, confidences = self.distributed_attack_manager.query(self.target_model, inputs_device)
            self.query_count += num_original_attack_queries 
            
            if self.store_query_history:
                entry = self._create_enhanced_query_entry(
                    inputs=original_attack_inputs,
                    query_type='attack_batch_distributed',
                    query_time=time.time() - query_processing_start_time,
                    outputs_shape=predictions.shape if predictions is not None else 'None',
                    distributed=True
                )
                
                # Only add features if dataset generation is enabled
                if self.dataset_generation_enabled:
                    self._add_features_to_entry(entry, predictions, confidences, original_attack_inputs)
                    
                self.query_history.append(entry)
                if len(self.query_history) > self.max_query_history:
                    self.query_history = self.query_history[-self.max_query_history:]
            return predictions, confidences

    def evaluate_attack(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluates the attack by comparing the stolen model to the target model.
        
        Args:
            test_loader: DataLoader with test data
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating {self.attack_name} attack...")
        
        if self.stolen_model is None:
            raise ValueError("No stolen model available. Run the attack first.")
        
        # Evaluate stolen model accuracy
        stolen_accuracy = self.stolen_model.evaluate(test_loader)
        
        # Evaluate target model accuracy
        target_accuracy = self.target_model.evaluate(test_loader)
        
        # Calculate agreement between models
        agreement = self._calculate_model_agreement(test_loader)
        
        # Calculate relative accuracy
        relative_accuracy = (stolen_accuracy / target_accuracy) * 100 if target_accuracy > 0 else 0
        
        # Store metrics
        metrics = {
            'stolen_model_accuracy': stolen_accuracy,
            'target_model_accuracy': target_accuracy,
            'model_agreement': agreement,
            'relative_accuracy': relative_accuracy,
            'query_count': self.query_count
        }
        
        self.metrics.update(metrics)
        
        logger.info(f"Evaluation results: Stolen model accuracy: {stolen_accuracy:.2f}%, "
                   f"Target model accuracy: {target_accuracy:.2f}%, "
                   f"Model agreement: {agreement:.2f}%, "
                   f"Relative accuracy: {relative_accuracy:.2f}%")
        
        return metrics
    
    def _calculate_model_agreement(self, test_loader: DataLoader) -> float:
        """
        Calculates the agreement between the stolen model and the target model.
        
        Args:
            test_loader: DataLoader with test data
            
        Returns:
            Agreement percentage
        """
        if self.stolen_model is None:
            return 0.0
        
        total_samples = 0
        agreement_count = 0
        
        for batch in test_loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                inputs = batch[0]
            else:
                inputs = batch
            
            inputs_device = self.resource_manager.to_device(inputs)
            
            # Get predictions from both models
            target_preds, _ = self.target_model.predict(inputs_device, is_attacker_query=False)
            stolen_preds, _ = self.stolen_model.predict(inputs_device) # Assuming stolen_model also expects device inputs
            
            # Ensure predictions are on CPU for comparison if they aren't already
            if isinstance(target_preds, torch.Tensor): target_preds = target_preds.cpu()
            if isinstance(stolen_preds, torch.Tensor): stolen_preds = stolen_preds.cpu()

            # Count agreements
            agreement_count += (target_preds == stolen_preds).sum().item()
            total_samples += inputs.size(0) # Use original input size before potential device move
        
        # Calculate agreement percentage
        agreement_percentage = (agreement_count / total_samples) * 100 if total_samples > 0 else 0
        
        return agreement_percentage
    
    def get_stolen_model(self) -> BaseModel:
        """
        Returns the stolen model instance.
        
        Returns:
            The stolen model.
        """
        if self.stolen_model is None:
            raise ValueError("No stolen model available. Run the attack first.")
        return self.stolen_model
    
    def get_query_count(self) -> int:
        """
        Returns the number of queries made to the target model.
        
        Returns:
            Number of queries
        """
        return self.query_count
    
    def get_query_history(self) -> List[Dict[str, Any]]:
        """
        Returns the history of queries made to the target model, if stored.
        
        Returns:
            List of query information dictionaries.
        """
        if not self.store_query_history:
            logger.warning(f"Query history was not stored for attack {self.attack_name}. "
                           f"Set 'store_query_history=True' in attack args to enable.")
        return self.query_history

    def get_adversarial_examples(self) -> List[Dict[str, Any]]:
        """
        Returns the list of generated adversarial examples.
        
        Returns:
            List of dictionaries with adversarial example information
        """
        return self.adversarial_examples
    
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Returns information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        return {
            'attack_name': self.attack_name,
            'target_model': self.target_model.get_model_info().get('model_name', 'Unknown'),
            'substitute_model': self.substitute_model_class.__name__,
            'query_count': self.query_count,
            'metrics': self.metrics,
            'device': str(self.device)
        }
    
    def store_adversarial_example(
        self,
        original_image: torch.Tensor,
        adversarial_image: torch.Tensor,
        creation_time_prediction: int,
        original_class: Optional[int] = None,
        target_class: Optional[int] = None,
        **additional_info
    ) -> None:
        """
        Store information about an adversarial example in the query history.
        
        Args:
            original_image: The original image tensor
            adversarial_image: The adversarial example tensor
            creation_time_prediction: The prediction of the substitute model at creation time
            original_class: The original class of the image (if known)
            target_class: The target class for the adversarial example (if applicable)
            **additional_info: Additional information to store
        """
        if not hasattr(self, 'store_query_history') or not self.store_query_history:
            logger.warning("Query history storage is disabled. Cannot store adversarial example info.")
            return
        
        if not hasattr(self, 'query_history'):
            logger.warning("No query_history attribute found. Cannot store adversarial example info.")
            return
        
        # Create entry for the adversarial example with enhanced metadata
        query_info = {
            'timestamp': time.time(),
            'query_sequence_id': self._get_query_sequence_id(),
            'client_id': self._get_client_id(),
            'attack_name': self.attack_name,
            'is_attack': True,
            'original_image': original_image.cpu().clone() if original_image is not None else None,
            'adversarial_image': adversarial_image.cpu().clone() if adversarial_image is not None else None,
            'creation_time_prediction': creation_time_prediction,
            'original_class': original_class,
            'target_class': target_class,
            'query_type': 'adversarial_example',
            'distributed': False,
            **additional_info
        }
        
        self.adversarial_examples.append(query_info)
        
        # Limit history size if applicable
        if hasattr(self, 'max_query_history') and len(self.adversarial_examples) > self.max_query_history:
            self.adversarial_examples = self.adversarial_examples[-self.max_query_history:]
        
        logger.debug("Stored adversarial example information in query history.")

    def export_query_history_for_ml(self, output_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Exports a minimal ML-ready dataset from the stored query history.
        
        Args:
            output_path: JSON path to save the dataset; a sibling '<name>_tensors' dir will hold .npy tensors
        """
        if not self.store_query_history:
            logger.warning(f"Query history was not stored for attack {self.attack_name}. Set 'store_query_history=True'.")
            return {}
        if not self.query_history:
            logger.warning(f"No query history available for attack {self.attack_name}.")
            return {}
        if not output_path:
            raise ValueError("output_path is required to export tensors and dataset JSON.")

        # Build minimal dataset
        dataset: Dict[str, Any] = {
            'metadata': {
                'attack_name': self.attack_name,
                'total_queries': len(self.query_history),
                'export_timestamp': time.time(),
                'format': 'json+npy_files'
            },
            'labels': [],          # list of dicts: {is_attack, attack_name, client_id, query_type, timestamp}
            'inputs': []           # list of {'file_path': str} or None
        }

        # Prepare output dirs
        if output_path.endswith(os.sep) or os.path.splitext(output_path)[1] == '' or (os.path.exists(output_path) and os.path.isdir(output_path)):
            out_dir = output_path.rstrip(os.sep)
            json_path = os.path.join(out_dir, 'dataset.json')
            tensors_dir = os.path.join(out_dir, 'tensors')
        else:
            out_dir = os.path.dirname(output_path)
            base_name = os.path.splitext(os.path.basename(output_path))[0]
            json_path = output_path
            tensors_dir = os.path.join(out_dir, f'{base_name}_tensors')
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(tensors_dir, exist_ok=True)

        # Write tensors and labels
        idx = 0
        flat_vectors: List[np.ndarray] = []
        for q in self.query_history:
            dataset['labels'].append({
                'is_attack': bool(q.get('is_attack', False)),
                'attack_name': q.get('attack_name', 'unknown'),
                'client_id': q.get('client_id', 'unknown'),
                'query_type': q.get('query_type', 'unknown'),
                'timestamp': float(q.get('timestamp', 0.0))
            })

            t = q.get('inputs')
            # Collect flat vectors for PCA/Clustering (best-effort)
            try:
                if isinstance(t, torch.Tensor):
                    arr = t.detach().cpu().numpy()
                else:
                    arr = np.asarray(t) if t is not None else None
                if arr is not None:
                    flat = arr.reshape(-1).astype(np.float32)
                    flat_vectors.append(flat)
                else:
                    flat_vectors.append(None)
            except Exception:
                flat_vectors.append(None)

            # Persist tensor to file
            if isinstance(t, torch.Tensor):
                file_path = os.path.join(tensors_dir, f'tensor_{idx:06d}.npy')
                np.save(file_path, t.detach().cpu().numpy())
                dataset['inputs'].append({'file_path': file_path})
                idx += 1
            elif isinstance(t, np.ndarray):
                file_path = os.path.join(tensors_dir, f'tensor_{idx:06d}.npy')
                np.save(file_path, t)
                dataset['inputs'].append({'file_path': file_path})
                idx += 1
            elif t is None:
                dataset['inputs'].append(None)
            else:
                # Try to coerce to numpy
                try:
                    arr2 = np.asarray(t)
                    file_path = os.path.join(tensors_dir, f'tensor_{idx:06d}.npy')
                    np.save(file_path, arr2)
                    dataset['inputs'].append({'file_path': file_path})
                    idx += 1
                except Exception:
                    dataset['inputs'].append(None)

        # Prefer per-query online features
        features: List[Dict[str, Any]] = []
        any_online = any('features' in q for q in self.query_history)
        if any_online:
            for q in self.query_history:
                f = q.get('features', {})
                features.append(dict(f))
        else:
            logger.error(
                "No online per-query cluster/trajectory features captured in query history; "
                "Features will be empty for all entries."
            )
            features = [{} for _ in self.query_history]
        dataset['features'] = features

        # Merge output/logit features (if any) into per-sample features
        try:
            for i, q in enumerate(self.query_history):
                of = q.get('output_features')
                if of and i < len(features):
                    dataset['features'][i].update(of)
        except Exception:
            pass

        # Write JSON
        with open(json_path, 'w') as f:
            json.dump(dataset, f, indent=2)

        logger.info(f"Exported minimal dataset to {json_path} and tensors to {tensors_dir}")
        return dataset


