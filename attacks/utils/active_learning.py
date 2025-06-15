"""
Active Learning components for the DataFree Attack.

This module implements various active learning strategies for selecting
the most informative samples for model stealing attacks.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Union
from sklearn.metrics.pairwise import euclidean_distances
import logging

logger = logging.getLogger(__name__)


class DFALSelector:
    """
    Decision Boundary Active Learning (DFAL) selector.
    
    Selects samples that are close to the decision boundary of the substitute model,
    as these are typically the most informative for improving the model.
    """
    
    def __init__(self, uncertainty_method: str = "entropy", temperature: float = 1.0):
        """
        Initialize the DFAL selector.
        
        Args:
            uncertainty_method: Method to measure uncertainty ("entropy", "margin", "confidence")
            temperature: Temperature for softmax (higher = more uncertain)
        """
        self.uncertainty_method = uncertainty_method.lower()
        self.temperature = temperature
        
        if self.uncertainty_method not in ["entropy", "margin", "confidence"]:
            raise ValueError(f"Unknown uncertainty method: {uncertainty_method}")
        
        logger.info(f"DFAL Selector initialized with method={uncertainty_method}, temperature={temperature}")
    
    def select_samples(self, candidate_pool: torch.Tensor, substitute_model, 
                      k: int, batch_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select k samples with highest uncertainty from the candidate pool.
        
        Args:
            candidate_pool: Pool of candidate samples
            substitute_model: Current substitute model
            k: Number of samples to select
            batch_size: Batch size for processing
            
        Returns:
            Tuple of (selected_samples, uncertainty_scores)
        """
        if k <= 0:
            return torch.empty(0, *candidate_pool.shape[1:]), torch.empty(0)
        
        if candidate_pool.size(0) <= k:
            logger.warning(f"Candidate pool size ({candidate_pool.size(0)}) <= k ({k}). Returning all candidates.")
            uncertainties = self._compute_uncertainties(candidate_pool, substitute_model, batch_size)
            return candidate_pool, uncertainties
        
        logger.debug(f"Computing uncertainties for {candidate_pool.size(0)} candidates using {self.uncertainty_method}")
        
        # Compute uncertainties for all candidates
        uncertainties = self._compute_uncertainties(candidate_pool, substitute_model, batch_size)
        
        # Select top k samples with highest uncertainty
        _, top_indices = torch.topk(uncertainties, k, largest=True)
        selected_samples = candidate_pool[top_indices]
        selected_uncertainties = uncertainties[top_indices]
        
        logger.debug(f"Selected {k} samples with uncertainty range: "
                    f"[{selected_uncertainties.min():.4f}, {selected_uncertainties.max():.4f}]")
        
        return selected_samples, selected_uncertainties
    
    def _compute_uncertainties(self, samples: torch.Tensor, substitute_model, 
                              batch_size: int = 256) -> torch.Tensor:
        """
        Compute uncertainty scores for all samples.
        
        Args:
            samples: Input samples
            substitute_model: Substitute model to evaluate
            batch_size: Batch size for processing
            
        Returns:
            Uncertainty scores for each sample
        """
        substitute_model.model.eval()
        uncertainties = []
        
        with torch.no_grad():
            for i in range(0, samples.size(0), batch_size):
                batch = samples[i:i + batch_size]
                batch = batch.to(substitute_model.device)
                
                # Get model predictions
                logits = substitute_model.model(batch)
                
                # Apply temperature scaling
                if self.temperature != 1.0:
                    logits = logits / self.temperature
                
                # Compute probabilities
                probs = F.softmax(logits, dim=1)
                
                # Compute uncertainty based on selected method
                if self.uncertainty_method == "entropy":
                    # Higher entropy = higher uncertainty
                    batch_uncertainties = self._compute_entropy(probs)
                elif self.uncertainty_method == "margin":
                    # Lower margin = higher uncertainty
                    batch_uncertainties = self._compute_margin_uncertainty(probs)
                elif self.uncertainty_method == "confidence":
                    # Lower confidence = higher uncertainty
                    batch_uncertainties = self._compute_confidence_uncertainty(probs)
                
                uncertainties.append(batch_uncertainties.cpu())
        
        return torch.cat(uncertainties, dim=0)
    
    def _compute_entropy(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute entropy-based uncertainty."""
        # Avoid log(0) by adding small epsilon
        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=1)
        return entropy
    
    def _compute_margin_uncertainty(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute margin-based uncertainty (difference between top 2 predictions)."""
        sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
        margin = sorted_probs[:, 0] - sorted_probs[:, 1]
        # Return negative margin so higher uncertainty = higher value
        return -margin
    
    def _compute_confidence_uncertainty(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute confidence-based uncertainty."""
        max_probs, _ = torch.max(probs, dim=1)
        # Return negative confidence so higher uncertainty = higher value
        return -max_probs


class KCenterSelector:
    """
    K-Center diversity selector.
    
    Selects diverse samples using the k-center algorithm to maximize
    the minimum distance between selected samples.
    """
    
    def __init__(self, distance_metric: str = "euclidean", feature_extractor=None):
        """
        Initialize the K-Center selector.
        
        Args:
            distance_metric: Distance metric to use ("euclidean", "cosine")
            feature_extractor: Optional feature extractor for computing distances
        """
        self.distance_metric = distance_metric.lower()
        self.feature_extractor = feature_extractor
        
        if self.distance_metric not in ["euclidean", "cosine"]:
            raise ValueError(f"Unknown distance metric: {distance_metric}")
        
        logger.info(f"K-Center Selector initialized with metric={distance_metric}")
    
    def select_diverse_samples(self, candidates: torch.Tensor, k: int, 
                              already_selected: Optional[torch.Tensor] = None,
                              batch_size: int = 256) -> Tuple[torch.Tensor, List[int]]:
        """
        Select k diverse samples using the k-center algorithm.
        
        Args:
            candidates: Candidate samples to select from
            k: Number of samples to select
            already_selected: Previously selected samples (optional)
            batch_size: Batch size for feature extraction
            
        Returns:
            Tuple of (selected_samples, selected_indices)
        """
        if k <= 0:
            return torch.empty(0, *candidates.shape[1:]), []
        
        if candidates.size(0) <= k:
            logger.warning(f"Candidate pool size ({candidates.size(0)}) <= k ({k}). Returning all candidates.")
            return candidates, list(range(candidates.size(0)))
        
        logger.debug(f"Selecting {k} diverse samples from {candidates.size(0)} candidates")
        
        # Extract features for distance computation
        candidate_features = self._extract_features(candidates, batch_size)
        
        # Initialize with already selected samples if provided
        if already_selected is not None and already_selected.size(0) > 0:
            selected_features = self._extract_features(already_selected, batch_size)
        else:
            selected_features = torch.empty(0, candidate_features.size(1))
        
        selected_indices = []
        
        for i in range(k):
            if selected_features.size(0) == 0:
                # First selection: choose randomly or use a heuristic
                next_idx = torch.randint(0, candidates.size(0), (1,)).item()
            else:
                # Find the candidate that maximizes minimum distance to selected samples
                next_idx = self._find_farthest_sample(candidate_features, selected_features, selected_indices)
            
            selected_indices.append(next_idx)
            
            # Add the selected sample's features to the selected set
            new_feature = candidate_features[next_idx:next_idx+1]
            selected_features = torch.cat([selected_features, new_feature], dim=0)
        
        selected_samples = candidates[selected_indices]
        
        logger.debug(f"Selected {len(selected_indices)} diverse samples")
        return selected_samples, selected_indices
    
    def _extract_features(self, samples: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """
        Extract features from samples for distance computation.
        
        Args:
            samples: Input samples
            batch_size: Batch size for processing
            
        Returns:
            Feature representations
        """
        if self.feature_extractor is not None:
            # Use provided feature extractor
            features = []
            self.feature_extractor.eval()
            
            with torch.no_grad():
                for i in range(0, samples.size(0), batch_size):
                    batch = samples[i:i + batch_size]
                    batch_features = self.feature_extractor(batch)
                    features.append(batch_features.cpu())
            
            return torch.cat(features, dim=0)
        else:
            # Use flattened raw features
            return samples.view(samples.size(0), -1)
    
    def _find_farthest_sample(self, candidate_features: torch.Tensor, 
                             selected_features: torch.Tensor, 
                             selected_indices: List[int]) -> int:
        """
        Find the candidate sample that is farthest from all selected samples.
        
        Args:
            candidate_features: Features of all candidates
            selected_features: Features of already selected samples
            selected_indices: Indices of already selected samples
            
        Returns:
            Index of the farthest sample
        """
        # Create mask for unselected candidates
        unselected_mask = torch.ones(candidate_features.size(0), dtype=torch.bool)
        unselected_mask[selected_indices] = False
        unselected_features = candidate_features[unselected_mask]
        unselected_indices = torch.where(unselected_mask)[0]
        
        if unselected_features.size(0) == 0:
            raise ValueError("No unselected candidates available")
        
        # Compute distances between unselected and selected samples
        if self.distance_metric == "euclidean":
            distances = self._compute_euclidean_distances(unselected_features, selected_features)
        elif self.distance_metric == "cosine":
            distances = self._compute_cosine_distances(unselected_features, selected_features)
        
        # Find minimum distance to selected samples for each unselected sample
        min_distances, _ = torch.min(distances, dim=1)
        
        # Select the sample with maximum minimum distance
        farthest_idx_in_unselected = torch.argmax(min_distances)
        farthest_idx = unselected_indices[farthest_idx_in_unselected].item()
        
        return farthest_idx
    
    def _compute_euclidean_distances(self, features1: torch.Tensor, 
                                   features2: torch.Tensor) -> torch.Tensor:
        """Compute pairwise Euclidean distances."""
        # Use broadcasting to compute pairwise distances
        # features1: (n1, d), features2: (n2, d)
        # result: (n1, n2)
        diff = features1.unsqueeze(1) - features2.unsqueeze(0)  # (n1, n2, d)
        distances = torch.norm(diff, dim=2)  # (n1, n2)
        return distances
    
    def _compute_cosine_distances(self, features1: torch.Tensor, 
                                features2: torch.Tensor) -> torch.Tensor:
        """Compute pairwise cosine distances."""
        # Normalize features
        features1_norm = F.normalize(features1, p=2, dim=1)
        features2_norm = F.normalize(features2, p=2, dim=1)
        
        # Compute cosine similarity
        cosine_sim = torch.mm(features1_norm, features2_norm.t())
        
        # Convert to distance (1 - similarity)
        cosine_dist = 1 - cosine_sim
        return cosine_dist


class CombinedActiveLearner:
    """
    Combined active learning strategy that uses both DFAL and K-Center selection.
    
    First applies DFAL to find uncertain samples, then applies K-Center to
    select diverse samples from the uncertain ones.
    """
    
    def __init__(self, dfal_selector: DFALSelector, kcenter_selector: KCenterSelector,
                 dfal_multiplier: float = 2.0):
        """
        Initialize the combined active learner.
        
        Args:
            dfal_selector: DFAL selector instance
            kcenter_selector: K-Center selector instance
            dfal_multiplier: Multiplier for DFAL selection (select more candidates for diversity)
        """
        self.dfal_selector = dfal_selector
        self.kcenter_selector = kcenter_selector
        self.dfal_multiplier = dfal_multiplier
        
        logger.info(f"Combined Active Learner initialized with DFAL multiplier={dfal_multiplier}")
    
    def select_samples(self, candidate_pool: torch.Tensor, substitute_model, 
                      k: int, already_selected: Optional[torch.Tensor] = None,
                      batch_size: int = 256) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        Select k samples using combined DFAL + K-Center strategy.
        
        Args:
            candidate_pool: Pool of candidate samples
            substitute_model: Current substitute model
            k: Number of samples to select
            already_selected: Previously selected samples (optional)
            batch_size: Batch size for processing
            
        Returns:
            Tuple of (selected_samples, uncertainty_scores, selected_indices)
        """
        if k <= 0:
            return torch.empty(0, *candidate_pool.shape[1:]), torch.empty(0), []
        
        # Step 1: Use DFAL to select uncertain samples
        dfal_k = min(int(k * self.dfal_multiplier), candidate_pool.size(0))
        dfal_candidates, uncertainties = self.dfal_selector.select_samples(
            candidate_pool, substitute_model, dfal_k, batch_size
        )
        
        logger.debug(f"DFAL selected {dfal_candidates.size(0)} uncertain candidates")
        
        # Step 2: Use K-Center to select diverse samples from uncertain ones
        if dfal_candidates.size(0) <= k:
            # If DFAL didn't return enough candidates, return all
            final_samples = dfal_candidates
            final_uncertainties = uncertainties
            final_indices = list(range(dfal_candidates.size(0)))
        else:
            # Apply K-Center selection
            diverse_samples, diverse_indices = self.kcenter_selector.select_diverse_samples(
                dfal_candidates, k, already_selected, batch_size
            )
            
            final_samples = diverse_samples
            final_uncertainties = uncertainties[diverse_indices]
            final_indices = diverse_indices
        
        logger.debug(f"Combined selection returned {final_samples.size(0)} samples")
        
        return final_samples, final_uncertainties, final_indices


def create_active_learner(method: str, **kwargs) -> Union[DFALSelector, KCenterSelector, CombinedActiveLearner]:
    """
    Factory function to create active learning selectors.
    
    Args:
        method: Active learning method ("dfal", "kcenter", "dfal_kcenter")
        **kwargs: Additional arguments for the selector
        
    Returns:
        Active learning selector instance
    """
    method = method.lower()
    
    if method == "dfal":
        return DFALSelector(**kwargs)
    elif method == "kcenter":
        return KCenterSelector(**kwargs)
    elif method == "dfal_kcenter":
        # Create combined selector
        dfal_kwargs = {k: v for k, v in kwargs.items() if k in ["uncertainty_method", "temperature"]}
        kcenter_kwargs = {k: v for k, v in kwargs.items() if k in ["distance_metric", "feature_extractor"]}
        combined_kwargs = {k: v for k, v in kwargs.items() if k in ["dfal_multiplier"]}
        
        dfal_selector = DFALSelector(**dfal_kwargs)
        kcenter_selector = KCenterSelector(**kcenter_kwargs)
        
        return CombinedActiveLearner(dfal_selector, kcenter_selector, **combined_kwargs)
    else:
        raise ValueError(f"Unknown active learning method: {method}")

