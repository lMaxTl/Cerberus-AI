"""
DataFree Attack implementation.

This module provides an implementation of a DataFree Model Stealing Attack that combines
synthetic data generation, active learning, and adversarial augmentation.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd
import random
import time
import logging
from typing import Any, Dict, List, Optional, Type, Tuple
from pathlib import Path

from attacks.base_attack import BaseAttack
from models.interfaces.model_interface import ModelInterface
from core.registry import attack_registry
from attacks.utils.active_learning import create_active_learner
from attacks.utils.adversarial_augmentation import create_adversarial_augmenter
from attacks.datafree.ereno.sample_generator import BatchSampleGenerator
from attacks.datafree.ereno.data_structures import DatasetConfig
from attacks.utils.active_learning import CombinedActiveLearner
from attacks.utils.active_learning import KCenterSelector
from attacks.utils.active_learning import DFALSelector

logger = logging.getLogger(__name__)


class QueryBudgetManager:
    """
    Manages the query budget for the DataFree attack.
    """
    
    def __init__(self, total_budget: int, seed_percentage: float = 0.1):
        """
        Initialize the query budget manager.
        
        Args:
            total_budget: Total number of queries allowed
            seed_percentage: Percentage of budget to use for seed data
        """
        self.total_budget = total_budget
        self.seed_percentage = seed_percentage
        self.seed_budget = int(total_budget * seed_percentage)
        self.used_queries = 0
        self.seed_queries_used = 0
        
        logger.info(f"Query Budget Manager initialized: Total={total_budget}, "
                   f"Seed={self.seed_budget}, Remaining={self.remaining_budget}")
    
    @property
    def remaining_budget(self) -> int:
        """Get remaining query budget."""
        return self.total_budget - self.used_queries
    
    @property
    def remaining_seed_budget(self) -> int:
        """Get remaining seed query budget."""
        return self.seed_budget - self.seed_queries_used
    
    def can_make_queries(self, num_queries: int, is_seed: bool = False) -> bool:
        """
        Check if we can make the specified number of queries.
        
        Args:
            num_queries: Number of queries to check
            is_seed: Whether these are seed queries
            
        Returns:
            True if queries can be made, False otherwise
        """
        if is_seed:
            return self.remaining_seed_budget >= num_queries
        return self.remaining_budget >= num_queries
    
    def use_queries(self, num_queries: int, is_seed: bool = False) -> None:
        """
        Record that queries have been used.
        
        Args:
            num_queries: Number of queries used
            is_seed: Whether these were seed queries
        """
        self.used_queries += num_queries
        if is_seed:
            self.seed_queries_used += num_queries
        
        logger.debug(f"Used {num_queries} queries ({'seed' if is_seed else 'regular'}). "
                    f"Remaining: {self.remaining_budget}")


class SyntheticDataGenerator:
    """
    Generates synthetic data for the DataFree attack.
    """
    
    def __init__(self, data_type: str, target_model_info: Dict[str, Any], 
                 device: torch.device, seed: Optional[int] = None):
        """
        Initialize the synthetic data generator.
        
        Args:
            data_type: Type of data to generate ('mnist', 'ereno', etc.)
            target_model_info: Information about the target model
            device: Device to use for generation
            seed: Random seed for reproducibility
        """
        self.data_type = data_type.lower()
        self.target_model_info = target_model_info
        self.seed = seed
        self.device = device
        
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
        
        # Get data shape and range from model info
        self.input_shape = target_model_info.get('input_shape', (1, 28, 28))
        self.data_range = target_model_info.get('data_range', (0.0, 1.0))
        self.num_classes = target_model_info.get('output_classes', 10)
        
        logger.info(f"Synthetic Data Generator initialized for {data_type}: "
                   f"shape={self.input_shape}, range={self.data_range}, "
                   f"classes={self.num_classes}")
    
    def generate_dataset(self, size: int, 
                        distribution: Optional[Dict[str, float]] = None) -> torch.Tensor:
        """
        Generate a synthetic dataset.
        
        Args:
            size: Number of samples to generate
            distribution: Optional class distribution
            
        Returns:
            Tensor of synthetic data samples
        """
        if self.data_type == 'mnist':
            return self._generate_mnist_like_data(size)
        elif self.data_type == 'ereno':
            return self._generate_ereno_like_data(size, distribution)
        else:
            raise ValueError(f"Unsupported data type: {self.data_type}")
    
    def _generate_mnist_like_data(self, size: int) -> torch.Tensor:
        """Generate MNIST-like synthetic data."""
        raise NotImplementedError("MNIST-like data generation is not implemented yet.")
    
    def _generate_ereno_like_data(self, size: int, 
                                 distribution: Optional[Dict[str, float]] = None) -> torch.Tensor:
        """Generate ERENO-like tabular data."""
        ereno_config = DatasetConfig.default()
        # Use the seed from the SyntheticDataGenerator instance
        generator = BatchSampleGenerator(ereno_config, self.seed) 

        try:
            if distribution:
                invalid_classes = [cls for cls in distribution.keys() if cls not in ereno_config.class_labels]
                if invalid_classes:
                    raise ValueError(f"Invalid class distribution: {distribution}. Valid classes are {ereno_config.class_labels}")
                raw_dataset = generator.generate_balanced_dataset(size, distribution)
            else:
                raw_dataset = generator.generate_balanced_dataset(size)
        except Exception as e:
            logger.error(f"Error during ERENO-like data generation: {e}")
            raise
        
        if not raw_dataset:
            raise ValueError("Generated dataset is empty. Check ERENO configuration and generation parameters.")

        df = pd.DataFrame(raw_dataset)

        numerical_feature_names = list(ereno_config.numerical_features.keys())
        categorical_feature_names = list(ereno_config.categorical_features.keys())
        
        all_expected_features = numerical_feature_names + categorical_feature_names
        for col in all_expected_features:
            if col not in df.columns:
                logger.warning(f"Feature '{col}' from ERENO config not found in generated batch. Adding as NaN.")
                df[col] = np.nan 

        ohe_categories = []
        for cat_feature_name in categorical_feature_names:
            categories_from_config_entry = ereno_config.categorical_features.get(cat_feature_name)
            
            current_feature_cats_list = []
            if isinstance(categories_from_config_entry, dict) and 'values' in categories_from_config_entry:
                current_feature_cats_list = categories_from_config_entry['values']
            elif isinstance(categories_from_config_entry, list): # If it's directly a list
                current_feature_cats_list = categories_from_config_entry
            else:
                logger.warning(
                    f"Categorical feature '{cat_feature_name}' has unexpected category structure in DatasetConfig: {categories_from_config_entry}. "
                    f"Type: {type(categories_from_config_entry)}. Attempting to infer from current batch data."
                )
                if cat_feature_name in df.columns:
                    current_feature_cats_list = df[cat_feature_name].dropna().unique().tolist()
                else:
                    logger.warning(f"Column '{cat_feature_name}' not in DataFrame, cannot infer categories.")
                    current_feature_cats_list = []


            if not current_feature_cats_list: 
                placeholder_category = f"__MISSING_OR_EMPTY_{cat_feature_name}__"
                logger.warning(
                    f"No categories defined or inferred for feature '{cat_feature_name}'. "
                    f"Using a placeholder category ('{placeholder_category}') to prevent OneHotEncoder error. "
                    f"This might lead to unexpected behavior or incorrect feature dimensions. Ensure this category is also in df if column exists."
                )
                current_feature_cats_list = [placeholder_category]
                # If the column exists and we add a placeholder, ensure it's present for OHE to see.
                # This is tricky if the column was all NaN. OHE's handle_unknown might be better.
                # For now, providing a non-empty list to OHE is the primary goal.
            
            ohe_categories.append(current_feature_cats_list)

        numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(categories=ohe_categories, handle_unknown='ignore', sparse_output=False))
        ])

        # Ensure columns for transformers exist, even if all NaN, to prevent key errors
        # Numerical features:
        active_numerical_features = [col for col in numerical_feature_names if col in df.columns]
        # Categorical features:
        active_categorical_features = [col for col in categorical_feature_names if col in df.columns]
        
        # If a feature list is empty, the transformer will be skipped by ColumnTransformer
        transformers_list = []
        if active_numerical_features:
            transformers_list.append(('num', numeric_transformer, active_numerical_features))
        if active_categorical_features:
            transformers_list.append(('cat', categorical_transformer, active_categorical_features))

        if not transformers_list:
            logger.error("No active numerical or categorical features found to apply transformers. Returning empty tensor.")
            # Determine expected feature count for empty tensor shape
            num_expected_features = 0
            if self.input_shape and len(self.input_shape) > 0:
                 if len(self.input_shape) == 1: num_expected_features = self.input_shape[0]
                 elif len(self.input_shape) == 2 and self.input_shape[0] == 1: num_expected_features = self.input_shape[1]
            if num_expected_features == 0: num_expected_features = 1 # Fallback
            return torch.empty((df.shape[0], num_expected_features), dtype=torch.float32, device=self.device)


        preprocessor = ColumnTransformer(
            transformers=transformers_list,
            remainder='drop' 
        )

        feature_columns = active_numerical_features + active_categorical_features
        df_features_only = df[feature_columns].copy() # Use .copy() to avoid SettingWithCopyWarning

        # Explicitly convert categorical columns to string type before OHE if they might be mixed
        for col in active_categorical_features:
            df_features_only[col] = df_features_only[col].astype(str)


        try:
            X_processed = preprocessor.fit_transform(df_features_only)
        except Exception as e:
            logger.error(f"Error during preprocessing of synthetic ERENO data: {e}")
            logger.error(f"DataFrame columns processed: {df_features_only.columns.tolist()}")
            logger.error(f"Numerical features for preprocessor: {active_numerical_features}")
            logger.error(f"Categorical features for preprocessor: {active_categorical_features}")
            logger.error(f"OHE categories provided: {ohe_categories}")
            # Log dtypes of problematic columns
            for col_name in active_categorical_features:
                if col_name in df_features_only:
                    logger.error(f"Dtype of column '{col_name}': {df_features_only[col_name].dtype}")
                    logger.error(f"Unique values in '{col_name}' (up to 10): {df_features_only[col_name].unique()[:10]}")
            raise

        data_np = X_processed.astype(np.float32)
        data_tensor = torch.from_numpy(data_np).to(self.device)
        
        expected_num_features = -1
        if self.input_shape and len(self.input_shape) > 0 :
            if len(self.input_shape) == 1: 
                expected_num_features = self.input_shape[0]
            elif len(self.input_shape) == 2 and self.input_shape[0] == 1: 
                expected_num_features = self.input_shape[1]
        
        if expected_num_features != -1 and data_tensor.shape[1] != expected_num_features:
            processed_feature_names = []
            try:
                processed_feature_names = preprocessor.get_feature_names_out()
            except Exception:
                logger.warning("Could not retrieve processed feature names after transformation.")

            logger.warning(
                f"Mismatch in ERENO feature count after preprocessing. Model expects {expected_num_features} "
                f"(from input_shape {self.input_shape}), but processed data has {data_tensor.shape[1]} features. "
                f"Processed feature names (if available, might be long): {processed_feature_names[:20]}... "
                f"Attack might behave unexpectedly."
            )
        
        if self.input_shape and len(self.input_shape) == 2 and self.input_shape[0] == 1 and len(data_tensor.shape) == 2:
            if data_tensor.shape[1] == self.input_shape[1]: 
                data_tensor = data_tensor.unsqueeze(1)
        
        logger.debug(f"Generated and preprocessed {len(raw_dataset)} ERENO-like samples. Tensor shape: {data_tensor.shape}")
        return data_tensor
    
@attack_registry.register("datafree_attack")
class DataFreeAttack(BaseAttack):
    """
    Implementation of a DataFree Model Stealing Attack.
    
    This attack combines synthetic data generation, active learning, and adversarial
    augmentation to steal models without access to the original training data.
    """
    
    def __init__(
        self,
        target_model: ModelInterface,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: Optional[DataLoader] = None,
        distributed_attack_manager: Optional[Any] = None,
        attack_name: str = "DataFreeAttack",
        device: str = None,
        # DataFree specific parameters
        total_query_budget: int = 10000,
        seed_percentage: float = 0.1,
        num_rounds: int = 10,
        batch_size: int = 100,
        synthetic_data_size: int = 50000,
        active_learning_method: str = "dfal_kcenter",
        adversarial_method: str = "deepfool",
        epochs_substitute: int = 10,
        lr_substitute: float = 0.001,
        **kwargs
    ):
        """
        Initialize the DataFree Attack.
        
        Args:
            target_model: The target model that is being attacked
            substitute_model_class: The class of the model that is trained as a surrogate
            substitute_model_args: Arguments for the constructor of substitute_model_class
            initial_seed_loader: DataLoader with initial data (optional for DataFree)
            distributed_attack_manager: Manager for distributed attacks
            attack_name: Name of the attack
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            total_query_budget: Total number of queries allowed
            seed_percentage: Percentage of budget to use for seed data
            num_rounds: Number of iterative rounds
            batch_size: Batch size for each round
            synthetic_data_size: Size of synthetic data pool
            active_learning_method: Active learning method to use
            adversarial_method: Adversarial augmentation method
            epochs_substitute: Number of epochs for training substitute model
            lr_substitute: Learning rate for substitute model
            **kwargs: Additional keyword arguments
        """
        super().__init__(
            target_model=target_model,
            attack_name=attack_name,
            substitute_model_class=substitute_model_class,
            substitute_model_args=substitute_model_args,
            initial_seed_loader=initial_seed_loader,
            distributed_attack_manager=distributed_attack_manager,
            device=device,
            **kwargs
        )
        
        if not target_model.is_classifier():
            raise ValueError("DataFree Attack is designed for classification models.")
        
        # Store parameters
        self.total_query_budget = total_query_budget
        self.seed_percentage = seed_percentage
        self.num_rounds = num_rounds
        self.batch_size = batch_size
        self.synthetic_data_size = synthetic_data_size
        self.active_learning_method = active_learning_method
        self.adversarial_method = adversarial_method
        self.epochs_substitute = epochs_substitute
        self.lr_substitute = lr_substitute
        
        # Initialize components
        self.budget_manager = QueryBudgetManager(total_query_budget, seed_percentage)
        
        # Get target model info for synthetic data generation
        target_model_info = self.target_model.get_model_info()
        data_type = target_model_info.get('dataset_type', 'generic')
        
        self.synthetic_generator = SyntheticDataGenerator(
            data_type=data_type,
            target_model_info=target_model_info,
            device=self.device,
            seed=kwargs.get('seed', None)
        )
        
        # Initialize training components
        target_model_info = self.target_model.get_model_info()
        loss_function_name = target_model_info.get('loss_function', 'CrossEntropyLoss')
        
        if loss_function_name == 'NLLLoss':
            self.loss_fn = nn.NLLLoss()
        elif loss_function_name == 'CrossEntropyLoss':
            self.loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_function_name}")
        
        # Storage for training data
        self.training_data = []
        self.training_labels = []
        
        logger.info(f"Initialized {self.attack_name} with budget={total_query_budget}, "
                   f"rounds={num_rounds}, batch_size={batch_size}")
    
    def _perform_attack(self) -> None:
        """
        Performs the DataFree Attack in three phases.
        """
        logger.info(f"\n--- Starting {self.attack_name} ---")
        
        # Phase 1: Generate synthetic dataset
        logger.info("\nPhase 1: Generating synthetic dataset...")
        synthetic_data_pool = self._generate_synthetic_dataset()
        
        # Phase 2: Initialize with seed data
        logger.info("\nPhase 2: Initializing with seed data...")
        self._initialize_with_seed_data(synthetic_data_pool)
        
        # Phase 3: Iterative attack loop
        logger.info("\nPhase 3: Starting iterative attack loop...")
        self._iterative_attack_loop(synthetic_data_pool)
        
        logger.info(f"\n--- {self.attack_name} Completed ---")
        logger.info(f"Total queries used: {self.budget_manager.used_queries}")
    
    def _generate_synthetic_dataset(self) -> torch.Tensor:
        """
        Generate a large pool of synthetic data.
        
        Returns:
            Tensor containing synthetic data samples
        """
        logger.info(f"Generating {self.synthetic_data_size} synthetic samples...")
        start_time = time.time()
        
        synthetic_data = self.synthetic_generator.generate_dataset(self.synthetic_data_size)
        
        end_time = time.time()
        logger.info(f"Synthetic data generation completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Generated data shape: {synthetic_data.shape}")
        
        return synthetic_data
    
    def _initialize_with_seed_data(self, synthetic_data_pool: torch.Tensor) -> None:
        """
        Initialize the attack with seed data.
        
        Args:
            synthetic_data_pool: Pool of synthetic data to sample from
        """
        seed_size = self.budget_manager.seed_budget
        logger.info(f"Selecting {seed_size} seed samples...")
        
        # Randomly select seed samples
        indices = torch.randperm(synthetic_data_pool.size(0))[:seed_size]
        seed_data = synthetic_data_pool[indices]
        
        # Query target model for labels
        logger.info("Querying target model for seed labels...")
        seed_labels = self._query_target_in_batches(seed_data, is_seed=True)
        
        if seed_labels is None or seed_labels.size(0) == 0:
            raise RuntimeError("Failed to get labels for seed data")
        
        # Store seed data
        self.training_data.append(seed_data)
        self.training_labels.append(seed_labels)
        
        # Train initial substitute model
        logger.info("Training initial substitute model...")
        self._train_substitute_model()
        
        logger.info(f"Initialization completed with {seed_size} seed samples")
    
    def _iterative_attack_loop(self, synthetic_data_pool: torch.Tensor) -> None:
        """
        Perform the iterative attack loop.
        
        Args:
            synthetic_data_pool: Pool of synthetic data to sample from
        """
        # Remove already used seed data from the pool
        used_indices = set()
        if self.training_data:
            # This is a simplified approach - in practice, you'd track indices more carefully
            seed_size = self.budget_manager.seed_budget
            used_indices.update(range(seed_size))
        
        available_pool = synthetic_data_pool[seed_size:] if len(used_indices) > 0 else synthetic_data_pool
        
        for round_num in range(self.num_rounds):
            if not self.budget_manager.can_make_queries(self.batch_size):
                logger.warning(f"Insufficient budget for round {round_num + 1}. Stopping.")
                break
            
            logger.info(f"\n--- Round {round_num + 1}/{self.num_rounds} ---")
            
            # Select new batch of samples
            new_batch = self._select_batch_for_round(available_pool, round_num)
            #new_batch = self._select_batch_for_round_random(available_pool, round_num)

            if new_batch is None or new_batch.size(0) == 0:
                logger.warning(f"No samples selected for round {round_num + 1}. Skipping.")
                continue
            
            # Query target model
            logger.info(f"Querying target model for {new_batch.size(0)} samples...")
            new_labels = self._query_target_in_batches(new_batch, is_seed=False)
            
            if new_labels is None or new_labels.size(0) == 0:
                logger.warning(f"Failed to get labels for round {round_num + 1}. Skipping.")
                continue
            
            # Add to training data
            self.training_data.append(new_batch) 
            self.training_labels.append(new_labels)
            
            # Retrain substitute model
            logger.info("Retraining substitute model...")
            self._train_substitute_model()
            
            # Log progress
            total_samples = sum(data.size(0) for data in self.training_data)
            logger.info(f"Round {round_num + 1} completed. Total training samples: {total_samples}")
    
    def _select_batch_for_round(self, available_pool: torch.Tensor, round_num: int) -> torch.Tensor:
        """
        Select a batch of samples for the current round using Active Learning + Adversarial Augmentation.
        
        Args:
            available_pool: Available synthetic data
            round_num: Current round number
            
        Returns:
            Selected batch of samples (clean + adversarial)
        """
        half_batch_size = self.batch_size // 2
        
        # Step 1: Use Active Learning to select k/2 clean samples
        logger.debug(f"Selecting {half_batch_size} clean samples using active learning...")
        
        # Initialize active learner if not done yet
        if not hasattr(self, 'active_learner'):           
            self.active_learner = create_active_learner(
                method=self.active_learning_method,
                uncertainty_method="entropy",
                temperature=1.0,
                distance_metric="euclidean",
                dfal_multiplier=2.0
            )
        
        # Get currently selected samples for diversity calculation
        if self.training_data:
            already_selected = torch.cat(self.training_data, dim=0).to(self.device)
        else:
            already_selected = None
        
        # Select clean samples using active learning
        if isinstance(self.active_learner, CombinedActiveLearner):
            clean_samples, uncertainties, _ = self.active_learner.select_samples(
                candidate_pool=available_pool,
                substitute_model=self.stolen_model,
                k=half_batch_size,
                already_selected=already_selected,
                batch_size=256, # Consider making this configurable
            )
        elif isinstance(self.active_learner, KCenterSelector):
            clean_samples, _ = self.active_learner.select_diverse_samples(
                candidates=available_pool,
                k=half_batch_size,
                already_selected=already_selected,
                batch_size=256 
            )
        elif isinstance(self.active_learner, DFALSelector):
            clean_samples, uncertainties = self.active_learner.select_samples(
                candidate_pool=available_pool,
                substitute_model=self.stolen_model,
                k=half_batch_size,
                batch_size=256
            )
        else:
            raise ValueError(f"Unsupported active learning method: {self.active_learning_method}")
        
        # Step 2: Generate adversarial versions of the clean samples
        logger.debug(f"Generating {half_batch_size} adversarial samples...")
        
        # Initialize adversarial augmenter if not done yet
        if not hasattr(self, 'adversarial_augmenter'):            
            # Get adversarial method parameters
            adv_kwargs = {}
            if self.adversarial_method == "deepfool":
                adv_kwargs = {
                    'max_iterations': 50,
                    'overshoot': 0.02,
                    'norm_type': 'l2'
                }
            
            
            self.adversarial_augmenter = create_adversarial_augmenter(
                method=self.adversarial_method,
                device=self.device,
                **adv_kwargs
            )
        
        # Generate adversarial samples
        target_model_info = self.target_model.get_model_info()
        data_range = target_model_info.get('data_range', (0.0, 1.0))
        
        adversarial_samples = self.adversarial_augmenter.generate_adversarial_samples(
            substitute_model=self.stolen_model.model,
            clean_samples=clean_samples,
            data_range=data_range,
            feature_metadata=self.feature_metadata
        )

        for i, x_adv_sample in enumerate(adversarial_samples):
            # Get prediction from substitute model for the adversarial example
            with torch.no_grad():
                adv_pred, _ = self.stolen_model.predict(x_adv_sample)
                adv_pred_scalar = adv_pred[0].item()

            # Store information about the adversarial example
            self.store_adversarial_example(
                original_image=clean_samples[i].squeeze(0),
                adversarial_image=x_adv_sample.squeeze(0),
                creation_time_prediction=adv_pred_scalar
            )
        
        # Step 3: Combine clean and adversarial samples
        # Ensure all tensors are on the same device before concatenation
        clean_samples = clean_samples.to(self.device)
        adversarial_samples = adversarial_samples.to(self.device)
        combined_batch = torch.cat([clean_samples, adversarial_samples], dim=0)
        
        logger.debug(f"Combined batch: {clean_samples.size(0)} clean + {adversarial_samples.size(0)} adversarial = {combined_batch.size(0)} total")
        
        return combined_batch
    
    def _select_batch_for_round_random(self, available_pool: torch.Tensor, round_num: int) -> torch.Tensor:
        """
        Selects a batch of samples for the current round using random sampling
        and generates adversarial examples.

        This method provides a baseline by randomly selecting samples from the
        synthetic data pool and then creating adversarial versions of half of them.

        Args:
            available_pool: The pool of available synthetic data samples.
            round_num: The current round number (unused in this method, but
                       kept for signature consistency).

        Returns:
            A tensor containing the randomly selected clean and adversarial samples.
        """
        half_batch_size = self.batch_size // 2
        
        if available_pool.size(0) < half_batch_size:
            logger.warning(
                f"Available pool size ({available_pool.size(0)}) is smaller than "
                f"half batch size ({half_batch_size}). Selecting all available samples for clean batch."
            )
            half_batch_size = available_pool.size(0)

        logger.debug(f"Randomly selecting {half_batch_size} clean samples.")
        
        # Generate random indices for clean samples
        indices = torch.randperm(available_pool.size(0))[:half_batch_size]
        clean_samples = available_pool[indices]
        
        # Generate adversarial versions of the clean samples
        logger.debug(f"Generating {half_batch_size} adversarial samples...")
        
        if not hasattr(self, 'adversarial_augmenter'):            
            adv_kwargs = {}
            if self.adversarial_method == "deepfool":
                adv_kwargs = {
                    'max_iterations': 50,
                    'overshoot': 0.02,
                    'norm_type': 'l2'
                }
            self.adversarial_augmenter = create_adversarial_augmenter(
                method=self.adversarial_method,
                device=self.device,
                **adv_kwargs
            )
        
        target_model_info = self.target_model.get_model_info()
        data_range = target_model_info.get('data_range', (0.0, 1.0))
        
        adversarial_samples = self.adversarial_augmenter.generate_adversarial_samples(
            substitute_model=self.stolen_model.model,
            clean_samples=clean_samples,
            data_range=data_range,
            feature_metadata=self.feature_metadata
        )

        for i, x_adv_sample in enumerate(adversarial_samples):
            with torch.no_grad():
                adv_pred, _ = self.stolen_model.predict(x_adv_sample)
                adv_pred_scalar = adv_pred[0].item()
            self.store_adversarial_example(
                original_image=clean_samples[i].squeeze(0),
                adversarial_image=x_adv_sample.squeeze(0),
                creation_time_prediction=adv_pred_scalar
            )
        
        # Combine clean and adversarial samples
        clean_samples = clean_samples.to(self.device)
        adversarial_samples = adversarial_samples.to(self.device)
        combined_batch = torch.cat([clean_samples, adversarial_samples], dim=0)
        
        logger.debug(f"Combined batch: {clean_samples.size(0)} clean + {adversarial_samples.size(0)} adversarial = {combined_batch.size(0)} total")
        
        return combined_batch
    
    def _query_target_in_batches(self, data: torch.Tensor, is_seed: bool = False) -> Optional[torch.Tensor]:
        """
        Query the target model in batches.
        
        Args:
            data: Data to query
            is_seed: Whether this is seed data
            
        Returns:
            Predicted labels
        """
        if not self.budget_manager.can_make_queries(data.size(0), is_seed):
            logger.error(f"Insufficient budget for {data.size(0)} queries")
            return None
        
        all_predictions = []
        query_batch_size = 32  # Smaller batch size for queries
        
        for i in range(0, data.size(0), query_batch_size):
            batch = data[i:i + query_batch_size]
            
            if self.distributed_attack_manager:
                predictions, _ = self.query_target_distributed(batch)
            else:
                predictions, _ = self.query_target(batch)
            
            if predictions is not None:
                all_predictions.append(predictions)
        
        # Record budget usage
        self.budget_manager.use_queries(data.size(0), is_seed)
        
        if all_predictions:
            return torch.cat(all_predictions, dim=0)
        else:
            return None
    
    def _train_substitute_model(self) -> None:
        """
        Trains the substitute model on the currently available labeled data.
        """
        if not self.training_data or not self.training_labels:
            logger.warning("No training data available to train the substitute model.")
            return

        # Concatenate all collected data and labels
        all_data = torch.cat(self.training_data, dim=0)
        all_labels = torch.cat(self.training_labels, dim=0)

        # Ensure data is on CPU before creating DataLoader, especially if pin_memory is used
        train_dataset = TensorDataset(all_data.cpu(), all_labels.cpu())

        # Create a new DataLoader for the full dataset
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.substitute_model_args.get('batch_size', self.batch_size),
            shuffle=True,
            pin_memory=(self.device.type == 'cuda') # Important for performance
        )

        # Train the model
        self.stolen_model.train(
            train_loader,
            num_epochs=self.epochs_substitute,
            lr=self.lr_substitute,
            verbose=0  # Keep training logs clean
        )
    
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Returns information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        info = super().get_attack_info()
        info.update({
            'attack_specific_params': {
                'total_query_budget': self.total_query_budget,
                'seed_percentage': self.seed_percentage,
                'num_rounds': self.num_rounds,
                'batch_size': self.batch_size,
                'synthetic_data_size': self.synthetic_data_size,
                'active_learning_method': self.active_learning_method,
                'adversarial_method': self.adversarial_method,
                'epochs_substitute': self.epochs_substitute,
                'lr_substitute': self.lr_substitute,
            },
            'budget_info': {
                'total_budget': self.budget_manager.total_budget,
                'used_queries': self.budget_manager.used_queries,
                'remaining_budget': self.budget_manager.remaining_budget,
                'seed_budget': self.budget_manager.seed_budget,
                'seed_queries_used': self.budget_manager.seed_queries_used,
            }
        })
        return info

