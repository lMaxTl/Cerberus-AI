"""
Tramer Line Search Attack implementation.

This module provides an implementation of the Tramer Line Search Attack for model stealing.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time
import numpy as np
import logging
from typing import Any, Dict, List, Optional, Type, Tuple

from attacks.base_attack import BaseAttack
from models.interfaces.model_interface import ModelInterface
from core.registry import attack_registry

logger = logging.getLogger(__name__)

@attack_registry.register("tramer_linesearch_attack")
class TramerLineSearchAttack(BaseAttack):
    """
    Implementation of the Tramer et al. attack strategy focusing on "line-search retraining".
    
    This variant uses an initial random query set, trains a temporary substitute,
    generates queries near the temporary substitute's boundary using adversarial attacks (I-FGSM),
    queries the target for these boundary samples, and finally trains the stolen model
    on the combined dataset. This happens in a single augmentation round based on a budget split.
    
    Reference: Interpretation based on description of Tramèr et al. [55] in
               Juuti et al., "PRADA: Protecting Against DNN Model Stealing Attacks".
    Original Paper: Tramèr et al., "Stealing Machine Learning Models via Prediction APIs".
    """
    
    def __init__(
        self,
        target_model: ModelInterface,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: DataLoader,
        data_shape: Tuple[int, ...], 
        data_range: Tuple[float, float], 
        distributed_attack_manager: Optional[Any] = None,
        total_budget: int = 10000,
        initial_random_budget_fraction: float = 0.25,
        boundary_search_budget_fraction: float = 0.75,
        boundary_attack_params: Optional[Dict[str, Any]] = None,
        temp_epochs_substitute: int = 5, 
        temp_lr_substitute: float = 0.01, 
        epochs_substitute: int = 20, 
        lr_substitute: float = 0.001, 
        attack_name: str = "TramerLineSearchAttack",
        device: str = None,
        **kwargs
    ):
        """
        Initialize the Tramer Line Search Attack.
        
        Args:
            target_model: The target model that is being attacked
            substitute_model_class: The class of the model that is trained as a surrogate
            substitute_model_args: Arguments for the constructor of substitute_model_class
            initial_seed_loader: DataLoader with initial, unlabeled data points
            data_shape: The shape of a single input sample (e.g., (C, H, W))
            data_range: Tuple (min_val, max_val) for input data values
            distributed_attack_manager: Manager for distributed attacks
            total_budget: Total number of queries allowed for the attack
            initial_random_budget_fraction: Fraction of budget for initial seed queries
            boundary_search_budget_fraction: Fraction of budget for boundary search queries
            boundary_attack_params: Parameters for non_targeted_ifgsm (epsilon, alpha, num_iter)
            temp_epochs_substitute: Epochs to train the temporary substitute model
            temp_lr_substitute: Learning rate for the temporary substitute model
            epochs_substitute: Epochs to train the final stolen model
            lr_substitute: Learning rate for the final stolen model
            attack_name: Name of the attack
            device: Device to use ('cpu', 'cuda', or specific GPU index)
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
            raise ValueError("Attack designed for classification models.")
        
        if initial_seed_loader is None:
            raise ValueError("initial_seed_loader must be provided for this attack variant.")
        
        self.data_shape = data_shape
        self.data_range = data_range
        self.total_budget = total_budget
        self.initial_random_budget_fraction = initial_random_budget_fraction
        self.boundary_search_budget_fraction = boundary_search_budget_fraction
        
        # Default boundary attack parameters if not provided
        if boundary_attack_params is None:
            self.boundary_attack_params = {
                'epsilon': 0.03, 
                'alpha': 0.01, 
                'num_iter': 2
            }
        else:
            self.boundary_attack_params = boundary_attack_params
        
        self.temp_epochs_substitute = temp_epochs_substitute
        self.temp_lr_substitute = temp_lr_substitute
        self.epochs_substitute = epochs_substitute
        self.lr_substitute = lr_substitute
        
        # Validate budget fractions
        if not (0.99 <= initial_random_budget_fraction + boundary_search_budget_fraction <= 1.01):
            raise ValueError("Budget fractions must sum to 1. Please adjust the fractions.")
        
        # Get loss function from target model info
        target_model_info = self.target_model.get_model_info()
        loss_function_name = target_model_info.get('loss_function', 'CrossEntropyLoss')
        
        if loss_function_name == 'NLLLoss':
            self.loss_fn = nn.NLLLoss()
        elif loss_function_name == 'CrossEntropyLoss':
            self.loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_function_name}. "
                            "TramerLineSearchAttack is designed for models that output LogSoftmax or Logits.")
        
        # Get number of classes from target model info
        self.num_classes = target_model_info.get('output_classes')
        if self.num_classes is None:
            raise ValueError("Could not determine number of classes from target model info.")
        
        logger.info(f"Initialized {self.attack_name} targeting {target_model.get_model_info().get('model_name', 'Unknown')} "
                   f"with substitute {self.substitute_model_class.__name__} on device {self.device}")
        logger.info(f"Parameters: Total Budget={total_budget}, Initial Seed Fraction={initial_random_budget_fraction:.2f}, "
                   f"Boundary Fraction={boundary_search_budget_fraction:.2f}")
        logger.info(f"Boundary Attack Parameters: {self.boundary_attack_params}")
    
    def _perform_attack(self) -> None:
        """
        Performs the Tramer Line Search Attack.
        """
        logger.info(f"\n--- Starting {self.attack_name} Attack ---")
        
        # Calculate budget allocation
        num_initial_queries = int(np.floor(self.total_budget * self.initial_random_budget_fraction))
        num_boundary_queries_target = self.total_budget - num_initial_queries
        
        logger.info(f"Budget Allocation: {num_initial_queries} initial seed, {num_boundary_queries_target} boundary search.")
        
        # Step 1: Initial Queries from Seed Loader
        logger.info("\nStep 1: Collecting and Querying Initial Data from Seed Loader...")
        initial_dataset = self._collect_initial_data(num_initial_queries)
        
        if len(initial_dataset) == 0:
            raise ValueError("No initial data available after querying seed samples. Cannot proceed.")
        
        logger.info(f"Collected initial dataset with {len(initial_dataset)} samples.")
        logger.info(f"Current Query Count: {self.query_count}/{self.total_budget}")
        
        # Step 2: Train Temporary Substitute Model
        logger.info("\nStep 2: Training Temporary Substitute Model...")
        temp_model = self._train_temporary_model(initial_dataset)
        
        # Step 3: Generate and Query Boundary Search Data
        logger.info("\nStep 3: Generating and Querying Boundary Search Data...")
        boundary_dataset = self._generate_boundary_data(temp_model, initial_dataset, num_boundary_queries_target)
        
        logger.info(f"Current Query Count: {self.query_count}/{self.total_budget}")
        
        # Reclaim memory from temporary model
        del temp_model
        self.resource_manager.optimize_memory()
        
        # Step 4: Combine Datasets and Train Final Model
        logger.info("\nStep 4: Combining Datasets and Training Final Substitute Model...")
        self._train_final_model(initial_dataset, boundary_dataset)
        
        logger.info(f"\n--- {self.attack_name} Attack Finished ---")
    
    def _collect_initial_data(self, num_initial_queries: int) -> TensorDataset:
        """
        Collects and queries initial data from the seed loader.
        
        Args:
            num_initial_queries: Number of initial queries to make
            
        Returns:
            TensorDataset with initial data and their predicted labels
        """
        x_initial_list = []
        collected_count = 0
        
        if num_initial_queries > 0:
            for batch in self.initial_seed_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                    x_batch = batch[0]
                else:
                    x_batch = batch
                
                samples_to_take = min(x_batch.size(0), num_initial_queries - collected_count)
                if samples_to_take <= 0:
                    break
                
                # Move data to device
                x_batch = self.resource_manager.to_device(x_batch)
                x_initial_list.append(x_batch[:samples_to_take])
                collected_count += samples_to_take
            
            if not x_initial_list:
                logger.warning("Seed loader was empty or no initial budget allocated.")
                return TensorDataset(torch.empty(0, *self.data_shape), torch.empty(0, dtype=torch.long))
            
            x_initial = torch.cat(x_initial_list, dim=0)
            logger.info(f"Collected {x_initial.size(0)} samples from seed loader (target: {num_initial_queries}).")
            
            # Query the target model for these initial samples
            return self._query_and_collect(x_initial)
        else:
            logger.info("Skipping initial seed queries (budget is zero).")
            return TensorDataset(torch.empty(0, *self.data_shape), torch.empty(0, dtype=torch.long))
    
    def _train_temporary_model(self, initial_dataset: TensorDataset) -> ModelInterface:
        """
        Trains a temporary substitute model on the initial dataset.
        
        Args:
            initial_dataset: Dataset with initial samples and their predicted labels
            
        Returns:
            Trained temporary substitute model
        """
        temp_model_args = self.substitute_model_args.copy()
        temp_model = self.substitute_model_class(**temp_model_args)
        
        # Create data loader for training
        temp_train_loader = DataLoader(
            initial_dataset, 
            batch_size=64, 
            shuffle=True,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        # Train the temporary model
        temp_model.train(
            temp_train_loader, 
            num_epochs=self.temp_epochs_substitute, 
            lr=self.temp_lr_substitute
        )
        
        logger.info("Temporary substitute model training complete.")
        return temp_model
    
    def _generate_boundary_data(
        self, 
        temp_model: ModelInterface, 
        initial_dataset: TensorDataset, 
        num_boundary_queries_target: int
    ) -> TensorDataset:
        """
        Generates and queries boundary search data.
        
        Args:
            temp_model: Temporary substitute model
            initial_dataset: Dataset with initial samples and their predicted labels
            num_boundary_queries_target: Number of boundary queries to generate
            
        Returns:
            TensorDataset with boundary data and their predicted labels
        """
        x_boundary_list = []
        num_boundary_generated = 0
        
        # Create data loader for base points
        base_points_loader = DataLoader(
            initial_dataset, 
            batch_size=64, 
            shuffle=False,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        min_val, max_val = self.data_range
        
        for batch in base_points_loader:
            if num_boundary_generated >= num_boundary_queries_target:
                break
            
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x_batch, y_batch = batch[0], batch[1]
            else:
                continue
            
            # Move data to device
            x_batch = self.resource_manager.to_device(x_batch)
            y_batch = self.resource_manager.to_device(y_batch)
            
            # Generate adversarial examples using the temporary substitute
            x_adv_batch = self._generate_ifgsm_examples(temp_model, x_batch, y_batch)

            # iterate over the generated adversarial examples
            for i in range(x_adv_batch.size(0)):
                x_adv_sample = x_adv_batch[i:i+1]
                x_orig_sample = x_batch[i:i+1]
                y_orig_label_scalar = y_batch[i].item()
                
                # Get prediction from substitute model for the adversarial example
                with torch.no_grad():
                    adv_pred, _ = self.stolen_model.predict(x_adv_sample)
                    adv_pred_scalar = adv_pred[0].item()

                # Store information about the adversarial example
                self.store_adversarial_example(
                    original_image=x_orig_sample.squeeze(0),
                    adversarial_image=x_adv_sample.squeeze(0),
                    creation_time_prediction=adv_pred_scalar,
                    original_class=y_orig_label_scalar,
                    epsilon=self.boundary_attack_params.get('epsilon', 0.1),
                    num_iterations=self.boundary_attack_params.get('num_iter', 10)
                )
            
            # Add generated samples, respecting the budget limit
            samples_to_add = min(x_adv_batch.size(0), num_boundary_queries_target - num_boundary_generated)
            x_boundary_list.append(x_adv_batch[:samples_to_add])
            num_boundary_generated += samples_to_add
        
        if not x_boundary_list:
            logger.warning("No boundary search data could be generated. Training final model only on initial data.")
            return TensorDataset(torch.empty(0, *self.data_shape), torch.empty(0, dtype=torch.long))
        
        x_boundary = torch.cat(x_boundary_list, dim=0)
        logger.info(f"Generated {x_boundary.size(0)} boundary candidate samples.")
        
        # Query the target model for these boundary samples
        return self._query_and_collect(x_boundary)
    
    def _train_final_model(self, initial_dataset: TensorDataset, boundary_dataset: TensorDataset) -> None:
        """
        Combines datasets and trains the final substitute model.
        
        Args:
            initial_dataset: Dataset with initial samples and their predicted labels
            boundary_dataset: Dataset with boundary samples and their predicted labels
        """
        # Combine initial seed data and boundary data
        if len(boundary_dataset) > 0:
            combined_inputs = torch.cat((initial_dataset.tensors[0], boundary_dataset.tensors[0]), dim=0)
            combined_labels = torch.cat((initial_dataset.tensors[1], boundary_dataset.tensors[1]), dim=0)
            final_dataset = TensorDataset(combined_inputs, combined_labels)
            logger.info(f"Combined dataset size: {len(final_dataset)} samples.")
        else:
            final_dataset = initial_dataset
            logger.info(f"Using only initial dataset: {len(final_dataset)} samples.")
        
        if len(final_dataset) == 0:
            logger.error("No data available for final training. Attack failed.")
            raise ValueError("No data available for final training.")
        
        # Initialize the final stolen model
        self.stolen_model = self.substitute_model_class(**self.substitute_model_args)
        
        # Train the final model
        final_train_loader = DataLoader(
            final_dataset, 
            batch_size=128, 
            shuffle=True,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.stolen_model.train(
            final_train_loader,
            num_epochs=self.epochs_substitute,
            lr=self.lr_substitute
        )
        
        logger.info("Final substitute model training complete.")
    
    def _query_and_collect(self, inputs: torch.Tensor) -> TensorDataset:
        """
        Queries the target model for a batch of inputs and returns a TensorDataset.
        
        Args:
            inputs: Input data to query
            
        Returns:
            TensorDataset with inputs and their predicted labels
        """
        if inputs.size(0) == 0:
            return TensorDataset(torch.empty(0, *self.data_shape), torch.empty(0, dtype=torch.long))
        
        logger.info(f"Querying target model for {inputs.size(0)} samples...")
        start_time = time.time()
        
        # Query in smaller batches to avoid memory issues
        batch_size = 32
        predicted_labels = []
        
        for i in range(0, inputs.size(0), batch_size):
            batch_inputs = inputs[i:i+batch_size]
            
            if self.distributed_attack_manager:
                batch_preds, _ = self.query_target_distributed(batch_inputs)
            else:
                batch_preds, _ = self.query_target(batch_inputs)
            
            predicted_labels.append(batch_preds)
        
        # Combine all predictions
        if predicted_labels:
            all_predicted_labels = torch.cat(predicted_labels, dim=0)
        else:
            all_predicted_labels = torch.tensor([], device=self.device)
        
        end_time = time.time()
        logger.info(f"Querying finished in {end_time - start_time:.2f} seconds.")
        
        # Ensure consistent sizes
        if inputs.size(0) != all_predicted_labels.size(0):
            raise ValueError(f"Mismatch in number of inputs ({inputs.size(0)}) "
                           f"and received labels ({all_predicted_labels.size(0)})")
        
        # Move data to CPU for dataset creation
        return TensorDataset(inputs.cpu(), all_predicted_labels.cpu())
    
    def _generate_ifgsm_examples(
        self, 
        model: ModelInterface, 
        inputs: torch.Tensor, 
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Generates adversarial examples using IFGSM.
        
        Args:
            model: Model to generate adversarial examples for
            inputs: Input data
            labels: Target labels
            
        Returns:
            Adversarial examples
        """
        # Get parameters for IFGSM
        epsilon = self.boundary_attack_params.get('epsilon', 0.1)
        alpha = self.boundary_attack_params.get('alpha', 0.01)
        num_iter = self.boundary_attack_params.get('num_iter', 10)
        min_val, max_val = self.data_range
        
        # Clone the inputs to avoid modifying the original data
        x_adv = inputs.clone().detach()
        
        # Add small random noise to avoid getting stuck in local minima
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-epsilon/2, epsilon/2)
        x_adv = torch.clamp(x_adv, min_val, max_val)
        
        # Perform IFGSM iterations
        for i in range(num_iter):
            x_adv.requires_grad_(True)
            
            # Forward pass
            if hasattr(model, 'model'):
                outputs = model.model(x_adv)
            else:
                outputs, _ = model.predict(x_adv)
            
            # Compute loss
            loss = self.loss_fn(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Get sign of gradient
            grad_sign = x_adv.grad.sign()
            
            # Update adversarial examples
            x_adv = x_adv.detach() + alpha * grad_sign
            
            # Project back to epsilon ball
            delta = torch.clamp(x_adv - inputs, -epsilon, epsilon)
            x_adv = torch.clamp(inputs + delta, min_val, max_val)
        
        return x_adv.detach()
    
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Returns information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        info = super().get_attack_info()
        info.update({
            'attack_specific_params': {
                'total_budget': self.total_budget,
                'initial_random_budget_fraction': self.initial_random_budget_fraction,
                'boundary_search_budget_fraction': self.boundary_search_budget_fraction,
                'boundary_attack_params': self.boundary_attack_params,
                'temp_epochs_substitute': self.temp_epochs_substitute,
                'temp_lr_substitute': self.temp_lr_substitute,
                'epochs_substitute': self.epochs_substitute,
                'lr_substitute': self.lr_substitute
            }
        })
        return info
