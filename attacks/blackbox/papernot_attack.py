"""
Papernot Attack implementation.

This module provides an implementation of the Papernot Attack for model stealing.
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

@attack_registry.register("papernot_attack")
class PapernotAttack(BaseAttack):
    """
    Implementation of the Model Extraction Attack from Papernot et al. [Papernot '17].
    "Practical Black-Box Attacks against Machine Learning"
    
    Uses an initial seed dataset and iteratively refines a substitute model
    by training it on data labeled by the target oracle and augmenting the
    dataset using a Jacobian-based heuristic.
    """
    
    def __init__(
        self,
        target_model: ModelInterface,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: DataLoader, 
        distributed_attack_manager: Optional[Any] = None,
        num_substitute_epochs: int = 6, 
        jacobian_step_size: float = 0.1, 
        epochs_per_substitute_epoch: int = 10, 
        lr_substitute: float = 0.01, 
        data_range: Tuple[float, float] = (-1.0, 1.0), 
        attack_name: str = "PapernotAttack",
        device: str = None,
        query_budget: Optional[int] = None,
        batch_size: int = 128,
        **kwargs
    ):
        """
        Initialize the Papernot Attack.
        
        Args:
            target_model: The target model that is being attacked
            substitute_model_class: The class of the model that is trained as a surrogate
            substitute_model_args: Arguments for the constructor of substitute_model_class
            initial_seed_loader: DataLoader with initial, unlabeled data points
            distributed_attack_manager: Manager for distributed attacks
            num_substitute_epochs: Number of iterative rounds (rho) for training and augmentation
            jacobian_step_size: Step size (lambda) for Jacobian-based augmentation
            epochs_per_substitute_epoch: Number of epochs to train the substitute model in each round
            lr_substitute: Learning rate for the substitute model
            data_range: Tuple (min_val, max_val) for input data values
            attack_name: Name of the attack
            device: Device to use ('cpu', 'cuda', or specific GPU index)
            query_budget: Maximum number of queries allowed to the target model
            batch_size: Batch size for training and augmentation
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
        
        self.num_substitute_epochs = num_substitute_epochs
        self.jacobian_step_size = jacobian_step_size
        self.epochs_per_substitute_epoch = epochs_per_substitute_epoch
        self.lr_substitute = lr_substitute
        self.data_range = data_range
        self.query_budget = query_budget
        self.queries_used = 0
        self.budget_exhausted = False
        self.batch_size = batch_size
        
        # The growing dataset for training
        self.labeled_dataset: Optional[TensorDataset] = None
        
        # Get loss function from target model info
        target_model_info = self.target_model.get_model_info()
        loss_function_name = target_model_info.get('loss_function', 'CrossEntropyLoss')
        
        if loss_function_name == 'NLLLoss':
            self.substitute_loss_fn = nn.NLLLoss()
        elif loss_function_name == 'CrossEntropyLoss':
            self.substitute_loss_fn = nn.CrossEntropyLoss()
        else:
            logger.warning(f"Target model loss function {loss_function_name} "
                          f"is not NLLLoss or CrossEntropyLoss. Using CrossEntropyLoss for substitute. "
                          f"Ensure substitute model output is compatible (logits).")
            self.substitute_loss_fn = nn.CrossEntropyLoss()
        
        # Get number of classes from target model info
        self.num_classes = target_model_info.get('output_classes')
        if self.num_classes is None:
            raise ValueError("Could not determine number of classes from target model info.")
        
        logger.info(f"Initialized {self.attack_name} targeting {target_model.get_model_info().get('model_name', 'Unknown')} "
                   f"with substitute {self.substitute_model_class.__name__} on device {self.device}")
        logger.info(f"Parameters: Substitute Epochs={num_substitute_epochs}, Jacobian λ={jacobian_step_size}, "
                   f"Epochs per round={epochs_per_substitute_epoch}, Substitute LR={lr_substitute}")
        if self.query_budget is not None:
            logger.info(f"Query Budget: {self.query_budget}")
    
    def _perform_attack(self) -> None:
        """
        Performs the Papernot Attack.
        """
        logger.info(f"\n--- Starting {self.attack_name} Attack ---")
        
        # Step 1: Initial Data Collection & Labeling (S0 -> D0)
        logger.info("Step 1: Initial Data Collection and Labeling...")
        if self.labeled_dataset is None:
            if self.budget_exhausted:
                raise RuntimeError("Budget exhausted before initial data collection.")
            
            initial_inputs_list = []
            for batch in self.initial_seed_loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                    initial_inputs_list.append(batch[0])
                else:
                    initial_inputs_list.append(batch)
            
            if not initial_inputs_list:
                raise ValueError("Initial seed loader provided no data.")
            
            initial_inputs_tensor = torch.cat(initial_inputs_list, dim=0)
            logger.info(f"Collected {initial_inputs_tensor.size(0)} initial seed samples.")
            
            initial_labeled_dataset = self._query_and_collect(initial_inputs_tensor)
            
            if initial_labeled_dataset is None or len(initial_labeled_dataset) == 0:
                raise RuntimeError(f"Failed to label initial dataset. "
                                 f"Budget: {self.queries_used}/{self.query_budget}, "
                                 f"Exhausted: {self.budget_exhausted}")
            
            self.labeled_dataset = initial_labeled_dataset
            logger.info(f"Collected initial labeled dataset with {len(self.labeled_dataset)} samples.")
            logger.info(f"Current Query Count: {self.queries_used}/"
                       f"{self.query_budget if self.query_budget is not None else 'unlimited'}")
        else:
            logger.info("Using previously collected initial labeled dataset.")
        
        # Step 2: Initialize Substitute Model
        logger.info("Step 2: Initializing Substitute Model...")
        if not isinstance(self.stolen_model.model, nn.Module):
            raise TypeError(f"Substitute model class {self.substitute_model_class.__name__} "
                          f"did not initialize an nn.Module.")
        
        logger.info(f"Initialized substitute model of type {self.substitute_model_class.__name__}.")
        
        # Step 3-5: Iterative Substitute Training and Augmentation Loop
        logger.info(f"Step 3-5: Starting {self.num_substitute_epochs} Rounds of Training and Augmentation...")
        
        current_inputs = self.resource_manager.to_device(self.labeled_dataset.tensors[0])
        current_labels = self.resource_manager.to_device(self.labeled_dataset.tensors[1])
        
        for rho in range(self.num_substitute_epochs):
            logger.info(f"\n--- Substitute Epoch (ρ) {rho + 1}/{self.num_substitute_epochs} ---")
            
            if self.budget_exhausted:
                logger.warning(f"Budget exhausted before epoch {rho+1}. Stopping.")
                break
            
            # Create dataset for training this epoch
            epoch_dataset = TensorDataset(current_inputs.cpu(), current_labels.cpu())
            
            if len(epoch_dataset) == 0:
                logger.warning(f"Dataset empty at epoch {rho+1}. Skipping.")
                continue
            
            # Train substitute model on current dataset
            logger.info(f"Training substitute model on {len(epoch_dataset)} samples...")
            start_train_time = time.time()
            
            train_loader = DataLoader(
                epoch_dataset, 
                batch_size=self.batch_size, 
                shuffle=True,
                pin_memory=True if self.device.type == 'cuda' else False
            )
            
            self.stolen_model.train(
                train_loader, 
                num_epochs=self.epochs_per_substitute_epoch, 
                lr=self.lr_substitute
            )
            
            logger.info(f"Substitute training finished in {time.time() - start_train_time:.2f} seconds.")
            
            # Jacobian-based Dataset Augmentation
            logger.info("Generating synthetic samples via Jacobian-based augmentation...")
            start_aug_time = time.time()
            
            new_synthetic_points_list = []
            augmentation_base_loader = DataLoader(
                TensorDataset(current_inputs, current_labels), 
                batch_size=self.batch_size, 
                shuffle=False
            )
            
            for inputs_batch, labels_batch in augmentation_base_loader:
                jacobian_signs = self._compute_jacobian_signs_batch(inputs_batch, labels_batch)
                synthetic_batch = inputs_batch + self.jacobian_step_size * jacobian_signs
                
                # Clip to valid data range
                min_val, max_val = self.data_range
                synthetic_batch = torch.clamp(synthetic_batch, min=min_val, max=max_val)

                # iterate over the generated adversarial examples
                for i in range(synthetic_batch.size(0)):
                    x_adv_sample = synthetic_batch[i:i+1]
                    x_orig_sample = inputs_batch[i:i+1]
                    y_orig_label_scalar = labels_batch[i].item()
                    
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
                        epsilon=self.jacobian_step_size
                    )
                
                new_synthetic_points_list.append(synthetic_batch.detach())
            
            if not new_synthetic_points_list:
                logger.warning("No synthetic points generated.")
                continue
            
            synthetic_points_unlabeled = torch.cat(new_synthetic_points_list, dim=0)
            logger.info(f"Generated {synthetic_points_unlabeled.size(0)} new synthetic samples "
                       f"in {time.time() - start_aug_time:.2f}s.")
            
            # Label the new synthetic points using the target model
            logger.info("Querying target model for labels of new synthetic samples...")
            start_label_time = time.time()
            
            newly_labeled_synthetic_dataset = self._query_and_collect(synthetic_points_unlabeled)
            
            logger.info(f"Labeling synthetic samples finished in {time.time() - start_label_time:.2f} seconds.")
            
            # Update the dataset with newly labeled synthetic samples
            if newly_labeled_synthetic_dataset is not None and len(newly_labeled_synthetic_dataset) > 0:
                logger.info(f"Adding {len(newly_labeled_synthetic_dataset)} newly labeled synthetic samples "
                           f"to the dataset.")
                
                new_inputs = self.resource_manager.to_device(newly_labeled_synthetic_dataset.tensors[0])
                new_labels = self.resource_manager.to_device(newly_labeled_synthetic_dataset.tensors[1])
                
                current_inputs = torch.cat((current_inputs, new_inputs), dim=0)
                current_labels = torch.cat((current_labels, new_labels), dim=0)
                
                # Update CPU version too for persistence
                self.labeled_dataset = TensorDataset(current_inputs.cpu(), current_labels.cpu())
                
                logger.info(f"Total dataset size now: {len(self.labeled_dataset)} samples.")
            else:
                logger.warning("No new labeled synthetic samples added.")
            
            logger.info(f"End of Epoch {rho + 1}. Query Count: {self.queries_used}/"
                       f"{self.query_budget if self.query_budget is not None else 'unlimited'}")
        
        logger.info(f"\n--- {self.attack_name} Attack Finished ---")
    
    def _query_and_collect(self, inputs: torch.Tensor) -> Optional[TensorDataset]:
        """
        Queries the target model for a batch of inputs and returns a TensorDataset.
        
        Args:
            inputs: Input data to query
            
        Returns:
            TensorDataset with inputs and their predicted labels, or None if query fails
        """
        if inputs.numel() == 0:
            return None
        
        num_to_query = inputs.size(0)
        
        # Check query budget
        if self.query_budget is not None:
            remaining_budget = self.query_budget - self.queries_used
            
            if remaining_budget <= 0:
                logger.warning("Query budget exhausted. Cannot query for new labels.")
                self.budget_exhausted = True
                return None
            
            if num_to_query > remaining_budget:
                logger.warning(f"Query budget limit ({remaining_budget} remaining) reached. "
                              f"Querying only {remaining_budget} out of {num_to_query} samples.")
                num_to_query = remaining_budget
                inputs = inputs[:num_to_query]
                
                if inputs.numel() == 0:
                    return None
        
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
            self.queries_used += batch_inputs.size(0)
            
            # Check if budget is exhausted after this batch
            if self.query_budget is not None and self.queries_used >= self.query_budget:
                logger.info(f"Query budget of {self.query_budget} reached during query.")
                self.budget_exhausted = True
                break
        
        # Combine all predictions
        if predicted_labels:
            all_predicted_labels = torch.cat(predicted_labels, dim=0)
        else:
            all_predicted_labels = torch.tensor([], device=self.device)
        
        end_time = time.time()
        logger.info(f"Querying finished in {end_time - start_time:.2f} seconds. "
                   f"Total queries used: {self.queries_used}")
        
        # Ensure consistent sizes
        if inputs.size(0) != all_predicted_labels.size(0):
            logger.error(f"Mismatch in number of inputs ({inputs.size(0)}) "
                        f"and received labels ({all_predicted_labels.size(0)}). Returning None.")
            return None
        
        # Move data to CPU for dataset creation
        return TensorDataset(inputs.cpu(), all_predicted_labels.cpu())
    
    def _compute_jacobian_signs_batch(self, inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Computes the sign of the Jacobian entries for a batch of inputs: sgn(JF[Õ(x)]).
        
        Args:
            inputs: Input data
            labels: Target labels
            
        Returns:
            Signs of the Jacobian entries
        """
        if not hasattr(self.stolen_model, 'model') or not isinstance(self.stolen_model.model, nn.Module):
            raise RuntimeError("Substitute model not initialized or not nn.Module.")
        
        substitute_nn_model: nn.Module = self.stolen_model.model
        substitute_nn_model.eval()
        
        inputs.requires_grad_(True)
        labels = labels.detach()
        jacobian_signs = torch.zeros_like(inputs)
        
        try:
            outputs = substitute_nn_model(inputs)
            relevant_outputs = outputs.gather(1, labels.unsqueeze(1)).squeeze()
            
            input_grads_list = []
            for i in range(inputs.size(0)):
                if inputs.grad is not None:
                    inputs.grad.zero_()
                
                # Need retain_graph=True if model is complex (e.g. shared layers in RNNs)
                retain = i < inputs.size(0) - 1
                relevant_outputs[i].backward(retain_graph=retain)
                
                if inputs.grad is not None:
                    input_grads_list.append(inputs.grad[i].clone())
                else:
                    input_grads_list.append(torch.zeros_like(inputs[i]))
            
            input_grads = torch.stack(input_grads_list)
            jacobian_signs = input_grads.sign()
            
        except Exception as e:
            logger.error(f"Error during Jacobian computation: {e}")
            jacobian_signs = torch.zeros_like(inputs)
            
        finally:
            if inputs.grad is not None:
                inputs.grad.zero_()
            inputs.requires_grad_(False)
            substitute_nn_model.train()
        
        return jacobian_signs
    
    def get_attack_info(self) -> Dict[str, Any]:
        """
        Returns information about the attack.
        
        Returns:
            Dictionary with attack information
        """
        info = super().get_attack_info()
        info.update({
            'attack_specific_params': {
                'num_substitute_epochs': self.num_substitute_epochs,
                'jacobian_step_size': self.jacobian_step_size,
                'epochs_per_substitute_epoch': self.epochs_per_substitute_epoch,
                'lr_substitute': self.lr_substitute,
                'data_range': self.data_range,
                'query_budget': self.query_budget,
                'queries_used': self.queries_used
            }
        })
        return info
