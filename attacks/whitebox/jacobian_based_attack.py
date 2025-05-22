"""
Jacobian-based Attack implementation.

This module provides an implementation of the Jacobian-based Attack for model stealing.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import time
import logging
from typing import Any, Dict, List, Optional, Type

from attacks.base_attack import BaseAttack
from models.interfaces.model_interface import ModelInterface
from core.registry import attack_registry

logger = logging.getLogger(__name__)

@attack_registry.register("jacobian_based_attack")
class JacobianBasedAttack(BaseAttack):
    """
    Implementation of the Jacobian-based Attack for model stealing.
    
    This attack generates adversarial examples using the target model and trains
    a substitute model on these examples.
    """
    
    def __init__(
        self,
        target_model: ModelInterface,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: DataLoader, 
        distributed_attack_manager: Optional[Any] = None,
        fgsm_epsilon: float = 0.1, 
        epochs_substitute: int = 10, 
        lr_substitute: float = 0.001, 
        attack_name: str = "JacobianBasedAttack",
        device: str = None,
        **kwargs
    ):
        """
        Initialize the Jacobian-based Attack.
        
        Args:
            target_model: The target model that is being attacked
            substitute_model_class: The class of the model that is trained as a surrogate
            substitute_model_args: Arguments for the constructor of substitute_model_class
            initial_seed_loader: DataLoader with initial, unlabeled data points
            distributed_attack_manager: Manager for distributed attacks
            fgsm_epsilon: Step size for FGSM
            epochs_substitute: Number of epochs for training the substitute model
            lr_substitute: Learning rate for the substitute model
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
        
        self.fgsm_epsilon = fgsm_epsilon
        self.epochs_substitute = epochs_substitute
        self.lr_substitute = lr_substitute
        
        # Get loss function from target model info
        target_model_info = self.target_model.get_model_info()
        loss_function_name = target_model_info.get('loss_function', 'CrossEntropyLoss')
        
        if loss_function_name == 'NLLLoss':
            self.loss_fn = nn.NLLLoss()
        elif loss_function_name == 'CrossEntropyLoss':
            self.loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_function_name}. "
                            "JacobianBasedAttack is designed for models that output LogSoftmax or Logits.")
        
        logger.info(f"Initialized {self.attack_name} targeting {target_model.get_model_info().get('model_name', 'Unknown')} "
                   f"with substitute {self.substitute_model_class.__name__} on device {self.device}")
        logger.info(f"Parameters: FGSM Epsilon={fgsm_epsilon}, Substitute Epochs={epochs_substitute}, "
                   f"Substitute Learning Rate={lr_substitute}")
    
    def _perform_attack(self) -> None:
        """
        Performs the Jacobian-based Attack.
        """
        logger.info(f"\n--- Starting {self.attack_name} Attack ---")
        
        # 1. Generate adversarial training data
        logger.info("\nStep 1: Generating Adversarial Training Data...")
        adversarial_dataset = self._generate_adversarial_data()
        logger.info(f"Generated dataset with {len(adversarial_dataset)} adversarial samples.")
        
        # 2. Train the substitute model on the adversarial data
        logger.info("\nStep 2: Training Substitute Model on Adversarial Data...")
        adv_train_loader = DataLoader(
            adversarial_dataset, 
            batch_size=128, 
            shuffle=True,
            pin_memory=True if self.device.type == 'cuda' else False
        )
        
        self.stolen_model.train(
            adv_train_loader,
            num_epochs=self.epochs_substitute,
            lr=self.lr_substitute
        )
        
        logger.info("Substitute model training complete.")
        logger.info(f"\n--- {self.attack_name} Attack Finished ---")
    
    def _generate_adversarial_data(self) -> TensorDataset:
        """
        Generates adversarial examples using the target model.
        
        Returns:
            TensorDataset with adversarial examples and their predicted labels
        """
        logger.info(f"Generating adversarial examples using target model (epsilon={self.fgsm_epsilon})...")
        start_time = time.time()
        
        # Determine the shape and dtype from the initial seed loader
        example_batch = next(iter(self.initial_seed_loader))
        if isinstance(example_batch, (list, tuple)) and len(example_batch) >= 1:
            example_input = example_batch[0]
        else:
            example_input = example_batch
            
        input_shape = example_input.shape[1:]  # Get shape excluding batch dimension
        input_dtype = example_input.dtype
        
        # Initialize inputs_to_query
        inputs_to_query = torch.empty((0,) + input_shape, dtype=input_dtype, device=self.device)
        
        # Generate adversarial examples
        for batch in self.initial_seed_loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                inputs, labels = batch[0], batch[1]
            else:
                inputs = batch
                labels = torch.zeros(inputs.size(0), dtype=torch.long, device=self.device)
            
            inputs = self.resource_manager.to_device(inputs)
            labels = self.resource_manager.to_device(labels)
            
            # Generate adversarial examples using IFGSM
            inputs_adv = self._generate_ifgsm_examples(inputs, labels)

            # iterate over the generated adversarial examples
            for i in range(inputs_adv.size(0)):
                x_adv_sample = inputs_adv[i:i+1]
                x_orig_sample = inputs[i:i+1]
                y_orig_label_scalar = labels[i].item()
                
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
                    epsilon=self.fgsm_epsilon,
                    num_iterations=10
                )
            
            # Add to collection
            inputs_to_query = torch.cat((inputs_to_query, inputs_adv), dim=0)
        
        # Query the target model for labels
        predicted_labels = []
        batch_size = 32  # Smaller batch size for queries
        
        for i in range(0, inputs_to_query.size(0), batch_size):
            batch_inputs = inputs_to_query[i:i+batch_size]
            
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
        logger.info(f"Adversarial data generation finished in {end_time - start_time:.2f} seconds.")
        
        if inputs_to_query.size(0) != all_predicted_labels.size(0):
            raise ValueError(f"Mismatch in number of inputs ({inputs_to_query.size(0)}) "
                           f"and received labels ({all_predicted_labels.size(0)})")
        
        return TensorDataset(inputs_to_query.cpu(), all_predicted_labels.cpu())
    
    def _generate_ifgsm_examples(self, inputs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Generates adversarial examples using IFGSM.
        
        Args:
            inputs: Input data
            labels: Target labels
            
        Returns:
            Adversarial examples
        """
        # Get model info for data range
        model_info = self.target_model.get_model_info()
        data_range = model_info.get('data_range', (0.0, 1.0))
        min_val, max_val = data_range
        
        # Parameters for IFGSM
        epsilon = self.fgsm_epsilon
        alpha = epsilon / 10.0
        num_iter = 10
        
        # Clone the inputs to avoid modifying the original data
        x_adv = inputs.clone().detach().to(self.device)
        
        # Add small random noise to avoid getting stuck in local minima
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-epsilon/2, epsilon/2)
        x_adv = torch.clamp(x_adv, min_val, max_val)
        
        # Perform IFGSM iterations
        for i in range(num_iter):
            x_adv.requires_grad_(True)
            
            # Forward pass
            if hasattr(self.target_model, 'model'):
                outputs = self.target_model.model(x_adv)
            else:
                # If target_model doesn't have a direct model attribute, use predict
                outputs, _ = self.target_model.predict(x_adv)
            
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
                'fgsm_epsilon': self.fgsm_epsilon,
                'epochs_substitute': self.epochs_substitute,
                'lr_substitute': self.lr_substitute,
            }
        })
        return info
