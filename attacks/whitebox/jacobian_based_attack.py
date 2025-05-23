"""
Jacobian-based Attack implementation.

This module provides an implementation of the Jacobian-based Attack for model stealing.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import random
from attacks.utils.targeted_mifgsm import targeted_mifgsm_attack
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
            labels = self.resource_manager.to_device(labels) # Keep original labels for y_orig_label_scalar

            # Get num_classes and data_range from target model
            num_classes = self.target_model.get_model_info().get('output_classes')
            if num_classes is None:
                raise ValueError("Number of output classes not found in target model info.")
            data_range = self.target_model.get_model_info().get('data_range', (0.0, 1.0))

            adv_examples_list = []
            for i in range(inputs.size(0)):
                current_sample = inputs[i:i+1]
                
                with torch.no_grad():
                    original_pred, _ = self.target_model.predict(current_sample)
                    original_pred_label = original_pred[0].item()

                possible_target_labels = [l for l in range(num_classes) if l != original_pred_label]

                if not possible_target_labels:
                    logger.warning(f"Skipping sample {i} as no alternative target labels found (num_classes: {num_classes}, original_pred: {original_pred_label}).")
                    continue
                
                selected_target_class_idx = random.choice(possible_target_labels)
                target_label = torch.tensor([selected_target_class_idx], device=self.device, dtype=torch.long)

                # Generate adversarial example using targeted_mifgsm_attack
                # Assuming self.target_model.model exists and is the nn.Module
                adv_sample = targeted_mifgsm_attack(
                    model=self.target_model.model,
                    loss_fn=self.loss_fn,
                    x=current_sample,
                    target_labels=target_label,
                    eps=self.fgsm_epsilon,
                    alpha=self.fgsm_epsilon / 10.0, # or a different alpha like 2/255
                    steps=10,
                    decay=1.0,
                    data_range=data_range,
                    device=self.device
                )
                
                # Get prediction from substitute model for the adversarial example
                with torch.no_grad():
                    adv_pred_stolen, _ = self.stolen_model.predict(adv_sample) # adv_sample is (1, C, H, W)
                    creation_time_pred_scalar = adv_pred_stolen[0].item()

                # Store information about the adversarial example immediately
                self.store_adversarial_example(
                    original_image=inputs[i:i+1].squeeze(0), # current_sample is inputs[i:i+1]
                    adversarial_image=adv_sample.squeeze(0),
                    creation_time_prediction=creation_time_pred_scalar,
                    original_class=labels[i].item(), # Original label for the current sample
                    target_class=selected_target_class_idx, # The class targeted by the attack
                    epsilon=self.fgsm_epsilon,
                    num_iterations=10 # Matching the steps in targeted_mifgsm_attack
                )
                adv_examples_list.append(adv_sample)

            if adv_examples_list:
                inputs_adv = torch.cat(adv_examples_list, dim=0)
            else:
                # Create an empty tensor with the correct shape if no adversarial examples were generated
                inputs_adv = torch.empty((0,) + inputs.shape[1:], dtype=inputs.dtype, device=inputs.device)
            
            # Add to collection (inputs_adv contains all adversarial examples for the current batch)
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
