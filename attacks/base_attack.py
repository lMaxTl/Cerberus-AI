"""
Base attack implementation.

This module provides a base implementation of the AttackInterface with common functionality
that can be reused by specific attack implementations.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Type
import torch
from torch.utils.data import DataLoader

from attacks.interfaces.attack_interface import AttackInterface
from models.interfaces.model_interface import ModelInterface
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
        target_model: ModelInterface,
        attack_name: str,
        substitute_model_class: Type[ModelInterface],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: Optional[DataLoader] = None,
        distributed_attack_manager: Optional[Any] = None,
        device: str = None,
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
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.target_model = target_model
        self.attack_name = attack_name
        self.substitute_model_class = substitute_model_class
        self.substitute_model_args = substitute_model_args
        self.initial_seed_loader = initial_seed_loader
        self.distributed_attack_manager = distributed_attack_manager
        
        self.resource_manager = ResourceManager(preferred_device=device)
        self.device = self.resource_manager.get_device()
        
        # Ensure device is included in substitute model args
        if 'device' not in self.substitute_model_args:
            self.substitute_model_args['device'] = str(self.device)
        
        # Initialize the stolen model
        self.stolen_model = self.substitute_model_class(**self.substitute_model_args)
        
        # Query tracking
        self.query_count = 0
        self.query_history = []
        self.store_query_history = kwargs.get('store_query_history', False)
        self.max_query_history = kwargs.get('max_query_history', 1000)
        
        # Performance metrics
        self.metrics = {}
        
        logger.info(f"Initialized {self.attack_name} targeting {target_model.get_model_info().get('model_name', 'Unknown')} "
                   f"with substitute {self.substitute_model_class.__name__} on device {self.device}")
    
    def steal_model(self) -> ModelInterface:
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
    
    def query_target(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Queries the target model with the given inputs.
        
        Args:
            inputs: Input data
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        # Move inputs to the correct device
        inputs = self.resource_manager.to_device(inputs)
        
        # Query the target model
        start_time = time.time()
        predictions, confidences = self.target_model.predict(inputs, is_attacker_query=True)
        end_time = time.time()
        
        # Update query count
        self.query_count += inputs.size(0)
        
        # Store query information if enabled
        if self.store_query_history:
            query_info = {
                'timestamp': time.time(),
                'inputs': inputs.cpu().clone(),
                'inputs_shape': inputs.shape,
                'query_time': end_time - start_time
            }
            self.query_history.append(query_info)
            
            # Limit history size
            if len(self.query_history) > self.max_query_history:
                self.query_history = self.query_history[-self.max_query_history:]
        
        return predictions, confidences
    
    def query_target_distributed(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Queries the target model using the distributed attack manager.
        
        Args:
            inputs: Input data
            
        Returns:
            Tuple of (predicted_labels, confidence_scores)
        """
        if self.distributed_attack_manager is None:
            logger.warning("No distributed attack manager available. Using direct query.")
            return self.query_target(inputs)
        
        # Move inputs to the correct device
        inputs = self.resource_manager.to_device(inputs)
        
        # Query using distributed manager
        start_time = time.time()
        predictions, confidences = self.distributed_attack_manager.query(self.target_model, inputs)
        end_time = time.time()
        
        # Update query count (distributed manager also tracks this)
        self.query_count += inputs.size(0)
        
        # Store query information if enabled
        if self.store_query_history:
            query_info = {
                'timestamp': time.time(),
                'inputs': inputs.cpu().clone(),
                'inputs_shape': inputs.shape,
                'query_time': end_time - start_time,
                #'outputs_predictions': predictions.cpu().clone(), 
                #'outputs_confidences': confidences.cpu().clone() if confidences is not None else None, 
                'distributed': True                
            }
            self.query_history.append(query_info)
            
            # Limit history size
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
            
            inputs = self.resource_manager.to_device(inputs)
            
            # Get predictions from both models
            target_preds, _ = self.target_model.predict(inputs, is_attacker_query=False)
            stolen_preds, _ = self.stolen_model.predict(inputs)
            
            # Count agreements
            agreement_count += (target_preds == stolen_preds).sum().item()
            total_samples += inputs.size(0)
        
        # Calculate agreement percentage
        agreement_percentage = (agreement_count / total_samples) * 100 if total_samples > 0 else 0
        
        return agreement_percentage
    
    def get_stolen_model(self) -> ModelInterface:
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
        
        # Create entry for the adversarial example
        query_info = {
            'timestamp': time.time(),
            'is_adversarial_example': True,
            'original_image': original_image.cpu().clone() if original_image is not None else None,
            'adversarial_image': adversarial_image.cpu().clone() if adversarial_image is not None else None,
            'creation_time_prediction': creation_time_prediction,
            'original_class': original_class,
            'target_class': target_class,
            **additional_info
        }
        
        self.query_history.append(query_info)
        
        # Limit history size if applicable
        if hasattr(self, 'max_query_history') and len(self.query_history) > self.max_query_history:
            self.query_history = self.query_history[-self.max_query_history:]
        
        logger.debug("Stored adversarial example information in query history.")
