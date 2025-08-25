import torch
from typing import Any, Optional, Tuple
import logging

from models.interfaces.model_interface import ModelInterface
from defenses.interfaces.defense_interface import DefenseInterface
from core.resource_manager import ResourceManager


logger = logging.getLogger(__name__)


class DefendedModel(ModelInterface):
    """
    A wrapper around a ModelInterface that applies a DefenseInterface
    to monitor incoming queries during prediction.
    This class itself implements the ModelInterface.
    """

    def __init__(self, 
                 target_model: ModelInterface, 
                 defense: DefenseInterface, 
                 device: Optional[str] = None): 
        """
        Initializes the DefendedModel.

        Args:
            target_model: The actual target model to be protected.
            defense: The defense mechanism instance to monitor queries.
            device: The device string ('cpu', 'cuda', etc.) to run the model on.
                    If None, ResourceManager will auto-detect.
        """
        self._target_model = target_model 
        self._defense = defense 
        
        self.resource_manager = ResourceManager(preferred_device=device)
        self.device = self.resource_manager.get_device()
        
        logger.info(f"DefendedModel initialized. Target model: {self._target_model.__class__.__name__}, "
                    f"Defense: {self._defense.__class__.__name__}. DefendedModel operating on device: {self.device}")
        logger.info(f"Target model is on device: {getattr(self._target_model, 'device', 'N/A')}")


    @property
    def target_model(self) -> ModelInterface:
        """Returns the original, unwrapped target model."""
        return self._target_model

    @property
    def defense(self) -> DefenseInterface:
        """Returns the defense mechanism instance."""
        return self._defense
        
    @property
    def model(self):
        """
        Returns the underlying nn.Module of the target model, if available.
        Required by some parts of the framework (e.g., if AttackVisualizer
        oder andere Tools direkt auf das nn.Module zugreifen wollen).
        """
        if hasattr(self._target_model, 'model'):
            return self._target_model.model
        logger.warning("Underlying target_model does not have a 'model' attribute (nn.Module).")
        return None

    def train(self, train_loader: torch.utils.data.DataLoader, *args, **kwargs) -> None:
        """Delegates training to the target model."""
        logger.info("DefendedModel: Delegating training to the target model.")
        self._target_model.train(train_loader, *args, **kwargs)

    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> float:
        """
        Delegates evaluation to the target model.
        Defense monitoring is typically NOT active during standard evaluation.
        """
        logger.debug("DefendedModel: Delegating evaluation to the target model.")
        return self._target_model.evaluate(test_loader)

    def predict(self, inputs: Any, is_attacker_query: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Performs prediction using the target model and monitors each query
        with the configured defense mechanism.

        Args:
            inputs: Input data compatible with the target model's predict method.
                    The DefendedModel expects this to be on the correct device OR
                    it will be moved by the target_model's predict method.
            is_attacker_query: Flag indicating if the query is from an attacker.
                               This flag is crucial for the defense mechanism.

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]: Predictions and optional
                                                         probabilities from the target model.
        """  
        # 1. Get prediction from the actual target model.
        predictions_tensor, probabilities_tensor = self._target_model.predict(inputs, is_attacker_query=is_attacker_query)
        
        # 2. Monitor each query with the defense mechanism.
        if isinstance(inputs, torch.Tensor):
            inputs_for_defense_cpu = inputs.detach().cpu()
            predicted_classes_for_defense_cpu = predictions_tensor.detach().cpu()

            num_samples = inputs_for_defense_cpu.size(0)
            for i in range(num_samples):
                single_input_cpu = inputs_for_defense_cpu[i]
                
                # Handle scalar tensor for single sample prediction
                if num_samples == 1 and predicted_classes_for_defense_cpu.ndim == 0:
                    predicted_class_scalar = predicted_classes_for_defense_cpu.item()
                elif predicted_classes_for_defense_cpu.ndim == 1 : 
                    predicted_class_scalar = predicted_classes_for_defense_cpu[i].item()
                else: 
                    logger.error(f"Unerwartete Form für predicted_classes_for_defense_cpu: {predicted_classes_for_defense_cpu.shape}. Überspringe Monitoring für Sample {i}.")
                    continue

                # Provide last outputs to the defense (per-sample) before monitoring
                try:
                    pred_single = None
                    probs_single = None
                    if predictions_tensor is not None:
                        if num_samples == 1 and predictions_tensor.ndim == 0:
                            pred_single = predictions_tensor.detach()
                        elif predictions_tensor.ndim == 1:
                            pred_single = predictions_tensor[i].detach()
                        elif predictions_tensor.ndim == 2:
                            pred_single = predictions_tensor[i:i+1].detach()
                    if probabilities_tensor is not None and isinstance(probabilities_tensor, torch.Tensor):
                        if probabilities_tensor.ndim >= 1:
                            # keep (1, C) shape if available
                            probs_single = probabilities_tensor[i:i+1].detach()
                    self._defense.set_last_outputs(pred_single, probs_single)
                except Exception as e:
                    logger.debug(f"DefendedModel: set_last_outputs failed for sample {i}: {e}")

                self._defense.monitor_query(single_input_cpu, int(predicted_class_scalar), is_attacker_query)

                # The logic if an attack was globally detected and what happens next,
                # (e.g., blocking or altering the query) would be implemented here or in the defense itself.
                # Currently, `monitor_query` only logs and returns a bool.
                # The `DefendedModel` always returns the true predictions.
                # If the defense should actively intervene, it would need to be implemented here.
                # Example:
                # if self._defense.get_detection_state() and self._defense.should_intervene(single_input_cpu, ...):
                #     return self._defense.get_intervention_response(inputs) # Fiktive Methoden

        else:
            logger.warning("DefendedModel received non-Tensor input for prediction. Defense monitoring might be limited or skipped.")

        # 3. Return original predictions and probabilities from the target model
        return predictions_tensor, probabilities_tensor

    def save(self, path: str) -> None:
        """Delegates saving to the target model."""
        logger.info(f"DefendedModel: Delegating save to target model at {path}")
        self._target_model.save(path)

    def load(self, path: str) -> None:
        """Delegates loading to the target model."""
        logger.info(f"DefendedModel: Delegating load to target model from {path}")
        self._target_model.load(path)

    def get_parameters(self):
        """Delegates getting parameters to the target model."""
        return self._target_model.get_parameters()

    def get_model_info(self) -> dict:
        """Returns info from the target model and adds defense information."""
        info = self._target_model.get_model_info()
        info['is_defended'] = True
        info['defense_mechanism'] = self._defense.__class__.__name__
        info['current_defense_stats'] = self._defense.get_stats() 
        return info

    def is_classifier(self) -> bool:
        """Delegates classifier check to the target model."""
        return self._target_model.is_classifier()

    def set_current_client(self, client_id: str) -> None:
        """
        Sets the current client ID for defenses that support client-specific contexts.
        This method will call `set_current_client` on the underlying defense mechanism
        if it has such a method.
        """
        if hasattr(self._defense, 'set_current_client'):
            self._defense.set_current_client(client_id)
        else:
            # Log a warning if the defense doesn't support this, but don't fail.
            # Some defenses might not be client-aware.
            logger.debug(f"Defense {self._defense.__class__.__name__} does not have a "
                         "set_current_client method. Client ID not set for defense.")
    