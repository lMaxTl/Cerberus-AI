import time
import torch
from torch.utils.data import DataLoader
import itertools
from typing import Optional, Tuple, Callable, List, Any
import logging

from core.resource_manager import ResourceManager 
from distributed.distributed_attack_manager import DistributedAttackManager
from models.base_model import BaseModel
from models.interfaces.model_interface import ModelInterface

logger = logging.getLogger(__name__)

class BenignModelWrapper(ModelInterface):
    """
    Wraps a model to ensure all its predictions are marked as non-attacker queries.
    Delegates all other ModelInterface methods to the original model.
    """
    def __init__(self, original_model: ModelInterface):
        self._original_model = original_model
        # Attempt to get device, model, model_name, loss_fn, optimizer from original_model
        # These might not exist on all ModelInterface implementations, so use getattr
        self.device = getattr(original_model, 'device', torch.device("cpu"))
        self.model = getattr(original_model, 'model', None) 
        self.model_name = getattr(original_model, 'model_name', "WrappedModel") 
        self.loss_fn = getattr(original_model, 'loss_fn', None) 
        self.optimizer = getattr(original_model, 'optimizer', None) 

    def predict(self, inputs: Any, is_attacker_query: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Core purpose: ensure benign queries are marked as such
        return self._original_model.predict(inputs, is_attacker_query=False)

    def train(self, train_loader, *args, **kwargs):
        if hasattr(self._original_model, 'train') and callable(getattr(self._original_model, 'train')):
            return self._original_model.train(train_loader, *args, **kwargs)
        raise NotImplementedError("The wrapped model does not implement 'train'")

    def evaluate(self, test_loader) -> float:
        if hasattr(self._original_model, 'evaluate') and callable(getattr(self._original_model, 'evaluate')):
            return self._original_model.evaluate(test_loader)
        raise NotImplementedError("The wrapped model does not implement 'evaluate'")

    def save(self, path: str) -> None:
        if hasattr(self._original_model, 'save') and callable(getattr(self._original_model, 'save')):
            self._original_model.save(path)
        else:
            raise NotImplementedError("The wrapped model does not implement 'save'")

    def load(self, path: str) -> None:
        if hasattr(self._original_model, 'load') and callable(getattr(self._original_model, 'load')):
            self._original_model.load(path)
        else:
            raise NotImplementedError("The wrapped model does not implement 'load'")

    def get_parameters(self):
        if hasattr(self._original_model, 'get_parameters') and callable(getattr(self._original_model, 'get_parameters')):
            return self._original_model.get_parameters()
        raise NotImplementedError("The wrapped model does not implement 'get_parameters'")

    def get_model_info(self) -> dict:
        if hasattr(self._original_model, 'get_model_info') and callable(getattr(self._original_model, 'get_model_info')):
            info = self._original_model.get_model_info()
        else:
            info = {"model_name": self.model_name if self.model_name else "UnknownWrappedModel"}
        info['wrapper'] = 'BenignModelWrapper'
        return info

    def is_classifier(self) -> bool:
        if hasattr(self._original_model, 'is_classifier') and callable(getattr(self._original_model, 'is_classifier')):
            return self._original_model.is_classifier()
        # Default assumption if not specified
        logger.warning("Wrapped model does not implement 'is_classifier'. Assuming True.")
        return True
    
    def to(self, device: torch.device):
        # This wrapper itself doesn't hold parameters directly, but the original model might.
        # The original model's `to` method should handle device transfer of its parameters.
        if hasattr(self._original_model, 'to') and callable(getattr(self._original_model, 'to')):
            self._original_model.to(device)
        self.device = device # Update the wrapper's device attribute
        return self


class BenignUser:
    """
    Simulates a benign user querying the target model using validation data.
    """
    def __init__(
        self,
        validation_loader: DataLoader,
        target_model: BaseModel, # Should be ModelInterface for generality
        distributed_manager: Optional[DistributedAttackManager] = None,
        device: Optional[str] = None, 
    ):
        """
        Initializes the BenignUser simulator.

        Args:
            validation_loader: DataLoader providing benign query data (e.g., validation set).
                               Assumes it yields tuples like (inputs, [labels]).
            target_model: The model instance to query.
            distributed_manager: Optional DistributedAttackManager to route queries through.
            device: The device string ('cpu', 'cuda', etc.) to use if not using distributed manager.
        """
        self.validation_loader = validation_loader
        self.validation_iterator = itertools.cycle(self.validation_loader)
        self.distributed_manager = distributed_manager
        
        # Ensure target_model is wrapped correctly for benign queries
        if not isinstance(target_model, BenignModelWrapper):
            self.target_model = BenignModelWrapper(target_model)
        else:
            self.target_model = target_model


        preferred_device_str: Optional[str] = None
        if isinstance(device, torch.device):
            preferred_device_str = str(device)
        elif isinstance(device, str):
            preferred_device_str = device

        self.resource_manager = ResourceManager(preferred_device=preferred_device_str)
        self.device = self.resource_manager.get_device() # This is the device BenignUser will use for its own ops

        self._query_count_internal = 0
        self.queried_inputs_list: List[torch.Tensor] = [] # Stores inputs on CPU
        
        logger.info(f"BenignUser initialized. Device for local (non-distributed) queries: {self.device}")

    def _get_next_batch(self, num_samples: int) -> Optional[torch.Tensor]:
        """
        Fetches the next batch of data from the validation_iterator.

        Args:
            num_samples: The total number of samples to fetch.

        Returns:
            A tensor containing the fetched input samples, always on CPU.
            Returns None if fetching fails or no samples are collected.
        """
        inputs_collected_list = []
        num_collected = 0
        
        # It's possible the validation_loader has a batch size smaller than num_samples,
        # or larger. This loop handles collecting exactly num_samples.
        while num_collected < num_samples:
            try:
                # Assuming validation_loader yields (inputs, labels) or just (inputs)
                batch_data = next(self.validation_iterator)
                if isinstance(batch_data, (list, tuple)):
                    batch_inputs = batch_data[0]
                else:
                    batch_inputs = batch_data
                
                # Ensure batch_inputs is a tensor
                if not isinstance(batch_inputs, torch.Tensor):
                    logger.warning(f"BenignUser: Item from validation_loader is not a tensor. Type: {type(batch_inputs)}. Skipping batch.")
                    continue # Or handle conversion if appropriate

                remaining_needed = num_samples - num_collected
                samples_to_take_from_batch = min(batch_inputs.size(0), remaining_needed)
                
                inputs_collected_list.append(batch_inputs[:samples_to_take_from_batch].cpu()) # Collect on CPU
                num_collected += samples_to_take_from_batch

            except StopIteration: # Should not happen with itertools.cycle
                logger.error("BenignUser validation iterator unexpectedly stopped. This indicates an issue with the DataLoader or itertools.cycle.")
                return None
            except Exception as e:
                logger.error(f"BenignUser: Error fetching batch from validation_loader: {e}", exc_info=True)
                return None

        if not inputs_collected_list:
            return None

        final_inputs = torch.cat(inputs_collected_list, dim=0)
        
        # Always return on CPU from _get_next_batch.
        # The caller (e.g., BaseAttack.query_target or BenignUser.query)
        # is responsible for moving to the correct device if needed.
        return final_inputs.cpu()


    def query(self, num_queries: int) -> None:
        """
        Simulates benign users making a specific number of queries.
        Stores queried inputs on CPU. Logs query information if store_query_history is enabled in BaseAttack.

        Args:
            num_queries: The number of benign queries to simulate.
        """
        if num_queries <= 0:
            logger.debug(f"BenignUser: num_queries is {num_queries}. No queries will be made.")
            return

        benign_inputs_batch_cpu = self._get_next_batch(num_queries)

        if benign_inputs_batch_cpu is None or benign_inputs_batch_cpu.size(0) == 0:
            logger.warning(f"BenignUser: Could not retrieve {num_queries} samples. Skipping query.")
            return
        
        actual_queries_made = benign_inputs_batch_cpu.size(0)
        # Store a copy of the CPU tensor for potential later analysis
        self.queried_inputs_list.append(benign_inputs_batch_cpu.clone())


        query_start_time = time.time()
        try:
            if self.distributed_manager:
                # distributed_manager.query expects inputs on the device its target_model resides on.
                # However, BenignUser's target_model is a BenignModelWrapper, which uses the original model's device.
                # For simplicity, let's assume distributed_manager.query handles device placement internally or
                # that inputs should be on CPU for it to distribute.
                # The current DistributedAttackManager moves inputs to device sample by sample.
                # So, passing CPU tensor here is fine.
                logger.debug(f"BenignUser: Dispatching {actual_queries_made} benign queries via distributed manager.")
                self.distributed_manager.query(target_model=self.target_model, inputs=benign_inputs_batch_cpu)
            else: 
                # Move to BenignUser's designated device for local prediction
                benign_inputs_batch_device = self.resource_manager.to_device(benign_inputs_batch_cpu)
                logger.debug(f"BenignUser: Processing {actual_queries_made} benign queries locally on device {self.device}.")
                with torch.no_grad():
                    # self.target_model is BenignModelWrapper, its predict method calls original model's predict
                    # with is_attacker_query=False
                    _ = self.target_model.predict(benign_inputs_batch_device) 
            
            self._query_count_internal += actual_queries_made

            # Query history logging for benign queries is now primarily handled by BaseAttack's
            # query_target or query_target_distributed methods if store_query_history is enabled there.
            # BenignUser could have its own history mechanism if needed for standalone use, but
            # for integration with BaseAttack, relying on BaseAttack's history is cleaner to avoid duplication.
            # logger.debug(f"BenignUser successfully processed {actual_queries_made} queries. Total internal: {self._query_count_internal}")

        except Exception as e:
            logger.error(f"BenignUser: Error during query simulation: {e}", exc_info=True)


    def get_query_count_internal(self) -> int:
        """Returns the total number of queries made by this specific benign user simulator instance."""
        return self._query_count_internal

    def get_queried_inputs(self) -> Optional[torch.Tensor]:
        """
        Returns all input tensors queried by this benign user simulator, concatenated.
        All returned tensors are on the CPU.
        """
        if not self.queried_inputs_list:
            return None
        try:
            # Ensure all tensors in the list are indeed tensors before concatenating
            if not all(isinstance(t, torch.Tensor) for t in self.queried_inputs_list):
                logger.error("BenignUser: Non-tensor found in queried_inputs_list. Cannot concatenate.")
                return None
            return torch.cat(self.queried_inputs_list, dim=0)
        except Exception as e:
            logger.error(f"Error concatenating queried inputs: {e}", exc_info=True)
            return None

