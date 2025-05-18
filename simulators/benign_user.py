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
        self.device = getattr(original_model, 'device', torch.device("cpu"))
        self.model = getattr(original_model, 'model', None) 
        self.model_name = getattr(original_model, 'model_name', None) 
        self.loss_fn = getattr(original_model, 'loss_fn', None) 
        self.optimizer = getattr(original_model, 'optimizer', None) 

    def predict(self, inputs: Any, is_attacker_query: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self._original_model.predict(inputs, is_attacker_query=False)

    def train(self, train_loader, *args, **kwargs):
        return self._original_model.train(train_loader, *args, **kwargs)

    def evaluate(self, test_loader) -> float:
        return self._original_model.evaluate(test_loader)

    def save(self, path: str) -> None:
        self._original_model.save(path)

    def load(self, path: str) -> None:
        self._original_model.load(path)

    def get_parameters(self):
        return self._original_model.get_parameters()

    def get_model_info(self) -> dict:
        info = self._original_model.get_model_info()
        info['wrapper'] = 'BenignModelWrapper'
        return info

    def is_classifier(self) -> bool:
        return self._original_model.is_classifier()

class BenignUser:
    """
    Simulates a benign user querying the target model using validation data.
    """
    def __init__(
        self,
        validation_loader: DataLoader,
        target_model: BaseModel,
        distributed_manager: Optional[DistributedAttackManager] = None,
        device: Optional[str] = None, # Akzeptiert String für Device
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
        self.target_model = BenignModelWrapper(target_model)

        preferred_device_str: Optional[str] = None
        if isinstance(device, torch.device):
            preferred_device_str = str(device)
        elif isinstance(device, str):
            preferred_device_str = device

        self.resource_manager = ResourceManager(preferred_device=preferred_device_str)
        self.device = self.resource_manager.get_device()

        self._query_count_internal = 0
        self.queried_inputs_list: List[torch.Tensor] = []
        
        logger.info(f"BenignUser initialized. Device for local queries: {self.device}")

    def _get_next_batch(self, num_samples: int) -> Optional[torch.Tensor]:
        """
        Fetches the next batch of data, handling the iterator and ensuring the
        correct number of samples is returned.

        Args:
            num_samples: The total number of samples to fetch.

        Returns:
            A tensor containing the fetched input samples, or None if fetching fails.
            The tensor is on CPU if a distributed_manager is used, otherwise on self.device.
        """
        inputs_collected_list = []
        num_collected = 0
        
        while num_collected < num_samples:
            try:
                batch_inputs, _ = next(self.validation_iterator) 
                
                remaining_needed = num_samples - num_collected
                samples_to_take_from_batch = min(batch_inputs.size(0), remaining_needed)
                
                inputs_collected_list.append(batch_inputs[:samples_to_take_from_batch])
                num_collected += samples_to_take_from_batch

            except StopIteration:
                logger.error("BenignUser validation iterator unexpectedly stopped. This should not happen with itertools.cycle.")
                return None
        
        if not inputs_collected_list:
            return None

        final_inputs = torch.cat(inputs_collected_list, dim=0)
        
        if self.distributed_manager:
            return final_inputs.cpu()
        else:
            return self.resource_manager.to_device(final_inputs)


    def query(self, num_queries: int) -> None:
        """
        Simulates benign users making a specific number of queries.

        Args:
            num_queries: The number of benign queries to simulate.
        """
        if num_queries <= 0:
            logger.info("BenignUser: num_queries is 0 or negative. No queries will be made.")
            return

        benign_inputs_batch = self._get_next_batch(num_queries)

        if benign_inputs_batch is None or benign_inputs_batch.size(0) == 0:
            logger.warning(f"BenignUser: Could not retrieve {num_queries} samples. Skipping query.")
            return
        
        actual_queries_made = benign_inputs_batch.size(0)
        logger.info(f"BenignUser: Simulating {actual_queries_made} benign queries...")

        self.queried_inputs_list.append(benign_inputs_batch.cpu().clone())

        try:
            if self.distributed_manager:

                num_clients = self.distributed_manager.attack_config.num_clients
                batch_per_client = actual_queries_made // num_clients
                remainder = actual_queries_made % num_clients

                current_pos = 0
                for i in range(num_clients):
                    client_batch_size = batch_per_client + (1 if i < remainder else 0)
                    if client_batch_size == 0:
                        continue
                    
                    client_inputs = benign_inputs_batch[current_pos : current_pos + client_batch_size]
                    current_pos += client_batch_size

                    self.distributed_manager.query(target_model=self.target_model, inputs=client_inputs)

            else: 
                 with torch.no_grad():
                    _ = self.target_model.predict(benign_inputs_batch)
                    

            self._query_count_internal += actual_queries_made

        except Exception as e:
            logger.error(f"BenignUser: Error during query simulation: {e}", exc_info=True)


    def get_query_count_internal(self) -> int:
        """Returns the total number of queries made by this specific benign user simulator instance."""
        return self._query_count_internal

    def get_queried_inputs(self) -> Optional[torch.Tensor]:
        """
        Returns all input tensors queried by this benign user simulator, concatenated.
        Alle zurückgegebenen Tensoren sind auf der CPU.
        """
        if not self.queried_inputs_list:
            return None
        try:
            return torch.cat(self.queried_inputs_list, dim=0)
        except Exception as e:
            logger.error(f"Error concatenating queried inputs: {e}")
            return None
