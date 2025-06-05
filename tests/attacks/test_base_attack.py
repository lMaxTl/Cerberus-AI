import unittest
from unittest.mock import MagicMock, patch, call
import torch
from torch.utils.data import DataLoader, TensorDataset
import random # For mocking random.shuffle

from attacks.base_attack import BaseAttack
from models.interfaces.model_interface import ModelInterface
from distributed.distributed_attack_manager import DistributedAttackManager # For spec

# A dummy model class for testing
class DummyModel(ModelInterface):
    def __init__(self, device='cpu', model_name='dummy_model', **kwargs):
        super().__init__(device=device, **kwargs)
        self.model_name = model_name
        self._device = torch.device(device)
        self.model = torch.nn.Linear(10, 2) 
        self.model.to(self._device)

    def predict(self, inputs: torch.Tensor, is_attacker_query: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = inputs.to(self._device)
        if inputs.ndim == 1: # Handle single sample if not batched
            inputs = inputs.unsqueeze(0)
        
        # Simplified prediction for testing
        with torch.no_grad():
            # Ensure input is float, as Linear layer expects float
            outputs = self.model(inputs.float()) 
        predictions = torch.argmax(outputs, dim=1)
        confidences = torch.softmax(outputs, dim=1)
        return predictions.cpu(), confidences.cpu()

    def evaluate(self, data_loader: DataLoader) -> float:
        correct = 0
        total = 0
        for batch_data in data_loader:
            inputs, labels = batch_data[0], batch_data[1]
            inputs = inputs.to(self._device)
            labels = labels.to(self._device)
            preds, _ = self.predict(inputs) # Use self.predict for evaluation
            correct += (preds == labels.cpu()).sum().item()
            total += labels.size(0)
        return (correct / total) * 100 if total > 0 else 0.0

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_model_info(self) -> dict:
        return {"model_name": self.model_name, "architecture": "DummyArch"}

    def to(self, device: torch.device):
        self._device = device
        self.model.to(device)
        return self

class TestBaseAttack(unittest.TestCase):

    def setUp(self):
        self.mock_target_model = MagicMock(spec=DummyModel)
        self.mock_target_model.get_model_info.return_value = {'model_name': 'TestTargetModel'}
        self.mock_target_model.device = torch.device('cpu')
        # Default predict side_effect for target_model (used for attack queries)
        self.mock_target_model.predict.side_effect = lambda x, is_attacker_query=False: \
            (torch.zeros(x.size(0), dtype=torch.long), torch.ones(x.size(0), 2) * 0.5)

        self.substitute_model_class = DummyModel 
        self.substitute_model_args = {'input_shape': [1,10], 'num_classes': 2, 'model_name': 'TestSubstituteModel'}

        self.patcher_resource_manager = patch('attacks.base_attack.ResourceManager')
        self.mock_resource_manager_class = self.patcher_resource_manager.start()
        self.mock_resource_manager_instance = MagicMock()
        self.mock_resource_manager_instance.get_device.return_value = torch.device('cpu')
        self.mock_resource_manager_instance.to_device = lambda x: x.cpu() if isinstance(x, torch.Tensor) else x
        self.mock_resource_manager_class.return_value = self.mock_resource_manager_instance
        
        self.patcher_benign_user = patch('attacks.base_attack.BenignUser')
        self.MockBenignUserClass = self.patcher_benign_user.start()
        self.mock_benign_user_instance = self.MockBenignUserClass.return_value
        self.mock_benign_user_instance._get_next_batch.return_value = torch.randn(1, 10).cpu() # Ensure CPU tensor
        
        # Mock for the benign_user's wrapped model's predict method
        self.mock_benign_user_instance.target_model = MagicMock(spec=ModelInterface) # It's a BenignModelWrapper
        self.mock_benign_user_instance.target_model.predict.return_value = \
            (torch.tensor([0]), torch.tensor([[1.0, 0.0]]))


    def _create_dummy_loader(self, batch_size=5, num_samples=10, input_dim=10):
        dummy_data = torch.randn(num_samples, input_dim)
        dummy_labels = torch.randint(0, 2, (num_samples,))
        dataset = TensorDataset(dummy_data, dummy_labels)
        return DataLoader(dataset, batch_size=batch_size)

    def _create_attack_instance(self, attack_name="TestAttack", benign_query_percentage=0.0, benign_user_validation_loader=None, distributed_attack_manager=None, store_query_history=False, max_query_history=1000, device='cpu', **kwargs):
        self.mock_target_model.reset_mock() # Reset for each creation
        self.mock_target_model.predict.side_effect = lambda x, is_attacker_query=False: \
            (torch.zeros(x.size(0), dtype=torch.long), torch.ones(x.size(0), 2) * 0.5)
        
        # Reset BenignUser mocks for each instance if they are class-level patches in setUp
        self.MockBenignUserClass.reset_mock()
        self.mock_benign_user_instance.reset_mock()
        self.mock_benign_user_instance._get_next_batch.return_value = torch.randn(1, 10).cpu()
        self.mock_benign_user_instance.target_model = MagicMock(spec=ModelInterface)
        self.mock_benign_user_instance.target_model.predict.return_value = \
            (torch.tensor([0]), torch.tensor([[1.0, 0.0]]))


        current_sub_args = self.substitute_model_args.copy()
        current_sub_args['device'] = device

        return BaseAttack(
            target_model=self.mock_target_model,
            attack_name=attack_name,
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=current_sub_args,
            initial_seed_loader=None, 
            distributed_attack_manager=distributed_attack_manager,
            device=device,
            benign_query_percentage=benign_query_percentage,
            benign_user_validation_loader=benign_user_validation_loader,
            store_query_history=store_query_history,
            max_query_history=max_query_history,
            **kwargs
        )

    def tearDown(self):
        self.patcher_resource_manager.stop()
        self.patcher_benign_user.stop()
        patch.stopall()

    # --- Basic Initialization Tests ---
    def test_initialization(self):
        attack = self._create_attack_instance()
        self.assertIsNone(attack.benign_user)

    def test_benign_user_initialization_success(self):
        dummy_loader = self._create_dummy_loader()
        mock_dist_mgr = MagicMock(spec=DistributedAttackManager)
        attack = self._create_attack_instance(
            benign_query_percentage=0.5,
            benign_user_validation_loader=dummy_loader,
            distributed_attack_manager=mock_dist_mgr, # Pass manager here
            device='cuda'
        )
        self.assertIsNotNone(attack.benign_user)
        self.MockBenignUserClass.assert_called_once_with(
            validation_loader=dummy_loader,
            target_model=self.mock_target_model,
            distributed_manager=mock_dist_mgr, # Check it's passed
            device='cuda'
        )
    
    # --- query_target Tests (Local Interleaved) ---
    def test_query_target_no_benign_interleaving_direct_path(self):
        attack = self._create_attack_instance(benign_query_percentage=0.0) # No benign config
        dummy_inputs = torch.randn(5, 10)
        attack.query_target(dummy_inputs)
        self.mock_target_model.predict.assert_called_once_with(dummy_inputs, is_attacker_query=True)
        self.assertEqual(attack.query_count, 5)
        self.mock_benign_user_instance._get_next_batch.assert_not_called()

    @patch('attacks.base_attack.random.shuffle', side_effect=lambda x: x) 
    def test_query_target_all_benign_interleaved_local(self, mock_shuffle):
        dummy_loader = self._create_dummy_loader()
        attack = self._create_attack_instance(benign_query_percentage=1.0, benign_user_validation_loader=dummy_loader)
        num_queries = 3
        dummy_inputs = torch.randn(num_queries, 10)
        preds, confs = attack.query_target(dummy_inputs)
        self.assertIsNone(preds)
        self.assertIsNone(confs)
        self.mock_target_model.predict.assert_not_called()
        self.assertEqual(self.mock_benign_user_instance._get_next_batch.call_count, num_queries)
        self.assertEqual(self.mock_benign_user_instance.target_model.predict.call_count, num_queries)
        self.assertEqual(attack.query_count, num_queries)

    @patch('attacks.base_attack.random.shuffle', side_effect=lambda x: x.sort(key=lambda q_type: (q_type == 'benign')))
    def test_query_target_mixed_interleaved_local_predictable(self, mock_shuffle_sorted):
        dummy_loader = self._create_dummy_loader()
        attack = self._create_attack_instance(benign_query_percentage=0.5, benign_user_validation_loader=dummy_loader)
        
        original_input1 = torch.randn(1, 10)
        original_input2 = torch.randn(1, 10)
        original_inputs = torch.cat((original_input1, original_input2), dim=0)

        attack_pred1, attack_conf1 = torch.tensor([1]), torch.tensor([[0.1,0.9]])
        attack_pred2, attack_conf2 = torch.tensor([0]), torch.tensor([[0.8,0.2]])
        self.mock_target_model.predict.side_effect = [(attack_pred1, attack_conf1), (attack_pred2, attack_conf2)]
        
        final_preds, final_confs = attack.query_target(original_inputs)
        
        self.assertEqual(self.mock_target_model.predict.call_count, 2)
        self.assertTrue(torch.equal(self.mock_target_model.predict.call_args_list[0][0][0], original_input1))
        self.assertTrue(torch.equal(self.mock_target_model.predict.call_args_list[1][0][0], original_input2))
        self.assertEqual(self.mock_benign_user_instance._get_next_batch.call_count, 2)
        self.assertEqual(self.mock_benign_user_instance.target_model.predict.call_count, 2)
        self.assertEqual(attack.query_count, 4)
        self.assertTrue(torch.equal(final_preds, torch.cat((attack_pred1, attack_pred2))))
        self.assertTrue(torch.equal(final_confs, torch.cat((attack_conf1, attack_conf2))))

    # --- query_target_distributed Tests (Interleaved via DM) ---
    def test_query_target_distributed_no_benign_batch_call(self):
        mock_dist_mgr = MagicMock(spec=DistributedAttackManager)
        attack = self._create_attack_instance(distributed_attack_manager=mock_dist_mgr, benign_query_percentage=0.0)
        
        dummy_inputs = torch.randn(5, 10)
        mock_dist_mgr.query.return_value = (torch.zeros(5, dtype=torch.long), torch.ones(5, 2)*0.5) # Batch response
        
        attack.query_target_distributed(dummy_inputs)
        
        mock_dist_mgr.query.assert_called_once_with(self.mock_target_model, dummy_inputs)
        self.assertEqual(attack.query_count, 5) # 5 from the batch call
        self.mock_benign_user_instance._get_next_batch.assert_not_called()

    @patch('attacks.base_attack.random.shuffle', side_effect=lambda x: x) 
    def test_query_target_distributed_all_benign_interleaved(self, mock_shuffle):
        mock_dist_mgr = MagicMock(spec=DistributedAttackManager)
        dummy_loader = self._create_dummy_loader()
        attack = self._create_attack_instance(
            distributed_attack_manager=mock_dist_mgr,
            benign_query_percentage=1.0,
            benign_user_validation_loader=dummy_loader
        )
        self.assertIsNotNone(attack.benign_user) # BenignUser instance should be created
        
        num_original_queries = 3
        dummy_inputs = torch.randn(num_original_queries, 10) # These attack inputs will be ignored

        # Mock DM query to return single prediction/confidence
        mock_dist_mgr.query.return_value = (torch.tensor([0]), torch.tensor([[1.0, 0.0]]))

        preds, confs = attack.query_target_distributed(dummy_inputs)

        self.assertIsNone(preds) # No attack predictions should be returned
        self.assertIsNone(confs)
        
        self.assertEqual(self.mock_benign_user_instance._get_next_batch.call_count, num_original_queries)
        # Each benign query goes through DM
        self.assertEqual(mock_dist_mgr.query.call_count, num_original_queries)
        for i in range(num_original_queries):
            # Check that DM was called with the BenignUser's wrapped model
            self.assertEqual(mock_dist_mgr.query.call_args_list[i][0][0], self.mock_benign_user_instance.target_model)
        
        self.assertEqual(attack.query_count, num_original_queries)
        self.mock_target_model.predict.assert_not_called() # Original model predict not directly called by BaseAttack

    @patch('attacks.base_attack.random.shuffle', side_effect=lambda x: x.sort(key=lambda q_type: (q_type == 'benign')))
    def test_query_target_distributed_mixed_interleaved_predictable(self, mock_shuffle_sorted):
        mock_dist_mgr = MagicMock(spec=DistributedAttackManager)
        dummy_loader = self._create_dummy_loader()
        attack = self._create_attack_instance(
            distributed_attack_manager=mock_dist_mgr,
            benign_query_percentage=0.5, # 1 attack, 1 benign for each original
            benign_user_validation_loader=dummy_loader
        )
        self.assertIsNotNone(attack.benign_user)

        original_input1 = torch.randn(1, 10)
        original_input2 = torch.randn(1, 10)
        original_inputs = torch.cat((original_input1, original_input2), dim=0) # 2 original attack queries

        # Expected schedule: 2 attack, 2 benign. Sorted: A, A, B, B
        # Mock DM query to return different results for attack vs benign for verification
        # These are single sample predictions
        attack_pred1_dm, attack_conf1_dm = torch.tensor([1]), torch.tensor([[0.1,0.9]])
        attack_pred2_dm, attack_conf2_dm = torch.tensor([0]), torch.tensor([[0.8,0.2]])
        benign_pred_dm, benign_conf_dm = torch.tensor([0]), torch.tensor([[0.7,0.3]]) # Dummy for benign

        # Side effect for distributed_attack_manager.query
        # Based on sorted schedule A, A, B, B:
        mock_dist_mgr.query.side_effect = [
            (attack_pred1_dm, attack_conf1_dm), # Call 1 (Attack 1)
            (attack_pred2_dm, attack_conf2_dm), # Call 2 (Attack 2)
            (benign_pred_dm, benign_conf_dm),   # Call 3 (Benign 1)
            (benign_pred_dm, benign_conf_dm)    # Call 4 (Benign 2)
        ]
        
        # Mock _get_next_batch for benign user
        benign_sample1 = torch.randn(1,10).cpu()
        benign_sample2 = torch.randn(1,10).cpu()
        self.mock_benign_user_instance._get_next_batch.side_effect = [benign_sample1, benign_sample2]

        final_preds, final_confs = attack.query_target_distributed(original_inputs)

        self.assertEqual(mock_dist_mgr.query.call_count, 4) # Total queries in schedule
        
        # Call 1: Attack sample 1
        self.assertEqual(mock_dist_mgr.query.call_args_list[0][0][0], self.mock_target_model)
        self.assertTrue(torch.equal(mock_dist_mgr.query.call_args_list[0][0][1], original_input1))
        # Call 2: Attack sample 2
        self.assertEqual(mock_dist_mgr.query.call_args_list[1][0][0], self.mock_target_model)
        self.assertTrue(torch.equal(mock_dist_mgr.query.call_args_list[1][0][1], original_input2))
        # Call 3: Benign sample 1
        self.assertEqual(mock_dist_mgr.query.call_args_list[2][0][0], self.mock_benign_user_instance.target_model)
        self.assertTrue(torch.equal(mock_dist_mgr.query.call_args_list[2][0][1], benign_sample1))
        # Call 4: Benign sample 2
        self.assertEqual(mock_dist_mgr.query.call_args_list[3][0][0], self.mock_benign_user_instance.target_model)
        self.assertTrue(torch.equal(mock_dist_mgr.query.call_args_list[3][0][1], benign_sample2))

        self.assertEqual(self.mock_benign_user_instance._get_next_batch.call_count, 2)
        self.assertEqual(attack.query_count, 4)

        # Check concatenated results (should be from attack queries only, in original order)
        self.assertTrue(torch.equal(final_preds, torch.cat((attack_pred1_dm, attack_pred2_dm))))
        self.assertTrue(torch.equal(final_confs, torch.cat((attack_conf1_dm, attack_conf2_dm))))

    @patch('attacks.base_attack.BaseAttack.query_target') 
    def test_q_t_distributed_no_manager_fallback(self, mock_query_target_local_interleaved):
        dummy_loader = self._create_dummy_loader()
        attack = self._create_attack_instance(
            distributed_attack_manager=None, 
            benign_query_percentage=0.5, 
            benign_user_validation_loader=dummy_loader
        )
        dummy_inputs = torch.randn(5, 10)
        mock_query_target_local_interleaved.return_value = (MagicMock(), MagicMock()) 

        with patch('attacks.base_attack.logger') as mock_logger:
            attack.query_target_distributed(dummy_inputs)
            mock_logger.warning.assert_called_with(
                f"Attack '{attack.attack_name}': No distributed attack manager available for query_target_distributed. "
                f"Falling back to local query_target, which will perform interleaving if configured."
            )
        mock_query_target_local_interleaved.assert_called_once_with(dummy_inputs)

    # --- Fallback/Original Functionality Tests (No Benign Percentage) ---
    def test_query_target_direct_path_no_benign_config(self): 
        attack = self._create_attack_instance(attack_name="TestQueryDirectNoBenign", benign_query_percentage=0.0)
        dummy_inputs = torch.randn(5, 10)
        attack.query_target(dummy_inputs) 
        self.mock_target_model.predict.assert_called_once_with(dummy_inputs, is_attacker_query=True)
        self.assertEqual(attack.query_count, 5)
        self.mock_benign_user_instance._get_next_batch.assert_not_called() # Ensure no benign activity

    def test_query_target_distributed_batch_path_no_benign_config(self): 
        mock_dist_mgr = MagicMock(spec=DistributedAttackManager)
        attack = self._create_attack_instance(
            attack_name="TestQueryDistBatchNoBenign",
            distributed_attack_manager=mock_dist_mgr,
            benign_query_percentage=0.0 # No benign configuration
        )
        dummy_inputs = torch.randn(7, 10)
        # Mock DM to return batch prediction
        mock_dist_mgr.query.return_value = (torch.zeros(7, dtype=torch.long), torch.ones(7, 2)*0.5) 
        
        attack.query_target_distributed(dummy_inputs)
        
        mock_dist_mgr.query.assert_called_once_with(self.mock_target_model, dummy_inputs)
        self.assertEqual(attack.query_count, 7)
        self.mock_benign_user_instance._get_next_batch.assert_not_called() # Ensure no benign activity


if __name__ == '__main__':
    unittest.main()
