import unittest
from unittest.mock import MagicMock, patch, call
import torch
from torch.utils.data import DataLoader, TensorDataset

from attacks.base_attack import BaseAttack
from models.interfaces.model_interface import ModelInterface
# Assuming core.resource_manager.ResourceManager can be mocked or a dummy version used
# from core.resource_manager import ResourceManager # This might not be needed if mocked

# A dummy model class for testing
class DummyModel(ModelInterface):
    def __init__(self, device='cpu', model_name='dummy_model', **kwargs):
        super().__init__(device=device, **kwargs)
        self.model_name = model_name
        self._device = torch.device(device)
        # Mock the underlying model if it's complex, or use a simple nn.Module
        self.model = torch.nn.Linear(10, 2) # Example simple model
        self.model.to(self._device)

    def predict(self, inputs: torch.Tensor, is_attacker_query: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        inputs = inputs.to(self._device)
        with torch.no_grad():
            outputs = self.model(inputs)
        # Simulate predictions (e.g., class indices) and confidences
        predictions = torch.argmax(outputs, dim=1)
        confidences = torch.softmax(outputs, dim=1)
        return predictions.cpu(), confidences.cpu()

    def evaluate(self, data_loader: DataLoader) -> float:
        # Simplified evaluation
        correct = 0
        total = 0
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(self._device), labels.to(self._device)
            preds, _ = self.predict(inputs)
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
        self.mock_target_model.device = torch.device('cpu') # Add device attribute

        self.substitute_model_class = DummyModel
        self.substitute_model_args = {'input_dim': 10, 'output_dim': 2, 'model_name': 'TestSubstituteModel'}

        # Mock ResourceManager
        self.patcher_resource_manager = patch('attacks.base_attack.ResourceManager')
        self.mock_resource_manager_class = self.patcher_resource_manager.start()
        self.mock_resource_manager_instance = MagicMock()
        self.mock_resource_manager_instance.get_device.return_value = torch.device('cpu')
        self.mock_resource_manager_instance.to_device = lambda x: x # Pass through
        self.mock_resource_manager_class.return_value = self.mock_resource_manager_instance


    def tearDown(self):
        self.patcher_resource_manager.stop()

    def test_initialization(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAttack",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            device='cpu'
        )
        self.assertEqual(attack.attack_name, "TestAttack")
        self.assertIsNotNone(attack.stolen_model)
        self.assertTrue(isinstance(attack.stolen_model, DummyModel))
        self.assertEqual(attack.stolen_model.model_name, "TestSubstituteModel")
        self.assertEqual(attack.query_count, 0)
        self.assertEqual(attack.metrics, {})
        self.assertEqual(str(attack.device), 'cpu')
        self.mock_resource_manager_class.assert_called_once_with(preferred_device='cpu')
        self.assertIn('device', attack.substitute_model_args)
        self.assertEqual(attack.substitute_model_args['device'], 'cpu')


    def test_initialization_with_initial_seed_loader(self):
        mock_loader = MagicMock(spec=DataLoader)
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAttackSeed",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            initial_seed_loader=mock_loader,
            device='cuda'
        )
        self.assertEqual(attack.initial_seed_loader, mock_loader)
        self.mock_resource_manager_class.assert_called_once_with(preferred_device='cuda')
        self.mock_resource_manager_instance.get_device.assert_called_once()


    def test_get_stolen_model_before_attack(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAttack",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        # Stolen model is initialized in constructor, so this should not raise error
        stolen_model = attack.get_stolen_model()
        self.assertIsNotNone(stolen_model)
        self.assertTrue(isinstance(stolen_model, DummyModel))

    def test_get_query_count(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAttack",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        self.assertEqual(attack.get_query_count(), 0)
        attack.query_count = 100 # Simulate some queries
        self.assertEqual(attack.get_query_count(), 100)

    def test_get_attack_info(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAttackInfo",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            device='cpu'
        )
        attack.query_count = 50
        attack.metrics = {'accuracy': 0.9}
        
        info = attack.get_attack_info()
        
        self.assertEqual(info['attack_name'], "TestAttackInfo")
        self.assertEqual(info['target_model'], "TestTargetModel")
        self.assertEqual(info['substitute_model'], "DummyModel")
        self.assertEqual(info['query_count'], 50)
        self.assertEqual(info['metrics'], {'accuracy': 0.9})
        self.assertEqual(info['device'], 'cpu')

    @patch.object(BaseAttack, '_perform_attack', return_value=None)
    def test_steal_model_success(self, mock_perform_attack):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestSteal",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        attack.query_count = 120 # Simulate queries during _perform_attack

        stolen_model = attack.steal_model()

        mock_perform_attack.assert_called_once()
        self.assertIsNotNone(stolen_model)
        self.assertTrue(isinstance(stolen_model, DummyModel))
        self.assertIn('execution_time', attack.metrics)
        self.assertGreaterEqual(attack.metrics['execution_time'], 0)
        self.assertEqual(attack.metrics['query_count'], 120)

    @patch.object(BaseAttack, '_perform_attack', side_effect=Exception("Attack Failed"))
    def test_steal_model_failure(self, mock_perform_attack):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestStealFail",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        with self.assertRaisesRegex(Exception, "Attack Failed"):
            attack.steal_model()
        
        mock_perform_attack.assert_called_once()
        # Check if execution time is recorded even on failure, if desired
        # For now, let's assume it might not be, or could be optional.
        # self.assertNotIn('execution_time', attack.metrics) # Or check it's there but query_count is 0


    def test_perform_attack_not_implemented(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAbstract",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        with self.assertRaises(NotImplementedError):
            attack._perform_attack()

    def test_query_target(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestQuery",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=False # Test without history first
        )
        
        dummy_inputs = torch.randn(5, 10)
        mock_predictions = torch.randint(0, 2, (5,))
        mock_confidences = torch.rand(5, 2)
        
        self.mock_target_model.predict.return_value = (mock_predictions, mock_confidences)
        
        preds, confs = attack.query_target(dummy_inputs)
        
        self.mock_resource_manager_instance.to_device.assert_called_once_with(dummy_inputs)
        self.mock_target_model.predict.assert_called_once()
        # Check that the first argument to predict is dummy_inputs (or whatever to_device returns)
        self.assertTrue(torch.equal(self.mock_target_model.predict.call_args[0][0], dummy_inputs))
        self.assertEqual(self.mock_target_model.predict.call_args[1]['is_attacker_query'], True)

        self.assertEqual(attack.query_count, 5)
        self.assertTrue(torch.equal(preds, mock_predictions))
        self.assertTrue(torch.equal(confs, mock_confidences))
        self.assertEqual(len(attack.query_history), 0)


    def test_query_target_with_history(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestQueryHistory",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=True,
            max_query_history=2 # Test history limit
        )
        
        dummy_inputs1 = torch.randn(3, 10)
        dummy_inputs2 = torch.randn(2, 10)
        
        self.mock_target_model.predict.side_effect = [
            (torch.randint(0, 2, (3,)), torch.rand(3, 2)),
            (torch.randint(0, 2, (2,)), torch.rand(2, 2))
        ]
        
        attack.query_target(dummy_inputs1)
        self.assertEqual(attack.query_count, 3)
        self.assertEqual(len(attack.query_history), 1)
        self.assertTrue(torch.equal(attack.query_history[0]['inputs'], dummy_inputs1.cpu()))
        self.assertEqual(attack.query_history[0]['inputs_shape'], dummy_inputs1.shape)
        
        attack.query_target(dummy_inputs2)
        self.assertEqual(attack.query_count, 5) # 3 + 2
        self.assertEqual(len(attack.query_history), 2) # Max history
        self.assertTrue(torch.equal(attack.query_history[1]['inputs'], dummy_inputs2.cpu()))

        # Query again to see if history is limited
        dummy_inputs3 = torch.randn(1, 10)
        self.mock_target_model.predict.return_value = (torch.randint(0, 2, (1,)), torch.rand(1,2))
        attack.query_target(dummy_inputs3)
        self.assertEqual(attack.query_count, 6)
        self.assertEqual(len(attack.query_history), 2) # Still 2 due to max_query_history
        self.assertTrue(torch.equal(attack.query_history[0]['inputs'], dummy_inputs2.cpu())) # Oldest (dummy_inputs1) is gone
        self.assertTrue(torch.equal(attack.query_history[1]['inputs'], dummy_inputs3.cpu()))


    def test_query_target_distributed_no_manager(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestQueryDistNoMgr",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            distributed_attack_manager=None
        )
        dummy_inputs = torch.randn(5, 10)
        mock_predictions = torch.randint(0, 2, (5,))
        mock_confidences = torch.rand(5, 2)
        self.mock_target_model.predict.return_value = (mock_predictions, mock_confidences)

        # Patch logger to check for warning
        with patch('attacks.base_attack.logger') as mock_logger:
            preds, confs = attack.query_target_distributed(dummy_inputs)
            mock_logger.warning.assert_called_once_with("No distributed attack manager available. Using direct query.")

        self.mock_target_model.predict.assert_called_once()
        self.assertEqual(attack.query_count, 5)
        self.assertTrue(torch.equal(preds, mock_predictions))

    def test_query_target_distributed_with_manager(self):
        mock_dist_manager = MagicMock()
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestQueryDistWithMgr",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            distributed_attack_manager=mock_dist_manager,
            store_query_history=True
        )
        
        dummy_inputs = torch.randn(7, 10)
        mock_predictions = torch.randint(0, 2, (7,))
        mock_confidences = torch.rand(7, 2)
        
        mock_dist_manager.query.return_value = (mock_predictions, mock_confidences)
        
        preds, confs = attack.query_target_distributed(dummy_inputs)
        
        self.mock_resource_manager_instance.to_device.assert_called_once_with(dummy_inputs)
        mock_dist_manager.query.assert_called_once_with(self.mock_target_model, dummy_inputs)
        self.mock_target_model.predict.assert_not_called() # Should go via manager

        self.assertEqual(attack.query_count, 7)
        self.assertTrue(torch.equal(preds, mock_predictions))
        self.assertTrue(torch.equal(confs, mock_confidences))
        
        self.assertEqual(len(attack.query_history), 1)
        self.assertTrue(attack.query_history[0]['distributed'])


    def test_get_query_history(self):
        attack_no_history = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestGetHistoryNoStore",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=False
        )
        with patch('attacks.base_attack.logger') as mock_logger:
            history = attack_no_history.get_query_history()
            self.assertEqual(history, [])
            mock_logger.warning.assert_called_once()

        attack_with_history = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestGetHistoryStore",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=True
        )
        dummy_inputs = torch.randn(1, 10)
        self.mock_target_model.predict.return_value = (torch.randint(0,2,(1,)), torch.rand(1,2))
        attack_with_history.query_target(dummy_inputs)
        
        history = attack_with_history.get_query_history()
        self.assertEqual(len(history), 1)
        self.assertTrue(torch.equal(history[0]['inputs'], dummy_inputs.cpu()))

    def test_evaluate_attack_no_stolen_model(self):
        # This case is tricky because stolen_model is initialized in __init__
        # To truly test this, we'd need to set attack.stolen_model = None
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestEvalNoModel",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        attack.stolen_model = None # Manually set to None for this test
        mock_test_loader = MagicMock(spec=DataLoader)
        with self.assertRaisesRegex(ValueError, "No stolen model available. Run the attack first."):
            attack.evaluate_attack(mock_test_loader)

    def test_evaluate_attack_success(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestEvalSuccess",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        
        # Mock stolen model's evaluate and predict methods
        attack.stolen_model = MagicMock(spec=DummyModel) # Replace the one from init
        attack.stolen_model.evaluate.return_value = 85.0
        attack.stolen_model.predict.return_value = (torch.tensor([0, 1]), None) # For agreement calculation

        # Mock target model's evaluate and predict methods
        self.mock_target_model.evaluate.return_value = 90.0
        self.mock_target_model.predict.return_value = (torch.tensor([0, 0]), None) # For agreement calculation
        
        # Create a dummy DataLoader
        test_data = TensorDataset(torch.randn(2, 10), torch.tensor([0, 1]))
        test_loader = DataLoader(test_data, batch_size=2)
        
        attack.query_count = 200 # Simulate some queries happened

        metrics = attack.evaluate_attack(test_loader)
        
        attack.stolen_model.evaluate.assert_called_once_with(test_loader)
        self.mock_target_model.evaluate.assert_called_once_with(test_loader)
        
        # Check calls for agreement calculation (one batch in test_loader)
        self.mock_target_model.predict.assert_called_once()
        self.assertTrue(torch.equal(self.mock_target_model.predict.call_args[0][0], test_data.tensors[0]))
        self.assertEqual(self.mock_target_model.predict.call_args[1]['is_attacker_query'], False)

        attack.stolen_model.predict.assert_called_once()
        self.assertTrue(torch.equal(attack.stolen_model.predict.call_args[0][0], test_data.tensors[0]))


        expected_metrics = {
            'stolen_model_accuracy': 85.0,
            'target_model_accuracy': 90.0,
            'model_agreement': 50.0, # (0==0, 1!=0) -> 1 agreement out of 2 samples
            'relative_accuracy': (85.0 / 90.0) * 100,
            'query_count': 200
        }
        self.assertEqual(metrics, expected_metrics)
        self.assertEqual(attack.metrics, expected_metrics)


    def test_calculate_model_agreement_no_stolen_model(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAgreementNoModel",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        attack.stolen_model = None # Manually set
        mock_test_loader = MagicMock(spec=DataLoader)
        agreement = attack._calculate_model_agreement(mock_test_loader)
        self.assertEqual(agreement, 0.0)

    def test_calculate_model_agreement_logic(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAgreementLogic",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args
        )
        
        # Setup models for agreement calculation
        attack.stolen_model = MagicMock(spec=DummyModel)
        
        inputs_batch1 = torch.randn(3, 10)
        labels_batch1 = torch.tensor([0,1,0]) # Not used directly by agreement, but good for DataLoader
        target_preds_b1 = torch.tensor([0, 1, 1])
        stolen_preds_b1 = torch.tensor([0, 1, 0]) # 2 agreements

        inputs_batch2 = torch.randn(2, 10)
        labels_batch2 = torch.tensor([1,1])
        target_preds_b2 = torch.tensor([1, 0])
        stolen_preds_b2 = torch.tensor([1, 1]) # 1 agreement
        
        test_dataset = TensorDataset(
            torch.cat((inputs_batch1, inputs_batch2)), 
            torch.cat((labels_batch1, labels_batch2))
        )
        test_loader = DataLoader(test_dataset, batch_size=3) # Batch 1: 3 samples, Batch 2: 2 samples

        self.mock_target_model.predict.side_effect = [
            (target_preds_b1, None),
            (target_preds_b2, None)
        ]
        attack.stolen_model.predict.side_effect = [
            (stolen_preds_b1, None),
            (stolen_preds_b2, None)
        ]

        agreement = attack._calculate_model_agreement(test_loader)
        
        self.assertEqual(self.mock_target_model.predict.call_count, 2)
        self.assertEqual(attack.stolen_model.predict.call_count, 2)
        
        # Check inputs passed to predict calls
        # self.assertTrue(torch.equal(self.mock_target_model.predict.call_args_list[0][0][0], inputs_batch1))
        # self.assertTrue(torch.equal(self.mock_target_model.predict.call_args_list[1][0][0], inputs_batch2))

        expected_agreement = ((2 + 1) / (3 + 2)) * 100 # 3 agreements out of 5 samples
        self.assertAlmostEqual(agreement, expected_agreement)

    def test_store_adversarial_example_history_disabled(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAdvExNoHist",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=False # History disabled
        )
        with patch('attacks.base_attack.logger') as mock_logger:
            attack.store_adversarial_example(
                original_image=torch.randn(1, 3, 32, 32),
                adversarial_image=torch.randn(1, 3, 32, 32),
                creation_time_prediction=1
            )
            mock_logger.warning.assert_called_once_with(
                "Query history storage is disabled. Cannot store adversarial example info."
            )
            self.assertEqual(len(attack.query_history), 0)

    def test_store_adversarial_example_success(self):
        attack = BaseAttack(
            target_model=self.mock_target_model,
            attack_name="TestAdvExSuccess",
            substitute_model_class=self.substitute_model_class,
            substitute_model_args=self.substitute_model_args,
            store_query_history=True,
            max_query_history=5 
        )
        
        original_img = torch.rand(1, 3, 28, 28)
        adv_img = torch.rand(1, 3, 28, 28)
        
        attack.store_adversarial_example(
            original_image=original_img,
            adversarial_image=adv_img,
            creation_time_prediction=0,
            original_class=1,
            target_class=0,
            custom_field="test_value"
        )
        
        self.assertEqual(len(attack.query_history), 1)
        entry = attack.query_history[0]
        self.assertTrue(entry['is_adversarial_example'])
        self.assertTrue(torch.equal(entry['original_image'], original_img.cpu()))
        self.assertTrue(torch.equal(entry['adversarial_image'], adv_img.cpu()))
        self.assertEqual(entry['creation_time_prediction'], 0)
        self.assertEqual(entry['original_class'], 1)
        self.assertEqual(entry['target_class'], 0)
        self.assertEqual(entry['custom_field'], "test_value")
        self.assertIn('timestamp', entry)

        # Test that normal queries can still be added and history limit is respected
        dummy_inputs = torch.randn(1, 10)
        self.mock_target_model.predict.return_value = (torch.randint(0,2,(1,)), torch.rand(1,2))
        for _ in range(5): # Add 5 more normal queries
            attack.query_target(dummy_inputs)
        
        self.assertEqual(len(attack.query_history), 5) # AdvEx + 4 normal queries (max_query_history = 5)
        # The adversarial example should be the first one, potentially pushed out if many queries
        # Let's ensure the logic for max_query_history works with mixed types
        self.assertTrue(attack.query_history[0]['is_adversarial_example']) # if it wasn't pushed out
        
        # Add one more to push out the adversarial example
        attack.query_target(dummy_inputs)
        self.assertEqual(len(attack.query_history), 5)
        self.assertFalse(attack.query_history[0].get('is_adversarial_example', False)) # AdvEx should be gone


if __name__ == '__main__':
    unittest.main()
