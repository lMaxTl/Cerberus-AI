import unittest
import os
import tempfile
import numbers # Ensure this is imported if your main code uses it directly in the test_export_results_to_markdown parts
from utils.export_utils import export_results_to_markdown

class TestExportUtils(unittest.TestCase):

    def test_export_results_to_markdown_with_na_values(self):
        results = {
            'experiment_id': 'test_exp_001',
            'status': 'COMPLETED',
            'duration_seconds': 'N/A',  # Non-numeric
            'timestamp': '2023-10-26T10:00:00Z',
            'config': {
                'experiment_name': 'Test Experiment with N/A',
                'target_model_params': {'model_name': 'TestModel'},
                'data_params': {'class_name': 'TestData'},
                'attack_params': {'attack_name': 'TestAttack'},
                'defense_params': {'enabled': True, 'class_name': 'TestDefense'},
            },
            'dataset_info': {
                'train_size': 1000,
                'validation_size': 200,
                'test_size': 'N/A', # Non-numeric
                'initial_seed_size': 50,
            },
            'metrics': {
                'target_model_accuracy_on_test': 'N/A', # Non-numeric
            },
            'phases': {
                'setup': {
                    'status': 'SUCCESS',
                    'duration_seconds': 10.555, # Numeric
                    'query_count': 0,
                },
                'attack': {
                    'status': 'FAILURE',
                    'duration_seconds': 'N/A', # Non-numeric
                    'query_count': 150,
                    'metrics': {
                        'queries_to_successful_attack': 120.0, # Numeric
                        'attack_success_rate': 'N/A', # Non-numeric
                        'average_perturbation': 0.123456 # Numeric
                    },
                    'defense_metrics': {
                        'total_queries': 200,
                        'detected_queries': 'N/A', # Non-numeric
                        'detection_rate': 'N/A', # Non-numeric
                        'detection_summary': {
                            'tp': 50, 'fp': 'N/A', 'tn': 80, 'fn': 10 # Mixed
                        },
                        'precision': 'N/A', # Non-numeric
                        'recall': 0.8333, # Numeric
                        'f1_score': 'N/A' # Non-numeric
                    }
                },
                'cleanup': {
                    'status': 'SUCCESS',
                    'duration_seconds': 1.2, # Numeric
                }
            }
        }

        # Create a temporary file to write the markdown output
        with tempfile.NamedTemporaryFile(mode="w+", delete=False, suffix=".md", encoding='utf-8') as tmp_md_file:
            filepath = tmp_md_file.name

        try:
            export_results_to_markdown(results, filepath)

            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            # --- Assertions for general information ---
            self.assertIn("**Experiment ID:** test_exp_001", content)
            self.assertIn("**Status:** COMPLETED", content)
            self.assertIn("**Total Duration:** N/A seconds", content) # Check N/A
            self.assertIn("**Timestamp:** 2023-10-26T10:00:00Z", content)

            # --- Assertions for configuration ---
            self.assertIn("- **Target Model:** TestModel", content)
            self.assertIn("- **Dataset:** TestData", content)
            self.assertIn("- **Attack:** TestAttack", content)
            self.assertIn("- **Defense:** TestDefense", content)

            # --- Assertions for dataset information ---
            self.assertIn("- Training Samples: 1000", content)
            self.assertIn("- Validation Samples: 200", content)
            self.assertIn("- Test Samples: N/A", content) # Check N/A
            self.assertIn("- Initial Seed Samples: 50", content)

            # --- Assertions for overall metrics ---
            self.assertIn("- **Target Model Accuracy (Test):** N/A", content) # Check N/A (no % if N/A)

            # --- Assertions for Phase: Setup (numeric duration) ---
            self.assertIn("### Phase: Setup", content)
            self.assertIn("- Status: SUCCESS", content)
            self.assertIn("- Duration: 10.55 seconds", content) # Check numeric formatting .2f (10.555 rounds to 10.55)
            self.assertIn("- Query Count: 0", content)

            # --- Assertions for Phase: Attack (N/A duration, mixed metrics) ---
            self.assertIn("### Phase: Attack", content)
            self.assertIn("- Status: FAILURE", content)
            self.assertIn("- Duration: N/A seconds", content) # Check N/A
            self.assertIn("- Query Count: 150", content)

            # Evaluation Metrics for Attack Phase
            self.assertIn("#### Evaluation Metrics:", content)
            self.assertIn("- Queries to successful attack: 120.0000", content) # Numeric .4f
            self.assertIn("- Attack success rate: N/A", content) # Check N/A
            self.assertIn("- Average perturbation: 0.1235", content) # Numeric .4f

            # Defense Metrics for Attack Phase
            self.assertIn("#### Defense Metrics:", content)
            self.assertIn("- Total Queries Monitored: 200", content)
            self.assertIn("- Detected Attack Queries: N/A", content) # Check N/A
            self.assertIn("- Detection Rate: N/A", content) # Check N/A (no % if N/A)
            self.assertIn("- TP: 50, FP: N/A, TN: 80, FN: 10", content) # Check mixed N/A
            self.assertIn("- Precision: N/A", content) # Check N/A
            self.assertIn("- Recall: 0.8333", content) # Numeric .4f
            self.assertIn("- F1-Score: N/A", content) # Check N/A (F1-Score in output)

            # --- Assertions for Phase: Cleanup (numeric duration) ---
            self.assertIn("### Phase: Cleanup", content)
            self.assertIn("- Status: SUCCESS", content)
            self.assertIn("- Duration: 1.20 seconds", content) # Check numeric formatting .2f

        finally:
            os.remove(filepath) # Clean up the temporary file

if __name__ == '__main__':
    unittest.main()
