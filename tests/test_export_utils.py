import unittest
import json
import os
import tempfile
import copy
from utils.export_utils import export_results_to_json, NpEncoder # Added NpEncoder for completeness, though not directly used in test logic for now

class TestExportResultsToJson(unittest.TestCase):
    def test_benign_queries_truncation(self):
        # Define test cases

        # Case 1: Long list of benign_queries
        results_long_list = {
            "experiment_id": "long_list_test",
            "phases": {
                "benign_phase": {
                    "benign_queries": list(range(10))  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                }
            }
        }
        expected_long_list_bq = [0, 1, 2, 7, 8, 9]

        # Case 2: Short list of benign_queries
        results_short_list = {
            "experiment_id": "short_list_test",
            "phases": {
                "benign_phase": {
                    "benign_queries": list(range(4))  # [0, 1, 2, 3]
                }
            }
        }
        expected_short_list_bq = list(range(4))

        # Case 3: Exact length list (6 items)
        results_exact_length_list = {
            "experiment_id": "exact_length_test",
            "phases": {
                "benign_phase": {
                    "benign_queries": list(range(6))  # [0, 1, 2, 3, 4, 5]
                }
            }
        }
        expected_exact_length_bq = list(range(6))

        # Case 4: No 'benign_queries' key in the phase
        results_no_benign_queries_in_phase = {
            "experiment_id": "no_bq_key_test",
            "phases": {
                "benign_phase": {
                    "other_data": "some_value"
                }
            }
        }

        # Case 5: No 'phases' key at all
        results_no_phases = {
            "experiment_id": "no_phases_test",
            "other_top_level_data": "value"
        }

        # Case 6: 'benign_queries' is not a list
        results_benign_queries_not_a_list = {
            "experiment_id": "bq_not_list_test",
            "phases": {
                "benign_phase": {
                    "benign_queries": "this_is_a_string_not_a_list"
                }
            }
        }
        expected_bq_not_a_list_val = "this_is_a_string_not_a_list"

        # Case 7: Multiple phases, one long, one short
        results_multiple_phases = {
            "experiment_id": "multiple_phases_test",
            "phases": {
                "phase_one_long_bq": {
                    "benign_queries": list(range(10)) # Should be truncated
                },
                "phase_two_short_bq": {
                    "benign_queries": list(range(3)) # Should be unchanged
                },
                "phase_three_no_bq": {
                    "other_data": "value"
                }
            }
        }
        expected_multiple_phases_long_bq = [0, 1, 2, 7, 8, 9]
        expected_multiple_phases_short_bq = list(range(3))

        test_cases = [
            ("long_list", results_long_list, "benign_phase", expected_long_list_bq),
            ("short_list", results_short_list, "benign_phase", expected_short_list_bq),
            ("exact_length_list", results_exact_length_list, "benign_phase", expected_exact_length_bq),
            ("no_benign_queries_in_phase", results_no_benign_queries_in_phase, "benign_phase", None), # Expect key to be absent
            ("no_phases", results_no_phases, None, None), # Expect 'phases' key to be absent or phase itself
            ("benign_queries_not_a_list", results_benign_queries_not_a_list, "benign_phase", expected_bq_not_a_list_val),
            ("multiple_phases", results_multiple_phases, None, None) # Special handling for this one
        ]

        for name, input_results, phase_key, expected_bq_value in test_cases:
            with self.subTest(name=name):
                results_copy = copy.deepcopy(input_results)
                
                temp_file = None
                try:
                    # Create a temporary file
                    # delete=False is used because we need to close it before export_results_to_json can write to it on Windows
                    # and then we open it again for reading.
                    temp_file_handle, temp_file_path = tempfile.mkstemp(suffix=".json")
                    os.close(temp_file_handle) # Close the handle so the function can open the file

                    export_results_to_json(results_copy, temp_file_path)

                    with open(temp_file_path, 'r', encoding='utf-8') as f:
                        loaded_json = json.load(f)
                    
                    # Assertions
                    if name == "long_list":
                        self.assertIn("phases", loaded_json)
                        self.assertIn(phase_key, loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"][phase_key])
                        self.assertEqual(loaded_json["phases"][phase_key]["benign_queries"], expected_bq_value)
                    elif name == "short_list":
                        self.assertIn("phases", loaded_json)
                        self.assertIn(phase_key, loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"][phase_key])
                        self.assertEqual(loaded_json["phases"][phase_key]["benign_queries"], expected_bq_value)
                    elif name == "exact_length_list":
                        self.assertIn("phases", loaded_json)
                        self.assertIn(phase_key, loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"][phase_key])
                        self.assertEqual(loaded_json["phases"][phase_key]["benign_queries"], expected_bq_value)
                    elif name == "no_benign_queries_in_phase":
                        self.assertIn("phases", loaded_json)
                        self.assertIn(phase_key, loaded_json["phases"])
                        self.assertNotIn("benign_queries", loaded_json["phases"][phase_key])
                        self.assertIn("other_data", loaded_json["phases"][phase_key]) # Ensure other data is preserved
                    elif name == "no_phases":
                        self.assertNotIn("phases", loaded_json)
                        self.assertIn("other_top_level_data", loaded_json) # Ensure other data is preserved
                    elif name == "benign_queries_not_a_list":
                        self.assertIn("phases", loaded_json)
                        self.assertIn(phase_key, loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"][phase_key])
                        self.assertEqual(loaded_json["phases"][phase_key]["benign_queries"], expected_bq_value)
                    elif name == "multiple_phases":
                        self.assertIn("phases", loaded_json)
                        # Check phase_one_long_bq
                        self.assertIn("phase_one_long_bq", loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"]["phase_one_long_bq"])
                        self.assertEqual(loaded_json["phases"]["phase_one_long_bq"]["benign_queries"], expected_multiple_phases_long_bq)
                        # Check phase_two_short_bq
                        self.assertIn("phase_two_short_bq", loaded_json["phases"])
                        self.assertIn("benign_queries", loaded_json["phases"]["phase_two_short_bq"])
                        self.assertEqual(loaded_json["phases"]["phase_two_short_bq"]["benign_queries"], expected_multiple_phases_short_bq)
                        # Check phase_three_no_bq
                        self.assertIn("phase_three_no_bq", loaded_json["phases"])
                        self.assertNotIn("benign_queries", loaded_json["phases"]["phase_three_no_bq"])
                        self.assertIn("other_data", loaded_json["phases"]["phase_three_no_bq"])


                    # Verify that the original input dictionary was not modified by export_results_to_json
                    # This is important because export_results_to_json makes its own deepcopy.
                    # We are checking our test's copy (results_copy) against the original (input_results)
                    if name != "no_phases" and "phases" in input_results and phase_key in input_results.get("phases", {}): # original input_results
                         # Ensure original benign_queries is untouched for relevant cases
                        original_bq = input_results["phases"][phase_key].get("benign_queries")
                        copied_bq = results_copy["phases"][phase_key].get("benign_queries")
                        if isinstance(original_bq, list): # Only compare if it was a list originally
                            self.assertEqual(original_bq, copied_bq, msg=f"Original data for {name} was modified by the test setup (not by the function under test)")
                    elif name == "no_phases":
                         self.assertEqual(input_results, results_copy, msg=f"Original data for {name} was modified by the test setup")


                finally:
                    if temp_file_path and os.path.exists(temp_file_path):
                        os.remove(temp_file_path)

if __name__ == '__main__':
    unittest.main()
