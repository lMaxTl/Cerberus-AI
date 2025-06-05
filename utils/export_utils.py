import json
import os
import csv
import logging
import copy # Added import
import numbers # Added import
from typing import Dict, Any, List, Union
import numpy as np
import pandas as pd
import torch

logger = logging.getLogger(__name__)

class NpEncoder(json.JSONEncoder):
    """ Custom encoder for numpy and torch data types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        if pd.isna(obj): 
            return None
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 1:
                return obj.item()
            else:
                return obj.cpu().tolist()
        return super(NpEncoder, self).default(obj)

def build_scientific_report_data(results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Constructs a structured dictionary from experiment results for scientific reporting.
    """
    report_data = {}

    # General Experiment Info
    report_data['general_experiment_info'] = {
        'experiment_id': results.get('experiment_id', 'N/A'),
        'experiment_name': results.get('config', {}).get('experiment_name', 'N/A'),
        'description': results.get('config', {}).get('experiment_description', 'N/A'),
        'tags': results.get('config', {}).get('experiment_tags', []),
        'timestamp': results.get('timestamp', 'N/A'),
        'duration_seconds': results.get('duration_seconds', 'N/A'),
        'status': results.get('status', 'N/A')
    }

    # Target Model Details
    report_data['target_model_details'] = {
        'model_name': results.get('config', {}).get('target_model_params', {}).get('model_name', 'N/A'),
        'architecture': results.get('target_model_details', {}).get('architecture', 'N/A'),
        'num_parameters': results.get('target_model_details', {}).get('num_parameters', 'N/A'),
        'dataset_name': results.get('config', {}).get('data_params', {}).get('class_name', 'N/A'),
        'dataset_details': {
            'train_size': results.get('dataset_info', {}).get('train_size', 'N/A'),
            'validation_size': results.get('dataset_info', {}).get('validation_size', 'N/A'),
            'test_size': results.get('dataset_info', {}).get('test_size', 'N/A'),
            'initial_seed_size': results.get('dataset_info', {}).get('initial_seed_size', 'N/A'),
            'num_classes': results.get('dataset_info', {}).get('num_classes', 'N/A'),
            'data_preprocessing_steps': results.get('config', {}).get('data_params', {}).get('preprocessing_steps', 'N/A')
        },
        'training_details': results.get('config', {}).get('target_model_params', {}).get('training_details', 'N/A'),
        'accuracy_on_test_set': results.get('metrics', {}).get('target_model_accuracy_on_test', 'N/A'),
        'accuracy_on_surrogate_training_data': results.get('phases', {}).get('attack', {}).get('metrics', {}).get('target_model_accuracy_on_surrogate_train_data', 'N/A')
    }

    # Attack Parameters
    attack_params_config = results.get('config', {}).get('attack_params', {})
    attack_phase_data = results.get('phases', {}).get('attack', {})
    report_data['attack_parameters'] = {
        'attack_name': attack_params_config.get('attack_name', attack_params_config.get('class_name', 'N/A')),
        'attack_type': attack_params_config.get('attack_type', 'N/A'),
        'victim_model_access_type': attack_params_config.get('victim_access_type', 'N/A'),
        'query_budget_total': attack_params_config.get('budget', 'N/A'),
        'queries_made_in_attack_phase': attack_phase_data.get('query_count', 'N/A'),
        'hyperparameters': attack_params_config,
        'initial_seed_dataset_size_used': results.get('dataset_info', {}).get('initial_seed_size', 'N/A'),
        'query_generation_strategy': attack_params_config.get('query_strategy', 'N/A')
    }

    # Extracted/Surrogate Model Details
    extracted_model_details = attack_phase_data.get('extracted_model_details', {})
    report_data['extracted_surrogate_model_details'] = {
        'architecture': extracted_model_details.get('architecture', 'N/A'),
        'num_parameters': extracted_model_details.get('num_parameters', 'N/A'),
        'training_data_size': extracted_model_details.get('training_data_size', attack_phase_data.get('query_count', 'N/A')),
        'training_epochs': attack_params_config.get('epochs_surrogate', 'N/A')
    }

    # Defense Mechanism Details
    defense_params_config = results.get('config', {}).get('defense_params', {})
    defense_metrics_data = attack_phase_data.get('defense_metrics', {}) # Or from a dedicated defense phase
    report_data['defense_mechanism_details'] = {
        'enabled': defense_params_config.get('enabled', False),
        'defense_name': defense_params_config.get('class_name', 'N/A'),
        'defense_type': defense_params_config.get('defense_type', 'N/A'),
        'defense_scope': defense_params_config.get('defense_scope', 'N/A'),
        'hyperparameters': defense_params_config,
        'performance_metrics': defense_metrics_data,
        'overhead_introduced': defense_metrics_data.get('overhead_introduced', 'N/A')
    }

    # Evaluation Metrics (Attack Success)
    report_data['evaluation_metrics_attack_success'] = attack_phase_data.get('metrics', {})
    # Ensure specific keys are present, even if with N/A
    report_data['evaluation_metrics_attack_success'].setdefault('surrogate_accuracy_on_test', attack_phase_data.get('metrics', {}).get('test_accuracy', 'N/A'))
    report_data['evaluation_metrics_attack_success'].setdefault('fidelity_test', attack_phase_data.get('metrics', {}).get('fidelity_test_set', 'N/A'))


    # Query Logs (Summarized)
    bq_list = attack_phase_data.get('benign_queries', [])
    benign_queries_sample = []
    if isinstance(bq_list, list):
        if len(bq_list) > 6:
            benign_queries_sample = bq_list[:3] + bq_list[-3:]
        else:
            benign_queries_sample = bq_list
            
    report_data['query_logs_summarized'] = {
        'benign_queries_sample': benign_queries_sample,
        'attack_queries_sample': "Sample of first 3 and last 3 attack queries and responses - requires deeper integration for actual values.",
        'total_attack_queries_from_phase': attack_phase_data.get('query_count', 'N/A')
    }

    # Environment Info (Placeholder)
    report_data['environment_info'] = {
        'notes': "Environment details like library versions, hardware are recommended to be logged separately."
    }

    return report_data

def export_results_to_json(results: Dict[str, Any], filepath: str) -> None:
    """
    Exports the experiment results to a JSON file in a structured scientific format.

    Args:
        results (Dict[str, Any]): The experiment results dictionary.
        filepath (str): The path to the JSON file where results will be saved.
    """
    try:
        # It's good practice to work with a copy if the build function might modify the input,
        # though build_scientific_report_data as defined primarily reads from results.
        results_copy = copy.deepcopy(results)
        report_data = build_scientific_report_data(results_copy)

        # The benign_queries sampling is now handled within build_scientific_report_data.
        # No need to repeat it here.

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, cls=NpEncoder, ensure_ascii=False)
        logger.info(f"Results successfully exported to JSON: {filepath}")
    except IOError as e:
        logger.error(f"Error writing JSON results to {filepath}: {e}")
    except TypeError as e:
        logger.error(f"Error serializing results to JSON: {e}. Check data types in results.")
    except Exception as e:
        logger.error(f"An unexpected error occurred during JSON export: {e}")

def export_results_to_csv(results: Dict[str, Any], filepath: str) -> None:
    """
    Exports key metrics from the experiment results to a CSV file.
    This function flattens the nested dictionary for easier CSV representation.

    Args:
        results (Dict[str, Any]): The experiment results dictionary.
        filepath (str): The path to the CSV file where results will be saved.
    """
    flat_results = {}

    def flatten_dict(d, parent_key='', sep='_'):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                # Handle lists by joining or taking first/last element, or serializing
                # For simplicity, let's serialize to string for now.
                # More sophisticated handling might be needed depending on list content.
                items.append((new_key, json.dumps(v, cls=NpEncoder)))
            else:
                items.append((new_key, v))
        return dict(items)

    # Basic experiment info
    flat_results['experiment_id'] = results.get('experiment_id', os.path.basename(os.path.dirname(filepath))) # Approx
    flat_results['experiment_name'] = results.get('config', {}).get('experiment_name', 'N/A')
    flat_results['status'] = results.get('status', 'N/A')
    flat_results['duration_seconds'] = results.get('duration_seconds', 'N/A')
    flat_results['timestamp'] = results.get('timestamp', 'N/A') # Assuming ExperimentRunner adds this

    # Target Model Metrics
    if 'metrics' in results and 'target_model_accuracy_on_test' in results['metrics']:
        flat_results['target_model_accuracy_on_test'] = results['metrics']['target_model_accuracy_on_test']

    # Phase-specific metrics (e.g., attack phase)
    if 'phases' in results:
        for phase_name, phase_data in results['phases'].items():
            if isinstance(phase_data, dict):
                # Common phase data
                flat_results[f'phase_{phase_name}_status'] = phase_data.get('status')
                flat_results[f'phase_{phase_name}_duration_seconds'] = phase_data.get('duration_seconds')
                flat_results[f'phase_{phase_name}_query_count'] = phase_data.get('query_count')

                # Attack-specific metrics from the 'metrics' sub-dictionary
                if 'metrics' in phase_data and isinstance(phase_data['metrics'], dict):
                    for metric_name, metric_value in phase_data['metrics'].items():
                        flat_results[f'phase_{phase_name}_metric_{metric_name}'] = metric_value

                # Defense metrics if present
                if 'defense_metrics' in phase_data and isinstance(phase_data['defense_metrics'], dict):
                    defense_stats = phase_data['defense_metrics']
                    flat_results[f'phase_{phase_name}_defense_total_queries'] = defense_stats.get('total_queries')
                    flat_results[f'phase_{phase_name}_defense_detected_queries'] = defense_stats.get('detected_queries')
                    flat_results[f'phase_{phase_name}_defense_detection_rate'] = defense_stats.get('detection_rate')
                    summary = defense_stats.get('detection_summary', {})
                    flat_results[f'phase_{phase_name}_defense_tp'] = summary.get('tp')
                    flat_results[f'phase_{phase_name}_defense_fp'] = summary.get('fp')
                    flat_results[f'phase_{phase_name}_defense_tn'] = summary.get('tn')
                    flat_results[f'phase_{phase_name}_defense_fn'] = summary.get('fn')


    # Configuration (optional, can make CSV very wide)
    # config_params = results.get('config', {})
    # flat_results.update(flatten_dict(config_params, parent_key='config'))

    try:
        df = pd.DataFrame([flat_results])
        df.to_csv(filepath, index=False, encoding='utf-8')
        logger.info(f"Results successfully exported to CSV: {filepath}")
    except IOError as e:
        logger.error(f"Error writing CSV results to {filepath}: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during CSV export: {e}")

def export_results_to_markdown(results: Dict[str, Any], filepath: str) -> None:
    """
    Exports a summary of the experiment results to a Markdown file.

    Args:
        results (Dict[str, Any]): The experiment results dictionary.
        filepath (str): The path to the Markdown file where results will be saved.
    """
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"# Experiment Report: {results.get('config', {}).get('experiment_name', 'N/A')}\n\n")
            f.write(f"**Experiment ID:** {results.get('experiment_id', 'N/A')}\n")
            f.write(f"**Status:** {results.get('status', 'N/A')}\n")
            duration_seconds = results.get('duration_seconds', 'N/A')
            if isinstance(duration_seconds, numbers.Number):
                f.write(f"**Total Duration:** {duration_seconds:.2f} seconds\n")
            else:
                f.write(f"**Total Duration:** {duration_seconds} seconds\n")
            if 'timestamp' in results:
                 f.write(f"**Timestamp:** {results.get('timestamp')}\n") # Assuming ExperimentRunner adds this
            f.write("\n")

            f.write("## Configuration Summary\n")
            config = results.get('config', {})
            f.write(f"- **Target Model:** {config.get('target_model_params', {}).get('model_name', 'N/A')}\n")
            f.write(f"- **Dataset:** {config.get('data_params', {}).get('class_name', 'N/A')}\n") # Assuming class_name is descriptive
            f.write(f"- **Attack:** {config.get('attack_params', {}).get('attack_name', config.get('attack_params', {}).get('class_name', 'N/A'))}\n")
            if config.get('defense_params', {}).get('enabled', False):
                f.write(f"- **Defense:** {config.get('defense_params', {}).get('class_name', 'N/A')}\n")
            else:
                f.write(f"- **Defense:** Not enabled\n")
            f.write("\n")

            f.write("## Dataset Information\n")
            dataset_info = results.get('dataset_info', {})
            f.write(f"- Training Samples: {dataset_info.get('train_size', 'N/A')}\n")
            f.write(f"- Validation Samples: {dataset_info.get('validation_size', 'N/A')}\n")
            f.write(f"- Test Samples: {dataset_info.get('test_size', 'N/A')}\n")
            f.write(f"- Initial Seed Samples: {dataset_info.get('initial_seed_size', 'N/A')}\n")
            f.write("\n")

            f.write("## Overall Metrics\n")
            overall_metrics = results.get('metrics', {})
            if 'target_model_accuracy_on_test' in overall_metrics:
                accuracy = overall_metrics['target_model_accuracy_on_test']
                if isinstance(accuracy, numbers.Number):
                    f.write(f"- **Target Model Accuracy (Test):** {accuracy:.2f}%\n")
                else:
                    f.write(f"- **Target Model Accuracy (Test):** {accuracy}\n")
            f.write("\n")

            if 'phases' in results:
                f.write("## Phase Details\n")
                for phase_name, phase_data in results['phases'].items():
                    f.write(f"### Phase: {phase_name.capitalize()}\n")
                    if isinstance(phase_data, dict):
                        f.write(f"- Status: {phase_data.get('status', 'N/A')}\n")
                        phase_duration = phase_data.get('duration_seconds', 'N/A')
                        if isinstance(phase_duration, numbers.Number):
                            f.write(f"- Duration: {phase_duration:.2f} seconds\n")
                        else:
                            f.write(f"- Duration: {phase_duration} seconds\n")
                        if 'query_count' in phase_data:
                             f.write(f"- Query Count: {phase_data.get('query_count', 'N/A')}\n")

                        if 'metrics' in phase_data and isinstance(phase_data['metrics'], dict):
                            f.write("#### Evaluation Metrics:\n")
                            for metric, value in phase_data['metrics'].items():
                                if isinstance(value, numbers.Number): # Check if value is a number
                                    f.write(f"  - {metric.replace('_', ' ').capitalize()}: {value:.4f}\n")
                                else:
                                    f.write(f"  - {metric.replace('_', ' ').capitalize()}: {value}\n")

                        if 'defense_metrics' in phase_data and isinstance(phase_data['defense_metrics'], dict):
                            f.write("#### Defense Metrics:\n")
                            defense_stats = phase_data['defense_metrics']
                            f.write(f"  - Total Queries Monitored: {defense_stats.get('total_queries', 'N/A')}\n")
                            f.write(f"  - Detected Attack Queries: {defense_stats.get('detected_queries', 'N/A')}\n")
                            detection_rate = defense_stats.get('detection_rate', 0.0)
                            if isinstance(detection_rate, numbers.Number):
                                f.write(f"  - Detection Rate: {detection_rate:.2%}\n")
                            else:
                                f.write(f"  - Detection Rate: {detection_rate}\n")
                            summary = defense_stats.get('detection_summary', {})
                            f.write(f"  - TP: {summary.get('tp', 'N/A')}, FP: {summary.get('fp', 'N/A')}, TN: {summary.get('tn', 'N/A')}, FN: {summary.get('fn', 'N/A')}\n")
                            if 'precision' in defense_stats:
                                precision = defense_stats['precision']
                                if isinstance(precision, numbers.Number):
                                    f.write(f"  - Precision: {precision:.4f}\n")
                                else:
                                    f.write(f"  - Precision: {precision}\n")
                            if 'recall' in defense_stats:
                                recall = defense_stats['recall']
                                if isinstance(recall, numbers.Number):
                                    f.write(f"  - Recall: {recall:.4f}\n")
                                else:
                                    f.write(f"  - Recall: {recall}\n")
                            if 'f1_score' in defense_stats:
                                f1_score = defense_stats['f1_score']
                                if isinstance(f1_score, numbers.Number):
                                    f.write(f"  - F1-Score: {f1_score:.4f}\n")
                                else:
                                    f.write(f"  - F1-Score: {f1_score}\n")
                        f.write("\n")
                    else:
                        f.write(f"- Phase data not available or in unexpected format.\n\n")
            f.write("\nFull details can be found in the JSON and CSV export files.")
        logger.info(f"Results successfully exported to Markdown: {filepath}")
    except IOError as e:
        logger.error(f"Error writing Markdown results to {filepath}: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred during Markdown export: {e}")


def export_results(results: Dict[str, Any], output_dir: str, formats: List[str] = None) -> None:
    """
    Exports the experiment results to specified formats.

    Args:
        results (Dict[str, Any]): The experiment results dictionary.
                                  It's assumed this dict is now directly from ExperimentRunner.
        output_dir (str): The directory where the result files will be saved.
        formats (List[str], optional): A list of formats to export to.
                                       Supported: 'json', 'csv', 'markdown'.
                                       Defaults to ['json', 'csv', 'markdown'].
    """
    if formats is None:
        formats = ['json', 'csv', 'markdown']

    os.makedirs(output_dir, exist_ok=True)

    if 'json' in formats:
        json_filepath = os.path.join(output_dir, 'experiment_results.json')
        export_results_to_json(results, json_filepath)

    if 'csv' in formats:
        csv_filepath = os.path.join(output_dir, 'experiment_summary.csv')
        export_results_to_csv(results, csv_filepath)

    if 'markdown' in formats:
        md_filepath = os.path.join(output_dir, 'experiment_report.md')
        export_results_to_markdown(results, md_filepath)