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
def export_results_to_json(results: Dict[str, Any], filepath: str) -> None:
    """
    Exports the experiment results to a JSON file.
    Modifies 'benign_queries' in phases to include only the first 3 and last 3 elements if longer than 6.

    Args:
        results (Dict[str, Any]): The experiment results dictionary.
        filepath (str): The path to the JSON file where results will be saved.
    """
    try:
        results_to_export = copy.deepcopy(results)

        phases = results_to_export.get('phases', {})
        for phase_name, phase_data in phases.items():
            if isinstance(phase_data, dict) and 'benign_queries' in phase_data:
                bq_list = phase_data['benign_queries']
                if isinstance(bq_list, list) and len(bq_list) > 6:
                    results_to_export['phases'][phase_name]['benign_queries'] = bq_list[:3] + bq_list[-3:]

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results_to_export, f, indent=2, cls=NpEncoder, ensure_ascii=False)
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