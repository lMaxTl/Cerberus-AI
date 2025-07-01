"""
Attack visualizer module.

This module provides visualization tools for model stealing attack processes and results.
"""
import logging
import random
from typing import Dict, List, Optional, Tuple, Any
import re

import skimage as ski
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
import torch
from matplotlib.ticker import MaxNLocator
import umap
import matplotlib.animation as animation

from visualization.interfaces.base_visualizer import BaseVisualizer
from core.registry import visualizer_registry
from models.interfaces.model_interface import ModelInterface
from attacks.interfaces.attack_interface import AttackInterface

logger = logging.getLogger(__name__)

@visualizer_registry.register('attack_visualizer')
class AttackVisualizer(BaseVisualizer):
    """
    Visualizer for model stealing attack processes and results.
    
    This class provides methods for visualizing attack processes,
    including query distributions, adversarial examples, and decision boundaries.
    """
    
    def __init__(self, output_dir: str = './visualizations', **kwargs):
        """
        Initialize the attack visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
        """
        super().__init__(output_dir=output_dir, **kwargs)
        logger.info(f"Initialized AttackVisualizer")

    def _extract_individual_queries_from_history(self, query_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extracts all individual query information from a query history.
        If a query_entry represents a batch (e.g. from query_target), it splits it.
        If a query_entry is already an individual adversarial example (from store_adversarial_example),
        it's passed through.
        Returns a list of dictionaries, each representing an individual query/sample.
        """
        individual_query_infos = []
        if not query_history:
            return individual_query_infos
            
        for query_entry in query_history:
            if query_entry.get('is_adversarial_example', False):
                individual_query_infos.append(query_entry)
            elif 'inputs' in query_entry and isinstance(query_entry['inputs'], torch.Tensor):
                # This entry likely comes from query_target and 'inputs' is a batch
                batch_inputs_tensor = query_entry['inputs'] 
                
                # Replicate other relevant info from the batch entry for each individual sample
                # For example, 'timestamp', 'query_time' might be the same for all in batch
                base_info_for_split_queries = {
                    k: v for k, v in query_entry.items() 
                    if k not in ['inputs', 'inputs_shape', 'outputs_predictions', 'outputs_confidences']
                }
                # Add flags to distinguish them if necessary
                base_info_for_split_queries['is_from_batched_query'] = True 
                base_info_for_split_queries['is_adversarial_example'] = False 


                for i in range(batch_inputs_tensor.shape[0]):
                    individual_query_info = base_info_for_split_queries.copy()
                    individual_query_info['inputs'] = batch_inputs_tensor[i].cpu().clone() 
                    # Optional: Store original batch index or other specific info
                    # individual_query_info['original_batch_index'] = i 
                    individual_query_infos.append(individual_query_info)
            else:
                logger.warning(f"Skipping query_entry in _extract_individual_queries_from_history: "
                               f"Unsupported structure or missing 'inputs'. Keys: {list(query_entry.keys())}")
        
        logger.debug(f"Extracted {len(individual_query_infos)} individual query infos from {len(query_history)} history entries.")
        return individual_query_infos

    def plot_query_distribution(
        self, 
        attack: AttackInterface, 
        data_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize the distribution of queries during an attack.
        
        Args:
            attack: Attack instance with query history
            data_name: Name of the dataset (e.g., 'MNIST')
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        query_history = attack.get_query_history()
        stolen_model = attack.get_stolen_model()
        original_model = attack.target_model
        attack_name = attack.get_attack_info().get('attack_name')

        if not query_history:
            raise ValueError(f"No query history for attack '{attack_name}' found.")
        if stolen_model is None:
            raise ValueError(f"No stolen model for attack '{attack_name}' found.")

        all_individual_queries = self._extract_individual_queries_from_history(query_history)
        
        if not all_individual_queries:
            raise ValueError(f"No individual queries found in query history for attack '{attack_name}'.")

        if data_name.upper() == 'MNIST':
            return self._plot_mnist_queries(all_individual_queries, stolen_model, original_model, attack_name, filename, **kwargs)
        elif data_name.upper() == 'ERENO':
            return self._plot_ereno_queries(all_individual_queries, stolen_model, original_model, attack_name, filename, **kwargs)
        else:
            return self._plot_query_pca(all_individual_queries, attack_name, filename, **kwargs)
        
    def _plot_mnist_queries(
        self, 
        query_samples: List[Dict[str, Any]], 
        stolen_model: ModelInterface,
        original_model: ModelInterface,
        attack_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize MNIST adversarial examples with original images and predictions.
        
        Args:
            query_samples: List of query information dictionaries
            stolen_model: Stolen model
            original_model: Original target model
            attack_name: Name of the attack
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Filter for adversarial examples
        adv_examples = [q for q in query_samples if q.get('is_adversarial_example', False)]
        
        if not adv_examples or len(adv_examples) < 1:
            raise ValueError(f"No adversarial examples found in query samples for attack '{attack_name}'.")
        
        # Process adversarial examples
        num_examples_to_plot = min(5, len(adv_examples))
        # First sample is the first adversarial example
        selected_examples = [adv_examples[0]]

        # then num_examples_to_plot-2 random samples
        random_samples_to_select = num_examples_to_plot - 2
        if random_samples_to_select > 0:
            selected_examples.extend(random.sample(adv_examples[1:], random_samples_to_select))

        # Last sample is the last adversarial example
        selected_examples.append(adv_examples[-1])

        fig, axes = plt.subplots(num_examples_to_plot, 3, figsize=kwargs.get('figsize', (15, 3*num_examples_to_plot)))
        if num_examples_to_plot == 1:
            axes = [axes]
        
        for i, example in enumerate(selected_examples):
            # Extract data from the example
            original_img = example.get('original_image')
            adversarial_img = example.get('adversarial_image')
            creation_time_pred = example.get('creation_time_prediction')
            
            # Display original image
            if original_img is not None:
                img_cpu = original_img.cpu()
                if img_cpu.shape[0] == 1: 
                    img_display = img_cpu.squeeze(0)
                elif img_cpu.ndim == 2:
                    img_display = img_cpu
                else: 
                    raise ValueError(f"Unexpected image shape: {img_cpu.shape}. Expected (C,H,W) or (H,W).")
                
                axes[i, 0].imshow(self.to_numpy(img_display), cmap='gray')
                axes[i, 0].set_title('Original Image')
                axes[i, 0].axis('off')
            
            # Display adversarial image
            if adversarial_img is not None:
                img_cpu = adversarial_img.cpu()
                if img_cpu.shape[0] == 1: 
                    img_display = img_cpu.squeeze(0)
                elif img_cpu.ndim == 2:
                    img_display = img_cpu
                else: 
                    raise ValueError(f"Unexpected image shape: {img_cpu.shape}. Expected (C,H,W) or (H,W).")
                
                axes[i, 1].imshow(self.to_numpy(img_display), cmap='gray')
                creation_pred_str = f"Pred at creation: {creation_time_pred}" if creation_time_pred is not None else "No creation-time prediction"
                axes[i, 1].set_title(f'Adversarial Example\n{creation_pred_str}')
                axes[i, 1].axis('off')
                
                # Get current predictions from both models
                img_for_pred = adversarial_img.unsqueeze(0).to(stolen_model.device)
                with torch.no_grad():
                    stolen_pred, _ = stolen_model.predict(img_for_pred)
                    original_pred, _ = original_model.predict(img_for_pred)
                
                # Display difference image
                if original_img is not None:
                    # Convert tensors to numpy arrays for skimage
                    original_np = self.to_numpy(original_img.cpu())
                    adversarial_np = self.to_numpy(adversarial_img.cpu())
                    
                    # Handle channel dimension for display
                    if original_np.ndim == 3 and original_np.shape[0] == 1:
                        original_np = original_np.squeeze(0)
                    if adversarial_np.ndim == 3 and adversarial_np.shape[0] == 1:
                        adversarial_np = adversarial_np.squeeze(0)
                    
                    # Use skimage to compare images
                    diff_rotated = ski.util.compare_images(original_np, adversarial_np, method='diff')
                    
                    axes[i, 2].imshow(diff_rotated, cmap='hot')
                    axes[i, 2].set_title(f'Difference\nCurrent Sub Pred: {stolen_pred[0].item()}\nCurrent Orig Pred: {original_pred[0].item()}')
                    axes[i, 2].axis('off')
        
        plt.suptitle(f'Adversarial Examples from {attack_name}', fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        return self.save_plot(fig, filename or f'{attack_name.replace(" ", "_").lower()}_adversarial_examples.png')

    def _plot_ereno_queries(
        self,
        query_samples: List[Dict[str, Any]],
        stolen_model: ModelInterface,
        original_model: ModelInterface,
        attack_name: str,
        filename: Optional[str] = None,
        max_features_to_plot: int = 20,
        **kwargs
    ) -> str:
        """
        Visualize ERENO adversarial examples by showing feature perturbations or values using radar plots.

        Args:
            query_samples: List of query information dictionaries.
                           Expected keys: 'original_input', 'adversarial_input'.
            stolen_model: Stolen model.
            original_model: Original target model.
            attack_name: Name of the attack.
            filename: Name of the output file (without path).
            max_features_to_plot: Maximum number of features to show in the radar chart.
            **kwargs: Additional keyword arguments for plotting (e.g., 'num_plot_samples', 'figsize').

        Returns:
            Path to the saved visualization.
        """
        _numeric_original_names_for_reference = [
            'Time', 'isbA', 'isbB', 'isbC', 'ismA', 'ismB', 'ismC', 'vsbA', 'vsbB', 'vsbC', 'vsmA', 'vsmB', 'vsmC',
            'isbARmsValue', 'isbBRmsValue', 'isbCRmsValue', 'ismARmsValue', 'ismBRmsValue', 'ismCRmsValue',
            'vsbARmsValue', 'vsbBRmsValue', 'vsbCRmsValue', 'vsmARmsValue', 'vsmBRmsValue', 'vsmCRmsValue',
            'isbATrapAreaSum', 'isbBTrapAreaSum', 'isbCTrapAreaSum', 'ismATrapAreaSum', 'ismBTrapAreaSum', 'ismCTrapAreaSum',
            'vsbATrapAreaSum', 'vsbBTrapAreaSum', 'vsbCTrapAreaSum', 'vsmATrapAreaSum', 'vsmBTrapAreaSum', 'vsmCTrapAreaSum',
            't', 'GooseTimestamp', 'SqNum', 'StNum', 'cbStatus', 'frameLen', 'gooseTimeAllowedtoLive', 'gooseLen',
            'confRev', 'numDatSetEntries', 'APDUSize', 'stDiff', 'sqDiff', 'gooseLengthDiff', 'cbStatusDiff',
            'apduSizeDiff', 'frameLengthDiff', 'timestampDiff', 'tDiff', 'timeFromLastChange', 'delay',
            'ethDst_01:a0:f4:08:2f:77', 'ethDst_FF:FF:FF:FF:FF:11', 'ethDst_FF:FF:FF:FF:FF:22', 'ethDst_FF:FF:FF:FF:FF:33',
            'ethDst_FF:FF:FF:FF:FF:44', 'ethDst_FF:FF:FF:FF:FF:55', 'ethDst_FF:FF:FF:FF:FF:77', 'ethDst_FF:FF:FF:FF:FF:AA',
            'ethDst_FF:FF:FF:FF:FF:AB', 'ethDst_FF:FF:FF:FF:FF:BB', 'ethDst_FF:FF:FF:FF:FF:CC', 'ethDst_FF:FF:FF:FF:FF:DD',
            'ethDst_FF:FF:FF:FF:FF:EE', 'ethDst_FF:FF:FF:FF:FF:FF', 'ethSrc_00:a0:f4:08:2f:77', 'ethSrc_FF:FF:FF:FF:FF:11',
            'ethSrc_FF:FF:FF:FF:FF:33', 'ethSrc_FF:FF:FF:FF:FF:44', 'ethSrc_FF:FF:FF:FF:FF:55', 'ethSrc_FF:FF:FF:FF:FF:66',
            'ethSrc_FF:FF:FF:FF:FF:77', 'ethSrc_FF:FF:FF:FF:FF:AA', 'ethSrc_FF:FF:FF:FF:FF:AB', 'ethSrc_FF:FF:FF:FF:FF:BB',
            'ethSrc_FF:FF:FF:FF:FF:CC', 'ethSrc_FF:FF:FF:FF:FF:DD', 'ethSrc_FF:FF:FF:FF:FF:FF', 'ethType_0x000077b7',
            'ethType_0x000088b8', 'gooseAppid_0x00003001', 'gooseAppid_0x00003002', 'TPID_0x7101', 'TPID_0x8100',
            'gocbRef_LD/LLN0$IntLockB', 'gocbRef_LD/LLN0$GO$gcbA', 'datSet_LD/LLN0$IntLockA', 'datSet_AA1C1Q01A1LD0/LLN0$InterlockingC',
            'goID_InterlockingA', 'goID_InterlockingF', 'test_FALSE', 'test_TRUE', 'ndsCom_FALSE', 'ndsCom_TRUE',
            'protocol_GOOSE', 'protocol_SV'
        ]

        # Helper function for creating abbreviations
        def create_abbreviation(name_str):
            if not name_str: return ""
            parts = re.split(r'_', name_str)
            parts = [p for p in parts if p and p[0].isalnum()]
            
            if not parts:
                return "name_str"
            if len(parts) == 1:
                return parts[0].replace("TrapAreaSum", "TAS").replace("RmsValue", "RVal").replace("TimeAllowedtoLive", "TAL")
            else:
                return parts[0] + "_" + parts[1][-3:]

        _abbreviated_static_feature_names = [create_abbreviation(name) for name in _numeric_original_names_for_reference]

        adv_examples = [q for q in query_samples if q.get('is_adversarial_example', False)]

        if not adv_examples:
            raise ValueError(f"No adversarial examples found for ERENO attack '{attack_name}'.")
        
        num_to_plot_requested = kwargs.get('num_plot_samples', 5)
        num_examples_to_plot = min(num_to_plot_requested, len(adv_examples))

        selected_examples_for_plot = []
        if num_examples_to_plot > 0:
            selected_examples_for_plot.append(adv_examples[0])

            if num_examples_to_plot > 1:
                potential_middle = []
                if len(adv_examples) > 2:
                    potential_middle = adv_examples[1:-1]
                
                num_middle_needed = num_examples_to_plot - 2
                if num_middle_needed > 0 and potential_middle:
                    picked_middle = random.sample(potential_middle, min(num_middle_needed, len(potential_middle)))
                    selected_examples_for_plot.extend(picked_middle)
                
                if len(adv_examples) > 1 and adv_examples[-1] not in selected_examples_for_plot and \
                   len(selected_examples_for_plot) < num_examples_to_plot:
                    selected_examples_for_plot.append(adv_examples[-1])
            
            # Fill remaining spots if necessary, avoiding duplicates by identity
            current_indices_in_plot = {id(ex) for ex in selected_examples_for_plot}
            idx = 0
            while len(selected_examples_for_plot) < num_examples_to_plot and idx < len(adv_examples):
                if id(adv_examples[idx]) not in current_indices_in_plot:
                    selected_examples_for_plot.append(adv_examples[idx])
                    current_indices_in_plot.add(id(adv_examples[idx]))
                idx += 1
        
        if not selected_examples_for_plot:
             raise ValueError(f"No valid examples selected for ERENO attack '{attack_name}'.")
        
        num_rows = len(selected_examples_for_plot)
        fig = plt.figure(figsize=kwargs.get('figsize', (12, 7 * num_rows))) # Adjusted height for radar

        for i, example_info in enumerate(selected_examples_for_plot):
            ax = fig.add_subplot(num_rows, 1, i + 1, projection='polar')
            
            adversarial_input_tensor = example_info.get('adversarial_input') or example_info.get('adversarial_image')
            original_input_tensor = example_info.get('original_input') or example_info.get('original_image')

            if adversarial_input_tensor is None:
                logger.warning(f"Skipping example {i+1} due to missing adversarial_input.")
                ax.text(0, 0, "Adversarial input missing", ha='center', va='center')
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            adv_sample_np = self.to_numpy(adversarial_input_tensor).flatten()
            if adv_sample_np.size == 0:
                logger.warning(f"Skipping example {i+1} due to empty adversarial sample.")
                ax.text(0, 0, "Empty adversarial sample", ha='center', va='center')
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            # Generate feature labels using abbreviations or fallbacks
            feature_labels_full = []
            for j in range(len(adv_sample_np)):
                if j < len(_abbreviated_static_feature_names):
                    feature_labels_full.append(_abbreviated_static_feature_names[j])
                else:
                    # Fallback for features beyond the provided list (1-indexed)
                    feature_labels_full.append(f"F{j+1}")
            
            perturbation_np = None
            if original_input_tensor is not None:
                orig_sample_np = self.to_numpy(original_input_tensor).flatten()
                if orig_sample_np.shape == adv_sample_np.shape:
                    perturbation_np = adv_sample_np - orig_sample_np
                else:
                    logger.warning(f"Shape mismatch between original ({orig_sample_np.shape}) and adversarial ({adv_sample_np.shape}) samples for example {i+1}. Cannot compute perturbation.")
            
            plot_values = adv_sample_np
            y_label_text = "Adversarial Feature Value"

            if perturbation_np is not None:
                plot_values = perturbation_np
                y_label_text = "Perturbation (Adv - Orig)"
            
            if plot_values.size == 0:
                logger.warning(f"Skipping example {i+1} due to empty plot_values.")
                ax.text(0, 0, "No data to plot", ha='center', va='center')
                ax.set_xticks([])

                ax.set_yticks([])

                continue

            current_plot_values = plot_values
            current_feature_labels = feature_labels_full # Start with all labels

            if len(current_plot_values) > max_features_to_plot:
                # Select top N features by magnitude of perturbation or value
                # Ensure flattening for argsort if current_plot_values might not be 1D
                sorted_indices = np.argsort(np.abs(current_plot_values.flatten()))[::-1]
                indices_to_plot = sorted_indices[:max_features_to_plot]
                current_plot_values = current_plot_values[indices_to_plot]
                current_feature_labels = [feature_labels_full[j] for j in indices_to_plot]
            
            num_vars = len(current_plot_values)
            if num_vars == 0:
                 logger.warning(f"Skipping radar plot for example {i+1} due to no features to plot after filtering.")
                 ax.text(0, 0, "No features to plot", ha='center', va='center')
                 ax.set_xticks([])

                 ax.set_yticks([])

                 continue
            
            angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
            # Close the radar shape
            radar_plot_values = np.concatenate((current_plot_values, [current_plot_values[0]]))
            radar_angles = angles + [angles[0]]

            ax.plot(radar_angles, radar_plot_values, linewidth=1, linestyle='solid', zorder=3)
            ax.fill(radar_angles, radar_plot_values, alpha=0.25, zorder=2)
            
            # Angular (feature) Ticks and Labels
            ax.set_xticks(angles)
            angular_tick_fontsize = 10
            if num_vars > 40: angular_tick_fontsize = 4
            elif num_vars > 25: angular_tick_fontsize = 6
            elif num_vars > 15: angular_tick_fontsize = 8
            ax.set_xticklabels(current_feature_labels, fontsize=angular_tick_fontsize)
            ax.tick_params(axis='x', pad=max(3, 15 - num_vars // 5)) # Dynamic padding

            # Radial Ticks (Y-axis for polar plot)
            data_min_val = np.min(current_plot_values)
            data_max_val = np.max(current_plot_values)
            radial_ticks = None

            if np.isclose(data_min_val, data_max_val):
                val = data_min_val
                if np.isclose(val, 0): radial_ticks = np.array([0, 0.1])
                else: 
                    radial_ticks = np.sort(np.unique([0, val, val + 0.1 * abs(val) if val !=0 else 0.1]))
                    if len(radial_ticks) < 2 : radial_ticks = np.array([val, val + (0.1 if val == 0 else 0.1*abs(val))])
                    # Ensure only two distinct ticks for single value case after sorting, or a small range around it
                    if len(radial_ticks) > 1 and np.isclose(radial_ticks[0], radial_ticks[1]):
                         radial_ticks = np.array([radial_ticks[0], radial_ticks[0] + (0.1 if radial_ticks[0] == 0 else 0.1*abs(radial_ticks[0]))])
                    elif len(radial_ticks) > 2:
                         radial_ticks = radial_ticks[:2]
            elif data_min_val < data_max_val:
                # Use MaxNLocator to find good tick values
                locator = MaxNLocator(nbins=5, prune='both', steps=[1, 2, 2.5, 5, 10])
                radial_ticks = locator.tick_values(data_min_val, data_max_val)

                if data_min_val < 0 < data_max_val and not any(np.isclose(radial_ticks, 0)):
                    radial_ticks = np.sort(np.append(radial_ticks, 0))
                    if len(radial_ticks) > 6: # Re-evaluate if too dense
                        locator_refined = MaxNLocator(nbins=5, prune='both')
                        radial_ticks = locator_refined.tick_values(np.min(radial_ticks), np.max(radial_ticks))
            
            if radial_ticks is None or len(radial_ticks) < 2 : # Fallback if issues
                 radial_ticks = np.linspace(data_min_val, data_max_val, 3) if not np.isclose(data_min_val, data_max_val) else np.array([data_min_val, data_min_val + (0.1 if data_min_val == 0 else 0.1*abs(data_min_val))])
                 if len(radial_ticks) > 1 and np.isclose(radial_ticks[0], radial_ticks[1]): # Ensure distinct ticks
                    radial_ticks[1] = radial_ticks[0] + (0.1 if radial_ticks[0] == 0 else 0.1*abs(radial_ticks[0]) + 1e-6)

            ax.set_rgrids(radial_ticks, fmt="%.2g")
            ax.set_rlabel_position(22.5) # Degree position for radial labels
            for label in ax.get_yticklabels():
                label.set_fontsize(8) # Smaller font for radial tick labels

            ax.grid(True, linestyle='--', alpha=0.7)

            with torch.no_grad():
                adv_input_for_pred = adversarial_input_tensor.view(1, -1).to(stolen_model.device)
                stolen_pred_class, _ = stolen_model.predict(adv_input_for_pred)
                original_pred_class, _ = original_model.predict(adv_input_for_pred)

            plot_title = f"Sample {i+1}: {y_label_text}\n"
            # Ensure predictions are scalar for formatting if they are tensors/arrays
            stolen_pred_item = stolen_pred_class[0].item() if hasattr(stolen_pred_class[0], 'item') else stolen_pred_class[0]
            original_pred_item = original_pred_class[0].item() if hasattr(original_pred_class[0], 'item') else original_pred_class[0]
            plot_title += f"Target Pred: {original_pred_item}, Stolen Pred: {stolen_pred_item}"
            
            creation_time_pred = example_info.get('creation_time_prediction')
            if creation_time_pred is not None:
                # Ensure creation_time_pred is scalar if it's a tensor/array
                creation_pred_item = creation_time_pred.item() if hasattr(creation_time_pred, 'item') else creation_time_pred
                plot_title += f"\nQuery Time Stolen Pred: {creation_pred_item}" 
            
            ax.set_title(plot_title, fontsize=10, va='bottom', y=1.15) # Adjusted y for title

        plt.suptitle(f'ERENO Adversarial Examples from {attack_name}', fontsize=16)
        # Adjust rect in tight_layout to make space for suptitle and bottom elements
        fig.tight_layout(rect=[0, 0.03, 1, 0.93])


        return self.save_plot(fig, filename or f'{attack_name.replace(" ", "_").lower()}_ereno_adversarial_samples.png')

    def _plot_query_pca(
        self, 
        query_samples: List[Dict[str, Any]], 
        attack_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize query distribution using PCA.
        
        Args:
            query_samples: List of query information dictionaries
            attack_name: Name of the attack
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Extract input tensors from query samples
        inputs_list = []
        for query in query_samples:
            if 'is_adversarial_example' in query and query['is_adversarial_example']:
                if 'adversarial_image' in query:
                    inputs_list.append(query['adversarial_image'])
            elif 'inputs' in query:
                inputs_list.append(query['inputs'])
        
        if not inputs_list:
            raise ValueError(f"No inputs found for PCA plot of attack '{attack_name}'.")

        flattened_inputs = [self.to_numpy(s).flatten() for s in inputs_list]
        X = np.vstack(flattened_inputs)
        
        if X.shape[0] < 2 or X.shape[1] < 2:
            raise ValueError(f"Not enough data for PCA plot. Shape: {X.shape}.")

        pca = PCA(n_components=2)
        try: 
            X_pca = pca.fit_transform(X)
        except Exception as e_pca:
            raise ValueError(f"Error during PCA fitting: {e_pca}. Data shape: {X.shape}.")

        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        ax.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.5)
        ax.set_title(f'PCA of queries for {attack_name} ({len(inputs_list)} samples)')
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} Var.)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} Var.)')
        ax.grid(True, linestyle='--', alpha=0.7)
        
        return self.save_plot(fig, filename or f'{attack_name.replace(" ", "_").lower()}_query_pca.png')
    
    def plot_decision_boundary_with_queries(
        self,
        model: ModelInterface,
        attack: AttackInterface,
        test_loader: DataLoader, 
        data_name: str,
        benign_queries_tensor: Optional[torch.Tensor] = None, 
        max_reference_samples: Optional[int] = 1000,
        max_plot_queries: Optional[int] = None,
        max_plot_benign_queries: Optional[int] = None,
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize the decision boundary of a model with attack queries and benign queries.
        Args:
            model: Model instance
            attack: Attack instance
            test_loader: DataLoader for reference data
            data_name: Name of the dataset (e.g., 'MNIST')
            benign_queries_tensor: Tensor of benign queries
            max_reference_samples: Maximum number of reference samples to use
            max_plot_queries: Maximum number of attack queries to plot
            max_plot_benign_queries: Maximum number of benign queries to plot
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
        Returns:
            Path to the saved visualization
        """
        attack_name = attack.get_attack_info().get('attack_name')
        logger.info(f"Start plot_decision_boundary_with_queries for {attack_name} on {data_name}")
        
        # Prepare data
        plot_data = self._prepare_visualization_data(
            model=model,
            attack=attack,
            test_loader=test_loader,
            benign_queries_tensor=benign_queries_tensor,
            max_reference_samples=max_reference_samples,
            max_plot_queries=max_plot_queries,
            max_plot_benign_queries=max_plot_benign_queries
        )
        
        reference_X_flat = plot_data['reference_X_flat']
        reference_y_pred = plot_data['reference_y_pred']
        queries_X_flat = plot_data['queries_X_flat']
        benign_queries_X_flat = plot_data['benign_queries_X_flat'] 
        
        attack_name = attack.get_attack_info().get('attack_name')
        n_features = reference_X_flat.shape[1]

        pca_fit_data_parts = [reference_X_flat]
        if benign_queries_X_flat.shape[0] > 0:
            pca_fit_data_parts.append(benign_queries_X_flat)
        
        if len(pca_fit_data_parts) > 1:
            pca_fit_data = np.vstack(pca_fit_data_parts)
        elif len(pca_fit_data_parts) == 1:
            pca_fit_data = pca_fit_data_parts[0]
        else:
            logger.warning("No data for PCA fit available in plot_decision_boundary_with_queries.")
            pca_fit_data = np.array([]).reshape(0, n_features)


        # Dimensionality reduction
        if n_features > 2 and pca_fit_data.shape[0] > 1: 
            logger.info(f"Applying PCA to {pca_fit_data.shape[0]} samples for decision boundary plot.")
            pca = PCA(n_components=2, copy=True)
            pca.fit(pca_fit_data)
            
            reference_X_2d = pca.transform(reference_X_flat)
            queries_X_2d = pca.transform(queries_X_flat) if queries_X_flat.shape[0] > 0 else np.array([]).reshape(0, 2)
            benign_queries_X_2d = pca.transform(benign_queries_X_flat) if benign_queries_X_flat.shape[0] > 0 else np.array([]).reshape(0, 2)
            
            x_label = f'PC1 ({pca.explained_variance_ratio_[0]:.2%} Var)'
            y_label = f'PC2 ({pca.explained_variance_ratio_[1]:.2%} Var)'
            
            x_min, x_max = reference_X_2d[:, 0].min() - 1, reference_X_2d[:, 0].max() + 1
            y_min, y_max = reference_X_2d[:, 1].min() - 1, reference_X_2d[:, 1].max() + 1
            h = kwargs.get('mesh_step_size', 0.1) 
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
            mesh_points_2d = np.c_[xx.ravel(), yy.ravel()]
            
            
            try:
                mesh_points_original_space = pca.inverse_transform(mesh_points_2d)
            except Exception as e: 
                logger.error(f"PCA inverse_transform failed: {e}. Decision Boundary may not be plotted.")
                mesh_points_original_space = None
        elif n_features == 2:
            reference_X_2d = reference_X_flat
            queries_X_2d = queries_X_flat
            benign_queries_X_2d = benign_queries_X_flat
            x_label, y_label = 'Feature 1', 'Feature 2'
            
            x_min, x_max = reference_X_2d[:, 0].min() - 1, reference_X_2d[:, 0].max() + 1
            y_min, y_max = reference_X_2d[:, 1].min() - 1, reference_X_2d[:, 1].max() + 1
            h = kwargs.get('mesh_step_size', 0.1)
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
            mesh_points_original_space = np.c_[xx.ravel(), yy.ravel()]
        else: 
            logger.warning(f"Cannot plot 2D decision boundary for data with {n_features} features or too few PCA fit samples. Skipping boundary, plotting points only.")
            reference_X_2d = reference_X_flat[:, :2] if n_features > 1 else np.hstack((reference_X_flat, np.zeros_like(reference_X_flat)))
            queries_X_2d = queries_X_flat[:, :2] if queries_X_flat.shape[0] > 0 and n_features > 1 else (np.hstack((queries_X_flat, np.zeros_like(queries_X_flat))) if queries_X_flat.shape[0] > 0 else np.array([]).reshape(0,2))
            benign_queries_X_2d = benign_queries_X_flat[:, :2] if benign_queries_X_flat.shape[0] > 0 and n_features > 1 else (np.hstack((benign_queries_X_flat, np.zeros_like(benign_queries_X_flat))) if benign_queries_X_flat.shape[0] > 0 else np.array([]).reshape(0,2))
            x_label, y_label = (f'Feature 1 (Original)' if n_features >=1 else 'Dim 1'), (f'Feature 2 (Original)' if n_features >=2 else ('Dummy Dim 2' if n_features==1 else 'Dim 2'))
            mesh_points_original_space = None 

        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 10)))

        # Plot decision boundary
        if mesh_points_original_space is not None:
            # Reshape mesh_points_original_space to match model's expected input_shape (N, C, H, W) or (N, D)
            # This part is tricky and depends on the model. We need the original shape.
            # Annahme: model.get_model_info()['input_shape'] gibt (C,H,W) oder (D)
            model_input_shape_info = model.get_model_info().get('input_shape')
            if model_input_shape_info and len(model_input_shape_info) > 1: 
                try:
                    reshaped_mesh_points = mesh_points_original_space.reshape(mesh_points_original_space.shape[0], *model_input_shape_info)
                except ValueError as e:
                    logger.error(f"Could not reshape mesh points to {model_input_shape_info} for model prediction: {e}. Skipping Decision Boundary.")
                    reshaped_mesh_points = None
            else: # Tabular data
                reshaped_mesh_points = mesh_points_original_space

            if reshaped_mesh_points is not None:
                Z_pred = self._get_predictions(model, reshaped_mesh_points) # Expects (N, ...)
                Z_pred = Z_pred.reshape(xx.shape)
                ax.contourf(xx, yy, Z_pred, cmap=plt.cm.Paired, alpha=0.6, levels=np.arange(Z_pred.max() + 2) - 0.5)

        # Plot reference data
        ax.scatter(reference_X_2d[:, 0], reference_X_2d[:, 1], c=reference_y_pred,
                   cmap=plt.cm.Paired, marker='.', alpha=0.5, label='Reference (Model Pred)', edgecolor='k', s=20, zorder=2)
        
        if queries_X_2d.shape[0] > 0:
            ax.scatter(queries_X_2d[:, 0], queries_X_2d[:, 1], c='black', marker='x', alpha=0.8, label='Attack Queries', s=60, zorder=3)
        
        if benign_queries_X_2d.shape[0] > 0:
            ax.scatter(benign_queries_X_2d[:, 0], benign_queries_X_2d[:, 1], c='grey', marker='o', alpha=0.6, label='Benign Queries', edgecolor='k', s=30, zorder=1)
        
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        title = f'Decision Boundary ({data_name}) & {attack_name} Queries'
        if benign_queries_tensor is not None and benign_queries_tensor.shape[0] > 0 : title += ' + Benign'
        ax.set_title(title)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
        
        if filename is None:
            filename = f'{attack_name.replace(" ", "_").lower()}_{data_name.lower()}_decision_boundary_pca.png'
        
        return self.save_plot(fig, filename)

    def _extract_reference_data(self, test_loader: DataLoader, max_samples: Optional[int]) -> Tuple[np.ndarray, np.ndarray]:
        """Extracts data and true labels from DataLoader, limited by max_samples. Returns CPU numpy arrays."""
        X_list, y_list = [], []
        count = 0
        logger.debug(f"Extracting reference data from DataLoader (max {max_samples} samples)...")
        with torch.no_grad():
            for data, target in test_loader:  
                data_np = self.to_numpy(data)  
                target_np = self.to_numpy(target)
                
                num_to_take = data_np.shape[0]
                if max_samples is not None:
                    num_to_take = min(data_np.shape[0], max_samples - count)
                
                if num_to_take <= 0: break
                
                X_list.append(data_np[:num_to_take])
                y_list.append(target_np[:num_to_take])
                count += num_to_take
        
        if not X_list: 
            raise ValueError("No data extracted from DataLoader.")
        
        ref_X = np.concatenate(X_list, axis=0)
        ref_y = np.concatenate(y_list, axis=0).ravel()
        logger.debug(f"{ref_X.shape[0]} reference samples extracted.")
        return ref_X, ref_y

    def _get_input_tensor_from_query_info(self, query_info: Dict[str, Any]) -> Optional[torch.Tensor]:
        """Helper to get the relevant input tensor from a query_info dictionary."""
        if query_info.get('is_adversarial_example', False):
            return query_info.get('adversarial_image')
        else:
            return query_info.get('inputs')

    def _prepare_visualization_data(
        self,
        model: ModelInterface,
        attack: AttackInterface,
        test_loader: DataLoader,
        benign_queries_tensor: Optional[torch.Tensor] = None,
        max_reference_samples: Optional[int] = 1000,
        max_plot_queries: Optional[int] = None,
        max_plot_benign_queries: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Prepares all data needed for PCA and UMAP visualizations.
        Limits the number of attack and benign queries included for UMAP fitting and plotting.
        """
        attack_name = attack.get_attack_info().get('attack_name', 'UnknownAttack')
        logger.debug(f"Preparing visualization data for {attack_name}: max_ref={max_reference_samples}, "
                     f"max_attack_plot={max_plot_queries}, max_benign_plot={max_plot_benign_queries}")

        # 1. Extract Reference Data (from test_loader)
        reference_X_tensor_cpu, reference_y_true_tensor_cpu = self._extract_data_and_labels(
            test_loader, max_samples=max_reference_samples
        )
        reference_X_orig_shape_np = self.to_numpy(reference_X_tensor_cpu) # (N, C, H, W) or (N,D)
        reference_y_true_np = self.to_numpy(reference_y_true_tensor_cpu) # (N,)
        reference_X_flat_np = reference_X_orig_shape_np.reshape(reference_X_orig_shape_np.shape[0], -1)
        logger.debug(f"Reference data: X_orig {reference_X_orig_shape_np.shape}, X_flat {reference_X_flat_np.shape}, y_true {reference_y_true_np.shape}")

        # 2. Extract and Limit Attack Query Data
        query_history = attack.get_query_history()
        if query_history: # Sort by timestamp for consistent animation if timestamps exist
            query_history.sort(key=lambda q: q.get('timestamp', float('inf'))) 
        
        # Get all individual query_info dicts from history
        all_individual_query_infos = self._extract_individual_queries_from_history(query_history)
        
        # Select queries to plot based on max_plot_queries (takes the LATEST ones)
        if max_plot_queries is not None and len(all_individual_query_infos) > max_plot_queries:
            logger.info(f"Limiting attack queries for visualization from {len(all_individual_query_infos)} to the last {max_plot_queries}.")
            queries_info_to_plot = all_individual_query_infos[-max_plot_queries:]
        else:
            queries_info_to_plot = all_individual_query_infos
        
        # Extract the actual input tensors from the selected query_info dicts
        queries_X_orig_list_for_plot = []
        for qi in queries_info_to_plot:
            input_tensor = self._get_input_tensor_from_query_info(qi)
            if input_tensor is not None:
                queries_X_orig_list_for_plot.append(input_tensor.cpu()) 

        num_features = reference_X_flat_np.shape[1]
        if queries_X_orig_list_for_plot:
            # Stack to create a batch: (Num_Selected_Queries, C, H, W) or (Num_Selected_Queries, D)
            queries_X_orig_shape_np = torch.stack(queries_X_orig_list_for_plot).numpy()
            queries_X_flat_np = queries_X_orig_shape_np.reshape(queries_X_orig_shape_np.shape[0], -1)
        else:
            # Ensure correct empty shape if no queries
            empty_orig_shape = (0, *reference_X_orig_shape_np.shape[1:]) if reference_X_orig_shape_np.ndim > 1 else (0, num_features)
            queries_X_orig_shape_np = np.array([]).reshape(empty_orig_shape)
            queries_X_flat_np = np.array([]).reshape(0, num_features)
        logger.debug(f"Attack queries for plot (limited): orig {queries_X_orig_shape_np.shape}, flat {queries_X_flat_np.shape}")

        # 3. Prepare Benign Query Data (if provided)
        benign_queries_X_orig_shape_np = np.array([]).reshape(0, *reference_X_orig_shape_np.shape[1:])
        benign_queries_X_flat_np = np.array([]).reshape(0, num_features)
        if benign_queries_tensor is not None and benign_queries_tensor.shape[0] > 0:
            benign_np_temp = self.to_numpy(benign_queries_tensor)
            
            if max_plot_benign_queries is not None and benign_np_temp.shape[0] > max_plot_benign_queries:
                logger.info(f"Limiting benign queries for plot from {benign_np_temp.shape[0]} to the last {max_plot_benign_queries}.")
                benign_queries_X_orig_shape_np = benign_np_temp[-max_plot_benign_queries:]
            else:
                benign_queries_X_orig_shape_np = benign_np_temp
            
            benign_queries_X_flat_np = benign_queries_X_orig_shape_np.reshape(benign_queries_X_orig_shape_np.shape[0], -1)
        logger.debug(f"Benign queries for plot (limited): orig {benign_queries_X_orig_shape_np.shape}, flat {benign_queries_X_flat_np.shape}")

        # 4. Get Model Predictions (for coloring points in UMAP/PCA)
        reference_y_pred_np = self._get_predictions(model, reference_X_orig_shape_np)
        queries_y_pred_np = self._get_predictions(model, queries_X_orig_shape_np) if queries_X_orig_shape_np.shape[0] > 0 else np.array([])
        benign_y_pred_np = self._get_predictions(model, benign_queries_X_orig_shape_np) if benign_queries_X_orig_shape_np.shape[0] > 0 else np.array([])
        logger.debug(f"Predictions: ref {reference_y_pred_np.shape}, query {queries_y_pred_np.shape}, benign {benign_y_pred_np.shape}")

        # 5. Combine data for dimensionality reduction (UMAP/PCA fitting)
        combined_parts_for_reduction = [reference_X_flat_np] 
        if queries_X_flat_np.shape[0] > 0: combined_parts_for_reduction.append(queries_X_flat_np)
        if benign_queries_X_flat_np.shape[0] > 0: combined_parts_for_reduction.append(benign_queries_X_flat_np)
        
        combined_X_for_reduction_np = np.vstack(combined_parts_for_reduction) if combined_parts_for_reduction else np.array([]).reshape(0,num_features)
        logger.debug(f"Data for dimensionality reduction fitting: {combined_X_for_reduction_np.shape}")
        
        return {
            'reference_X_orig_shape': reference_X_orig_shape_np,
            'reference_X_flat': reference_X_flat_np,
            'reference_y_true': reference_y_true_np,
            'reference_y_pred': reference_y_pred_np,
            'queries_X_flat': queries_X_flat_np,
            'queries_X_orig_shape': queries_X_orig_shape_np, 
            'queries_y_pred': queries_y_pred_np,
            'benign_queries_X_flat': benign_queries_X_flat_np, 
            'benign_queries_X_orig_shape': benign_queries_X_orig_shape_np,
            'benign_y_pred': benign_y_pred_np,
            'combined_X_for_reduction': combined_X_for_reduction_np 
        }
    
    def plot_umap_projection(self,
                             model: ModelInterface,
                             attack: AttackInterface,
                             test_loader: DataLoader,
                             data_name: str,
                             benign_queries_tensor: Optional[torch.Tensor] = None,
                             max_reference_samples: Optional[int] = 1000,
                             umap_neighbors: int = 15,
                             umap_min_dist: float = 0.1,
                             max_plot_queries: Optional[int] = None, 
                             max_plot_benign_queries: Optional[int] = None,
                             filename: Optional[str] = None,
                             **kwargs) -> str:
        """
        Visualize UMAP projection of attack queries and reference data.
        Args:
            model: Model instance
            attack: Attack instance
            test_loader: DataLoader for reference data
            data_name: Name of the dataset (e.g., 'MNIST')
            benign_queries_tensor: Tensor of benign queries
            max_reference_samples: Maximum number of reference samples to use
            umap_neighbors: Number of neighbors for UMAP
            umap_min_dist: Minimum distance for UMAP
            max_plot_queries: Maximum number of attack queries to plot
            max_plot_benign_queries: Maximum number of benign queries to plot
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
        """
        attack_name = attack.get_attack_info().get('attack_name')
        logger.info(f"Starting plot_umap_projection for {attack_name} on {data_name}")

        plot_data = self._prepare_visualization_data(
            model, attack, test_loader, benign_queries_tensor,
            max_reference_samples, max_plot_queries, max_plot_benign_queries
        )
        reference_X_flat = plot_data['reference_X_flat']
        reference_y_pred = plot_data['reference_y_pred'] 
        queries_X_flat = plot_data['queries_X_flat']
        benign_queries_X_flat = plot_data['benign_queries_X_flat']
        combined_X_for_umap = plot_data['combined_X_for_reduction']

        attack_name = attack.get_attack_info().get('attack_name')

        if combined_X_for_umap.shape[0] == 0:
            raise ValueError(f"No data for UMAP projection. Combined shape: {combined_X_for_umap.shape}.")
        
        effective_umap_neighbors = min(umap_neighbors, combined_X_for_umap.shape[0] -1)
        if effective_umap_neighbors < 2 :
            raise ValueError(f"Not enough samples for UMAP. Combined shape: {combined_X_for_umap.shape}, n_neighbors: {effective_umap_neighbors}.")
        
        logger.info(f"Applying UMAP to {combined_X_for_umap.shape[0]} samples (n_neighbors={effective_umap_neighbors})...")
        reducer = umap.UMAP(n_neighbors=effective_umap_neighbors, min_dist=umap_min_dist, random_state=42, n_components=2)
        embedding = reducer.fit_transform(combined_X_for_umap)
        logger.info("UMAP Applied.")

        ref_end = reference_X_flat.shape[0]
        reference_embedding = embedding[:ref_end]
        
        current_idx = ref_end
        query_embedding = np.array([]).reshape(0,2)
        if queries_X_flat.shape[0] > 0:
            query_end = current_idx + queries_X_flat.shape[0]
            query_embedding = embedding[current_idx:query_end]
            current_idx = query_end
        
        benign_embedding = np.array([]).reshape(0,2)
        if benign_queries_X_flat.shape[0] > 0:
            benign_embedding = embedding[current_idx:]
        
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 10)))
        
        # Plot reference points
        if reference_embedding.shape[0] > 0:
            scatter_ref = ax.scatter(reference_embedding[:, 0], reference_embedding[:, 1],
                                     c=reference_y_pred, cmap='Spectral', s=kwargs.get('ref_size', 15), 
                                     zorder=1, alpha=0.6, label='Reference (Model Pred)')
        # Plot benign queries
        if benign_embedding.shape[0] > 0:
            ax.scatter(benign_embedding[:, 0], benign_embedding[:, 1], 
                       c='grey', marker='o', s=kwargs.get('benign_size', 30), 
                       label='Benign Queries', zorder=2, alpha=0.7, edgecolor='k')
        # Plot attack queries
        if query_embedding.shape[0] > 0:
            ax.scatter(query_embedding[:, 0], query_embedding[:, 1], 
                       c='black', marker='x', s=kwargs.get('attack_size', 70), 
                       label='Attack Queries', zorder=3, linewidths=1.5)

        title = f'UMAP: {data_name} by Model Pred.'
        sub_info = []
        if queries_X_flat.shape[0] > 0 : sub_info.append(f"{queries_X_flat.shape[0]} Attack Q.")
        if benign_queries_X_flat.shape[0] > 0 : sub_info.append(f"{benign_queries_X_flat.shape[0]} Benign Q.")
        if sub_info: title += f" ({', '.join(sub_info)})"
        ax.set_title(title, fontsize=14)

        ax.set_xlabel('UMAP 1', fontsize=12); ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_xticks(()); ax.set_yticks(())
        ax.grid(True, linestyle=':', alpha=0.5)

        if reference_embedding.shape[0] > 0 and len(reference_y_pred) > 0:
            unique_preds = np.unique(reference_y_pred)
            if -1 in unique_preds: # Filter out error predictions if any
                unique_preds = unique_preds[unique_preds != -1]
            if len(unique_preds) > 0: # Only show colorbar if there are valid predictions
                try: unique_preds = np.sort(unique_preds.astype(int))
                except ValueError: unique_preds = np.sort(unique_preds)
                
                cbar_boundaries = np.arange(len(unique_preds)+1)-0.5
                cbar_ticks = np.arange(len(unique_preds))

                if scatter_ref:
                    cbar = plt.colorbar(scatter_ref, ax=ax, boundaries=cbar_boundaries, ticks=cbar_ticks)
                    cbar.set_ticklabels(unique_preds)
                    cbar.set_label('Model Predicted Class', fontsize=10)
        
        handles, labels = ax.get_legend_handles_labels()
        if handles: 
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), loc='best', fontsize=10)
        
        plt.tight_layout()
        save_filename = filename or f'{attack_name.replace(" ", "_").lower()}_{data_name.lower()}_umap_projection.png'
        return self.save_plot(fig, save_filename)

    def plot_umap_projection_animated(self,
                                      model: ModelInterface,
                                      attack: AttackInterface,
                                      test_loader: DataLoader,
                                      data_name: str,
                                      benign_queries_tensor: Optional[torch.Tensor] = None,
                                      max_reference_samples: Optional[int] = 1000,
                                      umap_neighbors: int = 15,
                                      umap_min_dist: float = 0.1,
                                      frame_interval: int = 200,
                                      max_plot_queries: int = 200, 
                                      max_plot_benign_queries: Optional[int] = None,
                                      filename: Optional[str] = None,
                                      animation_writer: str = 'pillow', 
                                      **kwargs) -> str:
        """
        Visualize UMAP projection of attack queries and reference data with animation.
        Args:
            model: Model instance
            attack: Attack instance
            test_loader: DataLoader for reference data
            data_name: Name of the dataset (e.g., 'MNIST')
            benign_queries_tensor: Tensor of benign queries
            max_reference_samples: Maximum number of reference samples to use
            umap_neighbors: Number of neighbors for UMAP
            umap_min_dist: Minimum distance for UMAP
            frame_interval: Interval between frames in milliseconds
            max_plot_queries: Maximum number of attack queries to plot in animation
            max_plot_benign_queries: Maximum number of benign queries to plot in animation
            filename: Name of the output file (without path)
            animation_writer: Writer for the animation (e.g., 'pillow', 'ffmpeg')
            **kwargs: Additional keyword arguments for plotting
        Returns:
            Path to the saved visualization
        """
        attack_name = attack.get_attack_info().get('attack_name')
        logger.info(f"Starting plot_umap_projection_animated for {attack_name} on {data_name}")

        plot_data = self._prepare_visualization_data(
            model, attack, test_loader, benign_queries_tensor,
            max_reference_samples, max_plot_queries, max_plot_benign_queries
        )
        
        reference_X_flat = plot_data['reference_X_flat']
        reference_y_pred = plot_data['reference_y_pred']
        queries_X_flat_for_anim = plot_data['queries_X_flat'] 
        benign_queries_X_flat = plot_data['benign_queries_X_flat']
        combined_X_for_umap = plot_data['combined_X_for_reduction'] 

        attack_name = attack.get_attack_info().get('attack_name')

        if queries_X_flat_for_anim.shape[0] == 0:
            raise ValueError(f"No data for UMAP animation. Combined shape: {combined_X_for_umap.shape}.")

        if combined_X_for_umap.shape[0] < umap_neighbors:
            logger.warning(f"Samples ({combined_X_for_umap.shape[0]}) < n_neighbors ({umap_neighbors}). Reducing n_neighbors.")
            umap_neighbors = max(2, combined_X_for_umap.shape[0]-1)
            if umap_neighbors < 2:
                raise ValueError(f"Not enough samples for UMAP. Combined shape: {combined_X_for_umap.shape}, n_neighbors: {umap_neighbors}.")


        logger.info(f"Applying UMAP for animation to {combined_X_for_umap.shape[0]} samples (n_neighbors={umap_neighbors})...")
        reducer = umap.UMAP(n_neighbors=umap_neighbors, min_dist=umap_min_dist, random_state=42, n_components=2)
        embedding = reducer.fit_transform(combined_X_for_umap) 
        logger.info("UMAP Applied.")

        ref_end = reference_X_flat.shape[0]
        reference_embedding = embedding[:ref_end]
        
        current_idx = ref_end
        query_embedding_for_anim = np.array([]).reshape(0,2)
        if queries_X_flat_for_anim.shape[0] > 0:
            query_end = current_idx + queries_X_flat_for_anim.shape[0]
            query_embedding_for_anim = embedding[current_idx:query_end]
            current_idx = query_end
        
        benign_embedding = np.array([]).reshape(0,2)
        if benign_queries_X_flat.shape[0] > 0:
            benign_embedding = embedding[current_idx:]

        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 10)))
        
        if reference_embedding.shape[0] > 0:
            scatter_ref = ax.scatter(reference_embedding[:, 0], reference_embedding[:, 1],
                                     c=reference_y_pred, cmap='Spectral', s=kwargs.get('ref_size', 15), 
                                     zorder=1, alpha=0.6, label='Reference (Model Pred)')
        if benign_embedding.shape[0] > 0:
            ax.scatter(benign_embedding[:, 0], benign_embedding[:, 1], 
                       c='grey', marker='o', s=kwargs.get('benign_size',30), 
                       label='Benign Queries', zorder=2, alpha=0.7, edgecolor='k')

        attack_points_plot = ax.scatter([], [], c='black', marker='x', s=kwargs.get('attack_size',70), label='Attack Queries (Current)', zorder=3, linewidths=1.5)
        attack_trail_plot = ax.plot([], [], color='black', linestyle='-', linewidth=0.8, alpha=0.5, zorder=3, label='Attack Path')[0] 
        last_query_highlight = ax.scatter([], [], c='red', marker='o', s=kwargs.get('attack_highlight_size',100), label='Last Attack Query', zorder=4, edgecolor='black', linewidth=1)


        ax_min_x, ax_max_x = embedding[:,0].min()-0.5, embedding[:,0].max()+0.5
        ax_min_y, ax_max_y = embedding[:,1].min()-0.5, embedding[:,1].max()+0.5
        ax.set_xlim(ax_min_x, ax_max_x); ax.set_ylim(ax_min_y, ax_max_y)
        ax.set_xlabel('UMAP 1', fontsize=12); ax.set_ylabel('UMAP 2', fontsize=12)
        ax.set_xticks(()); ax.set_yticks(())
        ax.grid(True, linestyle=':', alpha=0.5)

        title_base = f'UMAP Anim: {data_name} ({attack_name})'
        if benign_queries_tensor is not None and benign_queries_tensor.shape[0] > 0: title_base += ' +Benign Q.'

        if reference_embedding.shape[0] > 0 and len(reference_y_pred) > 0: # Colorbar
            unique_preds = np.unique(reference_y_pred); unique_preds = unique_preds[unique_preds != -1]
            if len(unique_preds) > 0:
                try: unique_preds = np.sort(unique_preds.astype(int))
                except ValueError: unique_preds = np.sort(unique_preds)
                cbar = plt.colorbar(scatter_ref, ax=ax, boundaries=np.arange(len(unique_preds)+1)-0.5, ticks=np.arange(len(unique_preds)))
                cbar.set_ticklabels(unique_preds); cbar.set_label('Model Pred. Class', fontsize=10)
        
        handles, labels = ax.get_legend_handles_labels()
        if handles: 
            ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), loc='best', fontsize=10)

        num_animation_frames = query_embedding_for_anim.shape[0]

        def update_anim(frame_num):
            current_query_points = query_embedding_for_anim[:frame_num + 1]
            attack_points_plot.set_offsets(current_query_points)
            attack_trail_plot.set_data(current_query_points[:,0], current_query_points[:,1])
            
            if frame_num >= 0 and current_query_points.shape[0] > 0:
                 last_query_highlight.set_offsets(current_query_points[-1,:])
                 last_query_highlight.set_visible(True)
            else:
                 last_query_highlight.set_visible(False)

            ax.set_title(f'{title_base} - Query {frame_num + 1}/{num_animation_frames}', fontsize=14)
            return attack_points_plot, attack_trail_plot, last_query_highlight
        
        anim = animation.FuncAnimation(fig, update_anim, frames=num_animation_frames,
                                       interval=frame_interval, blit=True, repeat=False)
        
        
        base_save_filename = filename or f'{attack_name.replace(" ", "_").lower()}_{data_name.lower()}_umap_animated'
        calculated_fps = max(1, int(1000 / frame_interval))
        final_save_path = self.save_animation(
                anim, 
                f"{base_save_filename}.gif", 
                writer_name=animation_writer, 
                fps=calculated_fps
        )

        return final_save_path

    def get_visualizer_info(self) -> Dict[str, Any]:
        """
        Get information about the visualizer.
        
        Returns:
            Dictionary with visualizer information
        """
        return {
            'name': 'AttackVisualizer',
            'description': 'Visualizer for model stealing attack processes and results',
            'output_dir': self.output_dir
        }