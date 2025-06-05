"""
Detection visualizer module.

This module provides visualization tools for model stealing attack detection.
"""

import os
import logging
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.manifold import TSNE

from visualization.interfaces.base_visualizer import BaseVisualizer
from core.registry import visualizer_registry

logger = logging.getLogger(__name__)

@visualizer_registry.register('detection_visualizer')
class DetectionVisualizer(BaseVisualizer):
    """
    Visualizer for model stealing attack detection.
    
    This class provides methods for visualizing detection results,
    including ROC curves, precision-recall curves, threshold analysis,
    and query patterns.
    """
    
    def __init__(self, output_dir: str = './visualizations', **kwargs):
        """
        Initialize the detection visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
        """
        super().__init__(output_dir=output_dir, **kwargs)
        logger.info(f"Initialized DetectionVisualizer")
    
    def plot_detection_roc(
        self, 
        fpr: Union[np.ndarray, List, torch.Tensor], 
        tpr: Union[np.ndarray, List, torch.Tensor],
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create a ROC curve for detection results.
        
        Args:
            fpr: False positive rates
            tpr: True positive rates
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        if fpr.ndim == 0 or tpr.ndim == 0 or len(fpr) < 2 or len(tpr) < 2:
            raise ValueError("fpr and tpr must be 1D arrays with at least two points each.")
        else:
            roc_auc = auc(fpr, tpr)
            fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
            ax.plot(fpr, tpr, color='darkorange', lw=2,
                   label=f'ROC curve (AUC = {roc_auc:.2f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'ROC curve for {detection_name}')
            ax.legend(loc="lower right")
            ax.grid(True, linestyle='--', alpha=0.7)
        
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_roc.png'
        return self.save_plot(fig, filename)
    
    def plot_precision_recall(
        self, 
        precision: Union[np.ndarray, List, torch.Tensor], 
        recall: Union[np.ndarray, List, torch.Tensor], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create a Precision-Recall curve for detection results.
        
        Args:
            precision: Precision values
            recall: Recall values
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        if precision.ndim == 0 or recall.ndim == 0 or len(precision) < 2 or len(recall) < 2:
            raise ValueError("precision and recall must be 1D arrays with at least two points each.")

        # sklearn returns recall in decreasing order, so reverse for AUC.
        if recall[-1] < recall[0]: # If recall is descending
            pr_auc = auc(recall[::-1], precision[::-1])
        else: # Recall is ascending
            pr_auc = auc(recall, precision)

        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        ax.plot(recall, precision, color='blue', lw=2, 
                label=f'Precision-Recall curve (AUC = {pr_auc:.2f})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_ylim([0.0, 1.05])
        ax.set_xlim([0.0, 1.0])
        ax.set_title(f'Precision-Recall curve for {detection_name}')
        ax.legend(loc="lower left") # Or best
        ax.grid(True, linestyle='--', alpha=0.7)
        
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_precision_recall.png'
        return self.save_plot(fig, filename)
    
    def plot_detection_threshold_analysis(
        self, 
        fpr_values: Union[np.ndarray, List, torch.Tensor], 
        tpr_values: Union[np.ndarray, List, torch.Tensor],
        thresholds: Union[np.ndarray, List, torch.Tensor], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Analyze different thresholds for detection.
        
        Args:
            fpr: False positive rates, corresponding to thresholds
            tpr: True positive rates, corresponding to thresholds
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        fpr = self.to_numpy(fpr_values)
        tpr = self.to_numpy(tpr_values)
        thresholds = self.to_numpy(thresholds)

        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 8)))
       


        # Create figure
        ax.plot(thresholds, tpr, 'g-', label='True Positive Rate (Recall)')
        ax.plot(thresholds, fpr, 'r-', label='False Positive Rate')

        ax.set_xlabel('Threshold (Score)')
        ax.set_ylabel('Rate')
        ax.set_title(f'TPR and FPR vs. Threshold for {detection_name}')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        
        if len(tpr) == len(fpr) and len(tpr) > 0:
            youden_j = tpr - fpr
            optimal_idx = np.argmax(youden_j)
            optimal_threshold = thresholds[optimal_idx]
            ax.plot(optimal_threshold, tpr[optimal_idx], 'go', markersize=8, label=f'Optimal TPR (Thresh={optimal_threshold:.2f})')
            ax.plot(optimal_threshold, fpr[optimal_idx], 'ro', markersize=8, label=f'Optimal FPR (Thresh={optimal_threshold:.2f})')
            logger.info(f"Optimal threshold for {detection_name} (Youden's J): {optimal_threshold:.4f} "
                        f"(TPR: {tpr[optimal_idx]:.4f}, FPR: {fpr[optimal_idx]:.4f})")

        plt.tight_layout()
        
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_threshold_analysis.png'
        return self.save_plot(fig, filename)
    
    def plot_query_patterns(
        self, 
        normal_query_features: List[np.ndarray], 
        attack_query_features: List[np.ndarray],
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize patterns in normal and attack queries using t-SNE.
        
        Args:
            normal_queries: Queries from normal users
            attack_queries: Queries from attackers
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        normal_queries_np = np.array([])
        if normal_query_features and len(normal_query_features) > 0:
            try:
                normal_queries_np = np.vstack(normal_query_features)
            except ValueError as e:
                raise ValueError(f"Could not stack normal_query_features: {e}. Ensure all features are compatible for stacking.")


        attack_queries_np = np.array([])
        if attack_query_features and len(attack_query_features) > 0:
            try:
                attack_queries_np = np.vstack(attack_query_features)
            except ValueError as e:
                raise ValueError(f"Could not stack attack_query_features: {e}. Ensure all features are compatible for stacking.")

        if normal_queries_np.size == 0 and attack_queries_np.size == 0:
            raise ValueError("No query features provided for t-SNE plot. Ensure normal_query_features and attack_query_features are populated.")
       
        # Ensure they are 2D
        if normal_queries_np.size > 0 and normal_queries_np.ndim == 1:
            normal_queries_np = normal_queries_np.reshape(1, -1)
        if attack_queries_np.size > 0 and attack_queries_np.ndim == 1:
            attack_queries_np = attack_queries_np.reshape(1, -1)

        # Combine queries, handle cases where one set is empty
        labels_list = []
        queries_list = []
        
        num_normal = 0
        if normal_queries_np.size > 0:
            queries_list.append(normal_queries_np)
            labels_list.extend([0] * normal_queries_np.shape[0])
            num_normal = normal_queries_np.shape[0]

        num_attack = 0
        if attack_queries_np.size > 0:
            queries_list.append(attack_queries_np)
            labels_list.extend([1] * attack_queries_np.shape[0])
            num_attack = attack_queries_np.shape[0]

        if not queries_list:
            raise ValueError("No valid query features provided for t-SNE plot. Ensure normal_query_features and attack_query_features are populated.")

        combined_queries = np.vstack(queries_list)
        labels = np.array(labels_list)
        
        if combined_queries.shape[0] < 2 : # t-SNE needs multiple samples
            logger.warning(f"Not enough samples for t-SNE for {detection_name} (have {combined_queries.shape[0]}). Skipping t-SNE.")
            fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
            ax.text(0.5, 0.5, "Not enough samples for t-SNE", ha="center", va="center")
            ax.set_title(f't-SNE Visualization for {detection_name} (Not enough samples)')
        else:
            # Apply t-SNE
            tsne_perplexity = min(30, max(1, combined_queries.shape[0] - 1)) # Perplexity should be less than num samples
            tsne = TSNE(n_components=2, random_state=42, perplexity=tsne_perplexity, n_iter=300, init='pca') # Added n_iter and init
            queries_tsne = tsne.fit_transform(combined_queries)
            
            fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
            
            if num_normal > 0:
                ax.scatter(queries_tsne[:num_normal, 0], 
                          queries_tsne[:num_normal, 1], 
                          label=f'Normal Queries ({num_normal})', alpha=0.7, c='blue')
            
            if num_attack > 0:
                ax.scatter(queries_tsne[num_normal:, 0], 
                          queries_tsne[num_normal:, 1], 
                          label=f'Attack Queries ({num_attack})', alpha=0.7, c='red')
            
            ax.set_title(f't-SNE Visualization of Query Patterns for {detection_name}')
            ax.set_xlabel('t-SNE Component 1')
            ax.set_ylabel('t-SNE Component 2')
            if num_normal > 0 or num_attack > 0: ax.legend()
            ax.grid(True, linestyle='--', alpha=0.7)
        
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_query_patterns_tsne.png'
        return self.save_plot(fig, filename)

    def plot_l2_prada_distance_distributions(
        self,
        data_groups: List[Tuple[Union[np.ndarray, List, torch.Tensor], str]],
        plot_title: str = "PRADA D_min Distributions",
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create a 2x2 grid of histograms for L2 distance distributions.
        Args:
            data_groups: List of tuples (distances, label)
            plot_title: Main title for the plot
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting

        
        Returns:
            Path to the saved visualization

        """
        if len(data_groups) != 4:
            raise ValueError("This function is designed to create a 2x2 grid, so 4 data groups are expected.")
        
        # Create figure
        fig, axs = plt.subplots(2, 2, figsize=kwargs.get('figsize', (12, 10)))
        axs = axs.flatten()  # Flatten for easy iteration
        
        # Plot each group
        for i, (distances, label) in enumerate(data_groups):
            # Convert to numpy if needed
            distances = self.to_numpy(distances)
            
            axs[i].hist(distances, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            axs[i].set_xlabel(f'L2 distance ({label})')
            axs[i].set_ylabel('Count')
            axs[i].grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        if filename is None:
            filename = f'{plot_title.replace(" ", "_").lower()}_l2_distances.png'
        
        return self.save_plot(fig, filename)

    
    def plot_l2_distance_distributions(
        self,
        normal_query_features: List[np.ndarray], 
        attack_query_features: List[np.ndarray], 
        plot_title: str = "L2 Norm Distributions of Queries",
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create histograms for L2 norm distributions of normal and attack queries.

        Args:
            normal_queries: Queries from normal users/sources.
            attack_queries: Queries from attacker/suspicious sources.
            plot_title: Main title for the plot.
            filename: Name of the output file (without path).
            **kwargs: Additional keyword arguments for plotting (e.g., figsize, bins).

        Returns:
            Path to the saved visualization.
        """
        normal_l2_norms = np.array([])
        if normal_query_features and any(f is not None for f in normal_query_features):
            # Filter out None values and ensure they are actual arrays before norm
            valid_normal_features = [f for f in normal_query_features if f is not None and isinstance(f, np.ndarray) and f.size > 0]
            if valid_normal_features:
                try:
                    normal_l2_norms = np.array([np.linalg.norm(f) for f in valid_normal_features])
                except Exception as e:
                    logger.error(f"Error calculating L2 norms for normal queries: {e}")

        attack_l2_norms = np.array([])
        if attack_query_features and any(f is not None for f in attack_query_features):
            valid_attack_features = [f for f in attack_query_features if f is not None and isinstance(f, np.ndarray) and f.size > 0]
            if valid_attack_features:
                try:
                    attack_l2_norms = np.array([np.linalg.norm(f) for f in valid_attack_features])
                except Exception as e:
                    logger.error(f"Error calculating L2 norms for attack queries: {e}")


        fig, axs = plt.subplots(1, 2, figsize=kwargs.get('figsize', (15, 6)))
        bins = kwargs.get('bins', 30)

        if normal_l2_norms.size > 0:
            axs[0].hist(normal_l2_norms, bins=bins, alpha=0.7, color='skyblue', edgecolor='black', label='Normal Queries')
            axs[0].set_title(f'Normal Queries L2 Norms ({len(normal_l2_norms)} samples)')
        else:
            axs[0].text(0.5, 0.5, 'No normal query data', ha='center', va='center')
            axs[0].set_title('Normal Queries L2 Norms (No Data)')
        axs[0].set_xlabel('L2 Norm')
        axs[0].set_ylabel('Count')
        axs[0].grid(True, linestyle='--', alpha=0.6)
        if normal_l2_norms.size > 0: axs[0].legend()

        if attack_l2_norms.size > 0:
            axs[1].hist(attack_l2_norms, bins=bins, alpha=0.7, color='salmon', edgecolor='black', label='Attack Queries')
            axs[1].set_title(f'Attack Queries L2 Norms ({len(attack_l2_norms)} samples)')
        else:
            axs[1].text(0.5, 0.5, 'No attack query data', ha='center', va='center')
            axs[1].set_title('Attack Queries L2 Norms (No Data)')
        axs[1].set_xlabel('L2 Norm')
        axs[1].grid(True, linestyle='--', alpha=0.6)
        if attack_l2_norms.size > 0: axs[1].legend()

        fig.suptitle(plot_title, fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

        if filename is None:
            safe_title = "".join(c if c.isalnum() or c in (' ', '_') else "" for c in plot_title).rstrip()
            filename = f'{safe_title.replace(" ", "_").lower()}_l2_norm_distributions.png'
        return self.save_plot(fig, filename)
    
    def plot_detection_over_time(
        self, 
        cumulative_detection_counts: Union[np.ndarray, List, torch.Tensor], 
        actual_attack_timesteps: List[int], 
        detection_name: str, 
        total_queries_in_history: int,
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize cumulative detected attacks over time, marking actual attack occurrences.

        Args:
            cumulative_detection_counts: Cumulative count of detected attacks at each timestep.
            actual_attack_timesteps: List of timesteps (indices) where an attack occurred.
            detection_name: Name of the detection method.
            filename: Name of the output file (without path).
            **kwargs: Additional keyword arguments for plotting (e.g., figsize).
            
        Returns:
            Path to the saved visualization.
        """
        # Convert to numpy if needed
        cumulative_counts_np = self.to_numpy(cumulative_detection_counts)
        
        if cumulative_counts_np.ndim == 0 or cumulative_counts_np.size == 0:
            raise ValueError("cumulative_detection_counts must be a non-empty 1D array or list.")
        else:
            # timesteps should be the number of items in the sorted query history
            timesteps = np.arange(total_queries_in_history) # Use total_queries_in_history
            
            fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 6)))

            # Ensure cumulative_counts_np matches length of timesteps
            if len(cumulative_counts_np) != total_queries_in_history:
                logger.warning(f"Length mismatch for detection_over_time: "
                               f"cumulative_counts ({len(cumulative_counts_np)}) vs "
                               f"total_queries_in_history ({total_queries_in_history}). Plotting with available counts.")
                # Plot with the length of cumulative_counts_np if different
                ax.plot(np.arange(len(cumulative_counts_np)), cumulative_counts_np, 'b-', label='Cumulative Detected Attacks')
            else:
                 ax.plot(timesteps, cumulative_counts_np, 'b-', label='Cumulative Detected Attacks')


            attack_label_added = False
            for attack_idx in actual_attack_timesteps: # These are indices from sorted list
                if 0 <= attack_idx < total_queries_in_history:
                    label = 'Actual Attack Occurred' if not attack_label_added else None
                    ax.axvline(x=attack_idx, color='r', linestyle='--', alpha=0.7, label=label)
                    if not attack_label_added: attack_label_added = True
                else:
                    logger.warning(f"Attack timestep index {attack_idx} is out of bounds for total queries in history {total_queries_in_history}.")

            ax.set_title(f'Detection Performance Over Time for {detection_name}')
            ax.set_xlabel(f'Query Index (Total {total_queries_in_history})')
            ax.set_ylabel('Cumulative Detected Attacks')
            if cumulative_counts_np.size > 0 or attack_label_added: ax.legend() # Show legend if there's something to label
            ax.grid(True, linestyle='--', alpha=0.7)
        
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_detection_over_time.png'
        return self.save_plot(fig, filename)
    
    def compare_detection_methods(
        self, 
        y_true: Union[np.ndarray, List, torch.Tensor], 
        scores_dict: Dict[str, Union[np.ndarray, List, torch.Tensor]], 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Compare different detection methods using ROC curves.
        
        Args:
            y_true: True labels (0 for normal, 1 for attack)
            scores_dict: Dictionary with detection scores for different methods
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        y_true = self.to_numpy(y_true)
        
        # Create figure
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        
        # Plot ROC curves for each method
        for method_name, scores in scores_dict.items():
            # Convert to numpy if needed
            scores = self.to_numpy(scores)
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_auc = auc(fpr, tpr)
            
            # Plot ROC curve
            ax.plot(fpr, tpr, lw=2, label=f'{method_name} (AUC = {roc_auc:.2f})')
        
        # Plot diagonal
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        
        # Set labels and limits
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Comparison of different detection methods')
        ax.legend(loc="lower right")
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Save and return path
        if filename is None:
            filename = 'detection_methods_comparison.png'
        
        return self.save_plot(fig, filename)
    
    def get_visualizer_info(self) -> Dict[str, Any]:
        """
        Get information about the visualizer.
        
        Returns:
            Dictionary with visualizer information
        """
        return {
            'name': 'DetectionVisualizer',
            'description': 'Visualizer for model stealing attack detection',
            'output_dir': self.output_dir
        }
