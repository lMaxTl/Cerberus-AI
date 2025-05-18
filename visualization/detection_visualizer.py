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
        y_true: Union[np.ndarray, List, torch.Tensor], 
        y_scores: Union[np.ndarray, List, torch.Tensor], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create a ROC curve for detection results.
        
        Args:
            y_true: True labels (0 for normal, 1 for attack)
            y_scores: Detection scores
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        y_true = self.to_numpy(y_true)
        y_scores = self.to_numpy(y_scores)
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Create figure
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        
        # Plot ROC curve
        ax.plot(fpr, tpr, color='darkorange', lw=2, 
               label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        
        # Set labels and limits
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC curve for {detection_name}')
        ax.legend(loc="lower right")
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Save and return path
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_roc.png'
        
        return self.save_plot(fig, filename)
    
    def plot_precision_recall(
        self, 
        y_true: Union[np.ndarray, List, torch.Tensor], 
        y_scores: Union[np.ndarray, List, torch.Tensor], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Create a Precision-Recall curve for detection results.
        
        Args:
            y_true: True labels (0 for normal, 1 for attack)
            y_scores: Detection scores
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        y_true = self.to_numpy(y_true)
        y_scores = self.to_numpy(y_scores)
        
        # Calculate Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        
        # Create figure
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        
        # Plot Precision-Recall curve
        ax.plot(recall, precision, color='blue', lw=2, 
               label=f'Precision-Recall curve (AUC = {pr_auc:.2f})')
        
        # Set labels
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'Precision-Recall curve for {detection_name}')
        ax.legend(loc="lower left")
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Save and return path
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_precision_recall.png'
        
        return self.save_plot(fig, filename)
    
    def plot_detection_threshold_analysis(
        self, 
        y_true: Union[np.ndarray, List, torch.Tensor], 
        y_scores: Union[np.ndarray, List, torch.Tensor], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Analyze different thresholds for detection.
        
        Args:
            y_true: True labels (0 for normal, 1 for attack)
            y_scores: Detection scores
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        y_true = self.to_numpy(y_true)
        y_scores = self.to_numpy(y_scores)
        
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        
        # Calculate accuracy for different thresholds
        accuracies = []
        for threshold in thresholds:
            y_pred = (y_scores >= threshold).astype(int)
            accuracy = np.mean(y_pred == y_true)
            accuracies.append(accuracy)
        
        # Create figure
        fig, axs = plt.subplots(2, 1, figsize=kwargs.get('figsize', (12, 10)))
        
        # Plot accuracy vs threshold
        axs[0].plot(thresholds, accuracies, 'b-', label='Accuracy')
        axs[0].set_xlabel('Threshold')
        axs[0].set_ylabel('Accuracy')
        axs[0].set_title(f'Accuracy vs. Threshold for {detection_name}')
        axs[0].grid(True, linestyle='--', alpha=0.7)
        axs[0].legend()
        
        # Plot TPR and FPR vs threshold
        # Ensure tpr and fpr have the same length as thresholds
        if len(tpr) > len(thresholds):
            tpr = tpr[:-1]  # Remove last element to match thresholds length
        if len(fpr) > len(thresholds):
            fpr = fpr[:-1]  # Remove last element to match thresholds length
            
        axs[1].plot(thresholds, tpr, 'g-', label='True Positive Rate')
        axs[1].plot(thresholds, fpr, 'r-', label='False Positive Rate')
        axs[1].set_xlabel('Threshold')
        axs[1].set_ylabel('Rate')
        axs[1].set_title(f'TPR and FPR vs. Threshold for {detection_name}')
        axs[1].grid(True, linestyle='--', alpha=0.7)
        axs[1].legend()
        
        plt.tight_layout()
        
        # Save and return path
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_threshold_analysis.png'
        
        return self.save_plot(fig, filename)
    
    def plot_query_patterns(
        self, 
        normal_queries: Union[np.ndarray, List, torch.Tensor], 
        attack_queries: Union[np.ndarray, List, torch.Tensor], 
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
        normal_queries = self.to_numpy(normal_queries)
        attack_queries = self.to_numpy(attack_queries)
        
        # Reshape queries if necessary
        if len(normal_queries.shape) > 2:
            normal_queries = normal_queries.reshape(normal_queries.shape[0], -1)
        
        if len(attack_queries.shape) > 2:
            attack_queries = attack_queries.reshape(attack_queries.shape[0], -1)
        
        # Combine queries
        combined_queries = np.vstack([normal_queries, attack_queries])
        
        # Create labels (0 for normal, 1 for attack)
        labels = np.zeros(combined_queries.shape[0])
        labels[normal_queries.shape[0]:] = 1
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        queries_tsne = tsne.fit_transform(combined_queries)
        
        # Create figure
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        
        # Plot normal queries
        ax.scatter(queries_tsne[:normal_queries.shape[0], 0], 
                  queries_tsne[:normal_queries.shape[0], 1], 
                  label='Normal Queries', alpha=0.7, c='blue')
        
        # Plot attack queries
        ax.scatter(queries_tsne[normal_queries.shape[0]:, 0], 
                  queries_tsne[normal_queries.shape[0]:, 1], 
                  label='Attack Queries', alpha=0.7, c='red')
        
        # Set labels
        ax.set_title(f't-SNE Visualization of Query Patterns for {detection_name}')
        ax.set_xlabel('t-SNE Component 1')
        ax.set_ylabel('t-SNE Component 2')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Save and return path
        if filename is None:
            filename = f'{detection_name.replace(" ", "_").lower()}_query_patterns_tsne.png'
        
        return self.save_plot(fig, filename)
    
    def plot_l2_distance_distributions(
        self, 
        data_groups: List[Tuple[Union[np.ndarray, List, torch.Tensor], str]],
        plot_title: str = "L2 Distance Distributions",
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
        
        # Set main title
        fig.suptitle(plot_title, fontsize=16)
        plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust for suptitle
        
        # Save and return path
        if filename is None:
            filename = f'{plot_title.replace(" ", "_").lower()}_l2_distances.png'
        
        return self.save_plot(fig, filename)
    
    def plot_detection_over_time(
        self, 
        detection_scores: Union[np.ndarray, List, torch.Tensor], 
        attack_points: List[int], 
        detection_name: str, 
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Visualize detection scores over time.
        
        Args:
            detection_scores: Detection scores over time
            attack_points: Time points when attacks occurred
            detection_name: Name of the detection method
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Convert to numpy if needed
        detection_scores = self.to_numpy(detection_scores)
        
        # Create figure
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (12, 6)))
        
        # Plot detection scores
        ax.plot(detection_scores, 'b-', label='Detection score')
        
        # Mark attack points
        for attack_point in attack_points:
            ax.axvline(x=attack_point, color='r', linestyle='--', alpha=0.5)
        
        # Add legend for attack points
        ax.axvline(x=-1, color='r', linestyle='--', label='Attack point')
        
        # Set labels
        ax.set_title(f'Detection scores over time for {detection_name}')
        ax.set_xlabel('Time')
        ax.set_ylabel('Detection score')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Save and return path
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
