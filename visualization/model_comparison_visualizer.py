"""
Model comparison visualizer module.

This module provides visualization tools for comparing original and stolen models.
"""

import os
import logging
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
import torch
from typing import Dict, List, Optional, Tuple, Any, Union
from sklearn.metrics import confusion_matrix, accuracy_score
from torch.utils.data import DataLoader

from visualization.interfaces.base_visualizer import BaseVisualizer
from core.registry import visualizer_registry
from models.interfaces.model_interface import ModelInterface

logger = logging.getLogger(__name__)

@visualizer_registry.register('model_comparison_visualizer')
class ModelComparisonVisualizer(BaseVisualizer):
    """
    Visualizer for comparing original and stolen models.
    
    This class provides methods for visualizing the differences between
    an original model and a stolen model, including prediction comparisons,
    decision boundaries, confidence distributions, and feature importance.
    """
    
    def __init__(
        self, 
        original_model: ModelInterface, 
        stolen_model: ModelInterface, 
        output_dir: str = './visualizations',
        **kwargs
    ):
        """
        Initialize the model comparison visualizer.
        
        Args:
            original_model: Original model
            stolen_model: Stolen model
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments
        """
        super().__init__(output_dir=output_dir, **kwargs)
        self.original_model = original_model
        self.stolen_model = stolen_model
        
        logger.info(f"Initialized ModelComparisonVisualizer with models: "
                   f"{original_model.__class__.__name__} and {stolen_model.__class__.__name__}")
    
  
    def _normalize_input_shape_for_model(self, data: torch.Tensor, model: ModelInterface) -> torch.Tensor:
        """
        Normalizes input data tensor shape for a given model's expected input.
        Moves data to the model's device.

        Args:
            data (torch.Tensor): Input data tensor (assumed to be a batch, N, ...).
            model (ModelInterface): The model for which to normalize the shape.

        Returns:
            torch.Tensor: Normalized data tensor on the model's device.
        """
        target_device = getattr(model, 'device', torch.device('cpu'))
        data_on_device = data.to(target_device)

        model_info = model.get_model_info()
        expected_input_shape = model_info.get('input_shape') # e.g., (C, H, W) or (D_features)

        if not expected_input_shape:
            logger.warning(f"Model '{model_info.get('model_name', 'Unknown')}' does not provide 'input_shape' in get_model_info(). Returning data as is.")
            return data_on_device

        # Expected number of dimensions for a single sample
        expected_sample_dims = len(expected_input_shape) 
        # Expected number of dimensions for a batch (N, C, H, W) or (N, D)
        expected_batch_dims = expected_sample_dims + 1

        if data_on_device.ndim == expected_batch_dims: # Already (N, C, H, W) or (N, D)
            # Optionally, check if inner dimensions match
            if data_on_device.shape[1:] == expected_input_shape:
                return data_on_device
            else:
                # Attempt to reshape if total elements match and it's a common flattening/unflattening case
                if data_on_device.shape[0] > 0 and np.prod(data_on_device.shape[1:]) == np.prod(expected_input_shape):
                    try:
                        reshaped_data = data_on_device.reshape(data_on_device.shape[0], *expected_input_shape)
                        logger.debug(f"Reshaped data from {data_on_device.shape} to {reshaped_data.shape} for model {model_info.get('model_name')}")
                        return reshaped_data
                    except RuntimeError as e:
                        logger.warning(f"Could not reshape data from {data_on_device.shape} to match model's expected inner shape {expected_input_shape} (after batch): {e}. Using as is.")
                        return data_on_device
                logger.warning(f"Data batch inner shape {data_on_device.shape[1:]} does not match model's expected {expected_input_shape} for model {model_info.get('model_name')}. Using as is.")
                return data_on_device
        elif data_on_device.ndim == expected_sample_dims: # (C, H, W) or (D) -> add batch dim
            return data_on_device.unsqueeze(0)
        else:
            # Try a common case: data is (N, D_flat) but model expects (N, C, H, W)
            if data_on_device.ndim == 2 and expected_sample_dims > 1 and np.prod(expected_input_shape) == data_on_device.shape[1]:
                try:
                    reshaped_data = data_on_device.reshape(data_on_device.shape[0], *expected_input_shape)
                    logger.debug(f"Reshaped flattened data from {data_on_device.shape} to {reshaped_data.shape} for model {model_info.get('model_name')}")
                    return reshaped_data
                except RuntimeError as e:
                    logger.warning(f"Could not unflatten data from {data_on_device.shape} to (-1, {expected_input_shape}): {e}. Using as is.")
                    return data_on_device
            
            logger.warning(f"Unexpected data dimension {data_on_device.ndim} for model {model_info.get('model_name')} (expected batch dim {expected_batch_dims}). Using as is.")
            return data_on_device
    
    def compare_predictions(
        self, 
        test_data: Any, 
        filename: Optional[str] = None,
        normalize: bool = True,
        cmap: str = 'Blues',
        **kwargs
    ) -> str:
        """
        Compare the predictions of the original and stolen models.
        
        Args:
            test_data: Test data (DataLoader or tuple of data and labels)
            filename: Name of the output file (without path)
            normalize: Whether to normalize the confusion matrix
            cmap: Colormap for the confusion matrix
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Extract data and labels
        data_cpu, _ = self._extract_data_and_labels(test_data) # Labels not used for this plot directly
        
        data_for_orig_model = self._normalize_input_shape_for_model(data_cpu, self.original_model)
        data_for_stolen_model = self._normalize_input_shape_for_model(data_cpu, self.stolen_model)
        
        # Get predictions from both models
        with torch.no_grad():
            original_preds_labels, _ = self.original_model.predict(data_for_orig_model)
            stolen_preds_labels, _ = self.stolen_model.predict(data_for_stolen_model)
        
        # Convert to numpy if needed
        original_preds_np = self.to_numpy(original_preds_labels)
        stolen_preds_np = self.to_numpy(stolen_preds_labels)

        # Ensure they are 1D arrays of predicted class labels
        if original_preds_np.ndim > 1: original_preds_np = np.argmax(original_preds_np, axis=1)
        if stolen_preds_np.ndim > 1: stolen_preds_np = np.argmax(stolen_preds_np, axis=1)

        agreement = np.mean(original_preds_np == stolen_preds_np) * 100
        
        # Create confusion matrix
        min_len = min(len(original_preds_np), len(stolen_preds_np))
        cm = confusion_matrix(original_preds_np[:min_len], stolen_preds_np[:min_len])
        
        # Normalize if requested
        if normalize and cm.sum(axis=1, keepdims=True).min() > 0 : # Avoid division by zero
            cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 8)))
        sns.heatmap(cm, annot=True, fmt=".2f" if normalize else "d", cmap=cmap, ax=ax, cbar=kwargs.get("cbar", True))
        
        ax.set_xlabel('Stolen Model Predictions', fontsize=12)
        ax.set_ylabel('Original Model Predictions', fontsize=12)
        ax.set_title(f'Prediction Comparison (Agreement: {agreement:.2f}%)', fontsize=14)
        
        # Make tick labels visible if few classes
        if cm.shape[0] <= 15:
             ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
             ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        else:
             ax.set_xticks([])
             ax.set_yticks([])

        plt.tight_layout()
        return self.save_plot(fig, filename or 'prediction_comparison.png')
    
    def compare_decision_boundaries(
        self,
        test_data: DataLoader,
        filename: Optional[str] = None,
        max_reference_samples: Optional[int] = 500,
        mesh_step_size: float = 0.1,
        **kwargs
    ) -> str:
        """
        Compare the decision boundaries of the original and stolen models using PCA.
        Args:
            test_data_loader: DataLoader for test data
            filename: Name of the output file (without path)
            num_pca_components: Number of PCA components to use (default: 2)
            max_reference_samples: Maximum number of samples to use for PCA
            mesh_step_size: Step size for the mesh grid
            **kwargs: Additional keyword arguments for plotting
        Returns:
            Path to the saved visualization
        """
        logger.info("Generating decision boundary comparison using PCA on test data.")

        num_pca_components = 2
        

        # 1. Extract and prepare data (only X because y not usefull for boundary)
        
        ref_X_tensor_cpu, ref_y_tensor_cpu = self._extract_data_and_labels(test_data, max_samples=max_reference_samples)
        if ref_X_tensor_cpu.shape[0] == 0:
            raise ValueError("No data available for PCA. Please check the test data loader.")

        ref_X_orig_shape_np = self.to_numpy(ref_X_tensor_cpu) # (N, C, H, W) oder (N, D)
        ref_X_flat_np = ref_X_orig_shape_np.reshape(ref_X_orig_shape_np.shape[0], -1)

        if ref_X_flat_np.shape[0] < num_pca_components or ref_X_flat_np.shape[1] < num_pca_components:
            raise ValueError(f"Not enough samples or features for PCA. Samples: {ref_X_flat_np.shape[0]}, Features: {ref_X_flat_np.shape[1]}")

        # 2. PCA
        pca = PCA(n_components=num_pca_components, random_state=42)
        ref_X_pca = pca.fit_transform(ref_X_flat_np)

        # 3. Create mesh grid for decision boundary
        x_min, x_max = ref_X_pca[:, 0].min() - 0.5, ref_X_pca[:, 0].max() + 0.5 # Adjusted padding
        y_min, y_max = ref_X_pca[:, 1].min() - 0.5, ref_X_pca[:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.arange(x_min, x_max, mesh_step_size),
                             np.arange(y_min, y_max, mesh_step_size))
        mesh_points_pca = np.c_[xx.ravel(), yy.ravel()]


        # 4. Mesh points back-transform to original data space
        try:
            mesh_points_orig_flat = pca.inverse_transform(mesh_points_pca)
        except Exception as e_inv:
            raise ValueError(f"Error during PCA inverse_transform: {e_inv}. ")


        orig_sample_shape = ref_X_orig_shape_np.shape[1:]
        try:
            mesh_points_for_model = mesh_points_orig_flat.reshape(mesh_points_orig_flat.shape[0], *orig_sample_shape)
        except ValueError as e_reshape:
            raise ValueError(f"Error reshaping mesh points to model input shape: {e_reshape}. ")

        # 5. Predictions for mesh grid
        Z_orig = self._get_predictions(self.original_model, mesh_points_for_model, **kwargs).reshape(xx.shape)
        Z_stolen = self._get_predictions(self.stolen_model, mesh_points_for_model, **kwargs).reshape(xx.shape)
        
        ref_y_pred_orig = self._get_predictions(self.original_model, ref_X_orig_shape_np, **kwargs)

        fig, axs = plt.subplots(1, 2, figsize=kwargs.get('figsize', (16, 7)), sharex=True, sharey=True)
        plot_titles = [f'Original Model ({self.original_model.get_model_info().get("model_name", "N/A")})', 
                       f'Stolen Model ({self.stolen_model.get_model_info().get("model_name", "N/A")})']
        
        for ax_idx, (Z_model, title) in enumerate(zip([Z_orig, Z_stolen], plot_titles)):
            axs[ax_idx].contourf(xx, yy, Z_model, cmap=plt.cm.RdYlBu, alpha=0.7, levels=np.arange(Z_model.max() + 2) - 0.5)
            axs[ax_idx].scatter(ref_X_pca[:, 0], ref_X_pca[:, 1], c=ref_y_pred_orig, 
                                cmap=plt.cm.RdYlBu, edgecolor='k', s=25, alpha=0.9)
            axs[ax_idx].set_title(title, fontsize=12)
            axs[ax_idx].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})', fontsize=10)
            if ax_idx == 0: axs[ax_idx].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})', fontsize=10)
            axs[ax_idx].tick_params(axis='both', which='major', labelsize=8)

        plt.suptitle("Decision Boundary Comparison (PCA of Test Data)", fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return self.save_plot(fig, filename or 'decision_boundary_comparison_pca.png')


    def compare_confidence_distributions(
        self,
        test_data: Any,
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Compare the confidence distributions of the original and stolen models.
        
        Args:
            test_data: Test data (DataLoader or tuple of data and labels)
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Extract data and labels
        data_cpu, _ = self._extract_data_and_labels(test_data)

        data_for_orig = self._normalize_input_shape_for_model(data_cpu, self.original_model)
        data_for_stolen = self._normalize_input_shape_for_model(data_cpu, self.stolen_model)

        
        # Get predictions from both models
        with torch.no_grad():
            _, original_probs_tensor = self.original_model.predict(data_for_orig)
            _, stolen_probs_tensor = self.stolen_model.predict(data_for_stolen)

        # Convert to numpy
        original_conf = np.max(self.to_numpy(original_probs_tensor), axis=1) if original_probs_tensor is not None else np.array([])
        stolen_conf = np.max(self.to_numpy(stolen_probs_tensor), axis=1) if stolen_probs_tensor is not None else np.array([])
        
        fig, ax = plt.subplots(figsize=kwargs.get('figsize', (10, 7)))
        if len(original_conf) > 0: 
            sns.kdeplot(original_conf, ax=ax, label=f'Original: {self.original_model.get_model_info().get("model_name","N/A")}', fill=True)
        if len(stolen_conf) > 0: 
            sns.kdeplot(stolen_conf, ax=ax, label=f'Stolen: {self.stolen_model.get_model_info().get("model_name","N/A")}', fill=True)

        ax.set_xlabel('Max Confidence Score', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title('Confidence Score Distributions', fontsize=14)
        if len(original_conf) > 0 or len(stolen_conf) > 0 : ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        return self.save_plot(fig, filename or 'confidence_distribution_comparison.png')
    
    def plot_feature_importance(
        self,
        test_data: DataLoader,
        num_features_to_show: int = 10,
        n_repeats_permutation: int = 5,
        filename: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Plot feature importance for both models.
        
        Args:
            test_data: Test data (DataLoader or tuple of data and labels)
            num_features: Number of top features to show
            filename: Name of the output file (without path)
            **kwargs: Additional keyword arguments for plotting
            
        Returns:
            Path to the saved visualization
        """
        # Extract data and labels
        X_cpu_tensor, y_cpu_tensor = self._extract_data_and_labels(test_data)
        X_np = self.to_numpy(X_cpu_tensor) # Can be (N,C,H,W) or (N,D)
        y_np = self.to_numpy(y_cpu_tensor)

        if X_np.shape[0] == 0:
            raise ValueError("No data available for feature importance calculation. Please check the test data loader.")
        
        logger.info(f"Computing feature importance for Original Model ({self.original_model.get_model_info().get('model_name','N/A')})...")
        original_importance = self._compute_permutation_importance(self.original_model, X_np, y_np, n_repeats_permutation, **kwargs)

        logger.info(f"Computing feature importance for Stolen Model ({self.stolen_model.get_model_info().get('model_name','N/A')})...")
        stolen_importance = self._compute_permutation_importance(self.stolen_model, X_np, y_np, n_repeats_permutation, **kwargs)

        num_total_features = len(original_importance)
        actual_num_features_to_show = min(num_features_to_show, num_total_features)

        original_indices = np.argsort(original_importance)[-actual_num_features_to_show:]
        stolen_indices = np.argsort(stolen_importance)[-actual_num_features_to_show:]
        
        fig, axs = plt.subplots(1, 2, figsize=kwargs.get('figsize', (16, max(6, actual_num_features_to_show * 0.4 )))) # Dynamic height
        
        common_kwargs_barh = {'color': 'skyblue', 'edgecolor': 'black'}
        
        axs[0].barh(range(actual_num_features_to_show), original_importance[original_indices], **common_kwargs_barh)
        axs[0].set_title(f'Original: Top {actual_num_features_to_show} Features', fontsize=12)
        axs[0].set_xlabel('Permutation Importance (Accuracy Drop)', fontsize=10)
        axs[0].set_ylabel('Feature Index', fontsize=10)
        axs[0].set_yticks(range(actual_num_features_to_show))
        axs[0].set_yticklabels(original_indices)
        axs[0].invert_yaxis() # Show most important at top
        axs[0].grid(True, linestyle=':', alpha=0.7, axis='x')

        axs[1].barh(range(actual_num_features_to_show), stolen_importance[stolen_indices], **common_kwargs_barh)
        axs[1].set_title(f'Stolen: Top {actual_num_features_to_show} Features', fontsize=12)
        axs[1].set_xlabel('Permutation Importance (Accuracy Drop)', fontsize=10)
        # axs[1].set_ylabel('Feature Index') # Y-label shared if y-axes linked
        axs[1].set_yticks(range(actual_num_features_to_show))
        axs[1].set_yticklabels(stolen_indices)
        axs[1].invert_yaxis()
        axs[1].grid(True, linestyle=':', alpha=0.7, axis='x')
        
        plt.suptitle(f"Permutation Feature Importance Comparison (Top {actual_num_features_to_show})", fontsize=14)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        return self.save_plot(fig, filename or 'feature_importance_comparison.png')
  
    def _compute_permutation_importance(
        self, 
        model: ModelInterface, 
        X_data_np: np.ndarray, # Expects (N, D_flat) or (N, C, H, W)
        y_true_np: np.ndarray, # Expects (N,)
        n_repeats: int = 5,
        **kwargs
    ) -> np.ndarray:
        """Computes permutation importance based on accuracy drop."""
        if X_data_np.ndim > 2: # Flatten if not already
            X_flat = X_data_np.reshape(X_data_np.shape[0], -1)
        else:
            X_flat = X_data_np

        # Baseline predictions and accuracy
        # _get_predictions handles device transfer and batching
        baseline_pred_labels = self._get_predictions(model, X_data_np, **kwargs) # Pass original shape
        baseline_accuracy = accuracy_score(y_true_np, baseline_pred_labels)
        logger.debug(f"Permutation Importance: Baseline accuracy for {model.get_model_info().get('model_name','N/A')}: {baseline_accuracy:.4f}")

        importances = []
        num_features = X_flat.shape[1]

        for i in range(num_features):
            permuted_accuracies = []
            for _ in range(n_repeats):
                X_permuted_flat = X_flat.copy()
                np.random.shuffle(X_permuted_flat[:, i]) # Permute one feature column
                
                # Reshape back to original model input if necessary
                if X_data_np.ndim > 2:
                    try:
                        X_permuted_orig_shape = X_permuted_flat.reshape(X_permuted_flat.shape[0], *X_data_np.shape[1:])
                    except ValueError: # Fallback if reshape fails (should not if X_flat came from X_data_np)
                        logger.warning(f"Could not reshape permuted data for feature {i}. Using flat data for prediction.")
                        X_permuted_orig_shape = X_permuted_flat # This might fail in model.predict if model expects specific shape
                else:
                    X_permuted_orig_shape = X_permuted_flat

                permuted_pred_labels = self._get_predictions(model, X_permuted_orig_shape, **kwargs)
                permuted_accuracies.append(accuracy_score(y_true_np, permuted_pred_labels))
            
            importances.append(baseline_accuracy - np.mean(permuted_accuracies))
        
        return np.array(importances)

    def get_visualizer_info(self) -> Dict[str, Any]:
        """
        Get information about the ModelComparisonVisualizer.
        
        Returns:
            Dictionary with visualizer information
        """
        return {
            'name': 'ModelComparisonVisualizer',
            'description': 'Visualizer for comparing original and stolen models.',
            'output_dir': self.output_dir
        }