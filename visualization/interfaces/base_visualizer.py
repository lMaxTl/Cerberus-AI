"""
Base visualizer interface module.

This module provides the base interface for all visualizers in the framework.
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import scienceplots
from matplotlib.patches import Rectangle


from core.registry import visualizer_registry
from models.interfaces.model_interface import ModelInterface

logger = logging.getLogger(__name__)

class BaseVisualizer(ABC):
    """
    Base class for all visualizers.
    
    This abstract class defines the common interface and functionality
    for all visualizers in the framework.
    """
    
    def __init__(self, output_dir: str = './visualizations', **kwargs):
        """
        Initialize the base visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
            **kwargs: Additional keyword arguments for specific implementations
        """
        self.output_dir = output_dir
        self.style_config = kwargs.get('style_config', {})
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Set up default plot style
        self._setup_plot_style()
        
        logger.info(f"Initialized {self.__class__.__name__} with output directory: {output_dir}")
    
    def _setup_plot_style(self):
        """
        Set up the default plot style.
        
        This method can be overridden by subclasses to customize the plot style.
        """
        # Plot style configuration
        plt.rcParams.update({
            "axes.grid": True,
            "grid.linestyle": ":",
            "grid.alpha": 0.7,
            "font.family": "Computer Modern",
            "font.size": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "figure.dpi": 300,
        })

        plt.style.use(["science", "ieee", 'no-latex'])
        
        logger.debug("Plot style configured")
    
    def save_plot(self, fig: plt.Figure, filename: str, subdir: Optional[str] = None) -> str:
        """
        Save a plot to the output directory.
        
        Args:
            fig: Matplotlib figure to save
            filename: Name of the file (without path)
            subdir: Optional subdirectory within the output directory
            
        Returns:
            Path to the saved file
        """
        # Create subdirectory if specified
        if subdir:
            save_dir = os.path.join(self.output_dir, subdir)
            os.makedirs(save_dir, exist_ok=True)
        else:
            save_dir = self.output_dir
        
        # Ensure filename has an extension
        if not any(filename.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.pdf', '.svg']):
            filename += '.png'
        
        # Full path to save the file
        save_path = os.path.join(save_dir, filename)
        
        # Save the figure
        fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"Saved plot to {save_path}")
        return save_path
    
    def save_animation(
        self, 
        anim: animation.FuncAnimation, 
        filename: str, 
        subdir: Optional[str] = None,
        writer_name: str = 'pillow', 
        fps: int = 10,
        **writer_kwargs 
    ) -> str:
        """
        Save an animation to the output directory.

        Args:
            anim: Matplotlib FuncAnimation object to save.
            filename: Name of the file (e.g., 'animation.gif').
            subdir: Optional subdirectory within the output directory.
            writer_name: Name of the animation writer to use (e.g., 'pillow', 'ffmpeg').
            fps: Frames per second for the animation.
            **writer_kwargs: Additional keyword arguments for the animation writer.

        Returns:
            Path to the saved file.
        """
        if subdir:
            save_dir = os.path.join(self.output_dir, subdir)
            os.makedirs(save_dir, exist_ok=True)
        else:
            save_dir = self.output_dir


        if writer_name == 'pillow' and not filename.lower().endswith('.gif'):
            if '.' in filename: 
                base, _ = os.path.splitext(filename)
                filename = base + ".gif"
            else: 
                filename += '.gif'
            logger.info(f"Pillow writer selected, ensuring .gif extension: {filename}")


        save_path = os.path.join(save_dir, filename)

        try:
            # Extract dpi from writer_kwargs to prevent passing it to Writer constructors
            dpi = writer_kwargs.pop('dpi', None)

            if writer_name == 'pillow':
                writer = animation.PillowWriter(fps=fps, **writer_kwargs)
            elif writer_name == 'ffmpeg':
                if animation.FFMpegWriter.isAvailable():
                    writer = animation.FFMpegWriter(fps=fps, metadata=dict(artist='Framework'), bitrate=1800, **writer_kwargs)
                else:
                    logger.error("FFMpegWriter not available. Install FFmpeg and ensure it is in the PATH.")
                    raise RuntimeError("FFMpegWriter not available.")
            # Here, additional writers could be added
            else:
                logger.warning(f"Unknown animation writer: {writer_name}. Trying default writer.")
                writer = None # Lets anim.save() choose the default writer (often Pillow if available)

            anim.save(save_path, writer=writer, dpi=dpi)
            logger.info(f"Animation successfully saved to: {save_path}")
        except Exception as e:
            logger.error(f"Error saving animation to {save_path}: {e}", exc_info=True)
            # Here, one could raise an error or return the path of an error image
            raise IOError(f"Could not save animation: {e}") from e

        # Important: Close the figure from which the animation was created to free up memory.
        # The animation itself references the figure. plt.close(anim._fig) is safe.
        if hasattr(anim, '_fig') and anim._fig is not None:
            plt.close(anim._fig)
        else:
            logger.warning("Could not automatically close the figure of the animation.")

        return save_path

    @staticmethod
    def to_numpy(data: Union[np.ndarray, torch.Tensor, List]) -> np.ndarray:
        """
        Convert data to numpy array.
        
        Args:
            data: Data to convert (numpy array, torch tensor, or list)
            
        Returns:
            Data as numpy array
        """
        if isinstance(data, np.ndarray):
            return data
        elif isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        elif isinstance(data, list):
            if all(isinstance(item, torch.Tensor) for item in data):
                return torch.stack(data).detach().cpu().numpy()
            else:
                return np.array(data)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")
        
    def _extract_data_and_labels(self, data_source: Any, max_samples: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts data and labels from various source types (DataLoader or tuple).
        Ensures output are torch tensors on CPU. Optionally limits number of samples.

        Args:
            data_source: Test data (DataLoader or tuple of (data_tensor, labels_tensor)).
            max_samples (Optional[int]): Maximum number of samples to extract. If None, all samples are extracted.

        Returns:
            Tuple of (data_tensor_cpu, labels_tensor_cpu).
        """
        data_list, label_list = [], []
        collected_count = 0

        if isinstance(data_source, tuple) and len(data_source) == 2:
            data, labels = data_source
            if not isinstance(data, torch.Tensor) or not isinstance(labels, torch.Tensor):
                raise TypeError("If data_source is a tuple, it must contain two torch.Tensors.")
            
            if max_samples is not None and data.shape[0] > max_samples:
                data = data[:max_samples]
                labels = labels[:max_samples]
            return data.cpu(), labels.cpu()

        elif isinstance(data_source, DataLoader):
            for batch_data, batch_labels in data_source:
                num_to_take_from_batch = batch_data.shape[0]
                if max_samples is not None:
                    remaining_needed = max_samples - collected_count
                    if remaining_needed <= 0: break
                    num_to_take_from_batch = min(batch_data.shape[0], remaining_needed)
                
                data_list.append(batch_data[:num_to_take_from_batch])
                label_list.append(batch_labels[:num_to_take_from_batch])
                collected_count += num_to_take_from_batch
            
            if not data_list:
                # Return empty tensors with expected number of dimensions if no data
                # This requires knowing the shape, which is tricky here.
                # For now, raise error or return truly empty tensors.
                logger.warning("DataLoader provided no data or no samples selected.")
                return torch.empty((0)), torch.empty((0)) 
            return torch.cat(data_list).cpu(), torch.cat(label_list).cpu()
        else:
            raise TypeError("data_source must be a tuple of (data, labels) or a DataLoader.")
        
    def _get_predictions(self, model: ModelInterface, data_np_batch: np.ndarray) -> np.ndarray:
        """Gets model predictions for a batch of numpy data, returning numpy array of class labels on CPU."""
        num_samples = data_np_batch.shape[0]
        if num_samples == 0: return np.array([], dtype=int)

        device = getattr(model, 'device', torch.device('cpu'))
        try:
            data_tensor = torch.from_numpy(data_np_batch).float().to(device)
        except Exception as e:
            raise ValueError(f"Error converting data to tensor: {e}. Data shape: {data_np_batch.shape}")

        if hasattr(model, 'model') and isinstance(model.model, torch.nn.Module): 
            model.model.eval()
        
        all_preds_np_list = []
        batch_size_pred = 256 
        
        with torch.no_grad():
            for i in range(0, num_samples, batch_size_pred):
                batch_tensor = data_tensor[i:i+batch_size_pred]
                try:
                    preds_batch_tensor, _ = model.predict(batch_tensor) 
                    all_preds_np_list.append(self.to_numpy(preds_batch_tensor))
                except Exception as e_pred:
                    logger.error(f"Error during model.predict for batch {i//batch_size_pred}: {e_pred}. Batch shape: {batch_tensor.shape}")
                    all_preds_np_list.append(np.array([-1] * batch_tensor.shape[0], dtype=int)) 

        if not all_preds_np_list: return np.array([-1] * num_samples, dtype=int)
        
        try: 
            all_preds_np = np.concatenate(all_preds_np_list, axis=0)
        except ValueError: 
            raise ValueError(f"Error concatenating predictions. Shapes: {[p.shape for p in all_preds_np_list]}")


        return all_preds_np.astype(int)
    
    @abstractmethod
    def get_visualizer_info(self) -> Dict[str, Any]:
        """
        Get information about the visualizer.
        
        Returns:
            Dictionary with visualizer information
        """
        pass
