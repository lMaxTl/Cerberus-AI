# Visualization Components Documentation

The framework includes a dedicated suite of visualization tools to help analyze and understand the processes and outcomes of model stealing attacks and defenses. These components are designed with modularity and ease of use in mind, leveraging a common base and factory pattern for consistency.

## Architecture and Design Philosophy

The visualization capabilities have been structured to address common needs in model stealing research, building upon lessons learned from previous iterations. The core design principles include:

1.  **Unified Interface (`BaseVisualizer`):** All visualizers inherit from a common base class (`visualization.interfaces.base_visualizer.BaseVisualizer`), ensuring consistent methods for saving plots (`save_plot`, `save_animation`) and handling data (`to_numpy`, `_extract_data_and_labels`).
2.  **Specialized Visualizers:** Dedicated classes for different aspects of the experimental results:
    *   `ModelComparisonVisualizer`: For comparing target and stolen models.
    *   `DetectionVisualizer`: For visualizing the performance and behavior of defense mechanisms.
    *   `AttackVisualizer`: For inspecting the attack process, query patterns, and generated adversarial examples.
3.  **Factory and Registry (`VisualizerFactory`, `visualizer_registry`):** Visualizer instances are typically created by the `ExperimentRunner` using a `VisualizerFactory` (`visualization.visualizer_factory.VisualizerFactory`), which can look up registered visualizer types. This allows for easy configuration and potential extension with custom visualizers.
4.  **Configurability:** Plot appearance and behavior can be influenced via arguments passed during visualizer creation (through YAML configuration) or directly to plot methods. The `BaseVisualizer` handles common plot styling.
5.  **Integration with `ExperimentRunner`:** Visualizations are typically generated as a final step in the `ExperimentRunner`'s workflow, using the collected data and component instances from the experiment.

## Available Visualizers and Key Functions

### 1. Model Comparison Visualizer (`visualization.model_comparison_visualizer.ModelComparisonVisualizer`)

**Purpose:** To compare a target (original) model against a model stolen via an attack.

**Key Visualization Methods:**

*   **`compare_predictions(original_model, stolen_model, test_data, ...)`:**
    *   Generates and plots a confusion matrix comparing the class predictions of the original model versus the stolen model on a given test dataset.
    *   Calculates and displays the prediction agreement rate.
*   **`compare_decision_boundaries(original_model, stolen_model, test_data_loader, ...)`:**
    *   Visualizes and compares the decision boundaries of the two models.
    *   For high-dimensional data (like images), it uses PCA to project a subset of the test data into a 2D space. It then creates a mesh grid in this PCA space, inverse-transforms these mesh points back to the original data space, gets predictions from both models, and plots the resulting decision contours in the 2D PCA space.
*   **`compare_confidence_distributions(original_model, stolen_model, test_data, ...)`:**
    *   Plots and compares the distribution of maximum confidence scores for predictions made by the original and stolen models on a test dataset. Useful for understanding if one model is consistently more or less confident.
*   **`plot_feature_importance(original_model, stolen_model, test_data, ...)`:**
    *   Visualizes and compares the feature importances for both models using permutation importance. It shows which input features have the most significant impact on the models' predictions by measuring the drop in accuracy when a feature is permuted.

**Usage (Conceptual, typically invoked by `ExperimentRunner`):**
```python
from visualization.visualizer_factory import VisualizerFactory
# Assuming original_model, stolen_model_instance, test_loader, and viz_dir are defined

# Configuration (similar to what ExperimentRunner would derive from YAML)
viz_config = {
    'output_dir': viz_dir,
    'args': { 
      'stolen_model': stolen_model_instance,
      'original_model': original_model,
      /* plot-specific styling args if any */ 
    }

}

model_comp_viz = VisualizerFactory.create_visualizer(
    visualizer_type='model_comparison_visualizer',
    config=viz_config,
)

# Example call from ExperimentRunner:
model_comp_viz.compare_predictions(
    test_data=test_loader,
    filename="custom_prediction_comparison.png"
)
```

### 2. Detection Visualizer (`visualization.detection_visualizer.DetectionVisualizer`)

**Purpose:** To visualize and evaluate the performance of model stealing attack detection mechanisms.

**Key Visualization Methods:**

*   **`plot_detection_roc(y_true, y_scores, detection_name, ...)`:**
    *   Creates and plots a Receiver Operating Characteristic (ROC) curve and calculates the Area Under the Curve (AUC) for a set of true labels and detection scores.
*   **`plot_precision_recall(y_true, y_scores, detection_name, ...)`:**
    *   Generates a Precision-Recall curve and calculates its AUC.
*   **`plot_detection_threshold_analysis(y_true, y_scores, detection_name, ...)`:**
    *   Analyzes how detection accuracy, True Positive Rate (TPR), and False Positive Rate (FPR) vary with different detection score thresholds.
*   **`plot_query_patterns(normal_queries, attack_queries, detection_name, ...)`:**
    *   Visualizes the patterns of benign (normal) versus attack queries in a 2D space using t-SNE for dimensionality reduction. Helps to see if query features are separable.
*   **`plot_l2_distance_distributions(data_groups, plot_title, ...)`:**
    *   Creates a grid (typically 2x2) of histograms showing distributions of values, often used for `d_min` values from PRADA defense collected during different experiment phases (e.g., initial benign, attack, post-attack benign).
*   **`plot_detection_over_time(detection_scores, attack_points, detection_name, ...)`:**
    *   Visualizes how a detection score evolves over a sequence of queries, highlighting points where attacks are known to occur.
*   **`compare_detection_methods(y_true, scores_dict, ...)`:**
    *   Compares the ROC curves and AUCs of multiple detection methods on the same set of labeled queries.

**Usage (Conceptual):**
```python
from visualization.visualizer_factory import VisualizerFactory
# Assuming defense_instance, y_true_labels, y_prediction_scores, 
# d_min_data_groups, and viz_dir are available from experiment results.

viz_config = {'output_dir': viz_dir, 'args': {}}
detection_viz = VisualizerFactory.create_visualizer('detection_visualizer', viz_config)

# Example call from ExperimentRunner:
# This data would be collected by ExperimentRunner from the defense_metrics of various phases.
detection_viz.plot_l2_distance_distributions(
     data_groups=d_min_data_groups_for_plot, # List of (np.array_of_d_mins, label_string)
     plot_title="PRADA D_min Distributions"
)
```

### 3. Attack Visualizer (`visualization.attack_visualizer.AttackVisualizer`)

**Purpose:** To visualize the process and results of a model stealing attack.

**Key Visualization Methods:**

*   **`plot_query_distribution(attack, data_name, ...)`:**
    *   Visualizes the distribution of queries made by the attack.
    *   For image datasets like MNIST, it can plot a sample of the queried (often adversarial) images along with the stolen model's predictions for them.
    *   For other data types, it can plot a PCA projection of the queried samples.
*   **`plot_decision_boundary_with_queries(model, attack, test_loader, data_name, benign_queries_tensor, ...)`:**
    *   Visualizes the decision boundary of a given `model` (typically the target or stolen model).
    *   Overlays the queries made by the `attack` and optionally queries from benign users (`benign_queries_tensor`) onto this boundary plot.
    *   Uses PCA for dimensionality reduction if the data is high-dimensional.
*   **`plot_umap_projection(model, attack, test_loader, data_name, benign_queries_tensor, ...)`:**
    *   Creates a 2D UMAP projection of reference data points (from `test_loader`), attack queries, and optionally benign queries.
    *   Points are typically colored by the `model`'s predicted class, helping to visualize how different types of queries fall into the model's decision regions.
*   **`plot_umap_projection_animated(model, attack, test_loader, data_name, benign_queries_tensor, ...)`:**
    *   Similar to `plot_umap_projection`, but generates an animated GIF showing the attack queries appearing sequentially in the UMAP space. This can help visualize the progression or strategy of an adaptive attack.

**Usage (Conceptual):**
```python
from visualization.visualizer_factory import VisualizerFactory
# Assuming attack_instance, target_model, test_loader, 
# collected_benign_queries (Tensor), dataset_name_str, and viz_dir are available.

viz_config = {'output_dir': viz_dir, 'args': {'max_plot_queries_umap': 250}}
attack_viz = VisualizerFactory.create_visualizer('attack_visualizer', viz_config)

# Example call from ExperimentRunner:
attack_viz.plot_umap_projection_animated(
    model=target_model,
    attack=attack_instance,
    test_loader=test_loader,
    data_name=dataset_name_str,
    benign_queries_tensor=collected_benign_queries,
    max_plot_queries_animation=150 
)
```

## Configuration in Experiments

Visualization is typically enabled and configured within the main experiment YAML file under the `visualization` section:

```yaml
# In your experiment_config.yaml
# ... other sections ...

visualization:
  enabled: true  # Master switch for all visualizations
  
  attack_visualizer:
    type: "attack_visualizer" # Must match a registered visualizer name
    args: # Arguments passed to the visualizer's plot methods or __init__ via kwargs
      max_plot_queries_umap: 500
      max_plot_benign_queries_umap: 500
      umap_gif_frame_interval: 100 
      # ... other specific args for AttackVisualizer plots
      
  model_comparison_visualizer:
    type: "model_comparison_visualizer"
    args:
      # e.g., figsize: for specific plots if visualizer supports it
      
  detection_visualizer:
    type: "detection_visualizer"
    args:
      l2_dist_plot_title: "Custom D_min Distribution Title"

# ...
```
The `ExperimentRunner` will use this configuration to instantiate the appropriate visualizers via `VisualizerFactory` and call their respective plotting methods with the data collected during the experiment phases. All generated plots are saved to the `visualizations/` subdirectory of the experiment's output directory.

