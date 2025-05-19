# Defense Mechanisms Documentation

This document outlines the defense mechanisms implemented within the framework to protect machine learning models against model stealing attacks. These defenses are designed to be integrated into the query pipeline and evaluated for their effectiveness.

## Architecture and Design Philosophy

Defense mechanisms in this framework adhere to a common structure:

1.  **`DefenseInterface` (`defenses.interfaces.defense_interface`):** An abstract base class defining the contract for all defense implementations. Key methods include `monitor_query()` to inspect individual queries, `get_detection_state()` to report if an attack is currently flagged, and `get_stats()` for performance metrics.
2.  **`BaseDefense` (`defenses.base_defense`):** Provides common functionalities for defense mechanisms, such as:
    *   Managing a `ResourceManager` for device handling.
    *   Tracking total queries and queries that trigger a detection.
    *   Calculating and storing detection performance statistics (True Positives, False Positives, True Negatives, False Negatives).
    *   Optionally storing a history of monitored queries and their features.
3.  **Specific Defense Implementations:** Concrete defense strategies inherit from `BaseDefense` and implement their unique detection logic, primarily within the `_detect_attack()` method, which is called by `monitor_query()`.
4.  **Factory and Registry (`DefenseFactory`, `defense_registry`):** Defense mechanisms can be instantiated via `DefenseFactory` (`core.factory.DefenseFactory`) using configurations from YAML files, looking up types from the `defense_registry`.
5.  **Integration with `DefendedModel`:** A defense is typically wrapped around a target model using the `DefendedModel` class (`models.defended_model.DefendedModel`). This wrapper intercepts prediction requests, passes them to the defense for monitoring, and then (by default) returns the target model's original prediction. Future enhancements could allow defenses to actively modify or block responses.
6.  **Evaluation in `ExperimentRunner`:** The `ExperimentRunner` manages the lifecycle of the defense, and its effectiveness is implicitly measured by how it impacts the success of model stealing attacks and its own detection metrics (TP, FP, etc.), which are collected during experiment phases.

## Implemented Defense Mechanisms

### 1. PRADA Defense (`defenses.prada_defense.PradaDefense`)

**Purpose:** An implementation of the PRADA (Protecting Against DNN Model Stealing Attacks) detection algorithm as described by Juuti et al. (2019). It operates globally, monitoring all queries to the target model.

**Detection Principle:**
PRADA detects model stealing attacks by analyzing the statistical distribution of minimum distances (`d_min`) between queries that are predicted as the same class by the target model.
*   For each incoming query `x` predicted as class `c`, `d_min(x, G_c)` is calculated as the minimum distance from `x` to all previously observed queries `x'` also predicted as class `c` and stored in a set `G_c`.
*   The defense maintains a global list `D` of these `d_min` values (typically only `d_min > 0`).
*   Periodically, or when `D` is sufficiently large, outliers are filtered from `D` to get `D'`.
*   A Shapiro-Wilk test is performed on `D'` to test for normality. If the W-statistic falls below a configured threshold `δ` (delta), it indicates that the `d_min` distribution is likely non-normal, suggesting an attack is in progress.

**Key Internal Mechanisms:**
*   **`global_Gc`:** A dictionary storing lists of (flattened, CPU NumPy array) query samples for each predicted class `c`. Subject to `max_samples_per_class_Gc`.
*   **`global_DGc`:** A dictionary storing lists of `d_min` values observed for each class `c`.
*   **`global_Tc`:** A dynamically updated threshold for each class `c`. A new query `x` predicted as `c` with `d_min(x, G_c) > T_c` is considered "novel enough" to be added to `G_c` and its `d_min` to `DG_c`, triggering an update of `T_c`. `T_c` is typically `max(current_T_c, mean(DG_c) - std(DG_c))`.
*   **`global_D`:** A deque (optionally size-limited by `history_D_size`) storing all `d_min > 0` values collected across all classes.
*   **Shapiro-Wilk Test:** Applied to a filtered version of `global_D` (`D'`) once `len(global_D)` exceeds `min_set_size_for_d_prime`.

**Usage and Configuration (in YAML):**
The `PradaDefense` is enabled and configured within the `defense_params` section of an experiment's YAML file.

```yaml
# In your experiment_config.yaml
defense_params:
  enabled: true
  defense_type: "prada_defense"  # Registered name
  module: "defenses.prada_defense"
  class_name: "PradaDefense"
  args:
    detection_threshold_delta: 0.90 # δ: Shapiro-Wilk W-statistic threshold (lower = more sensitive)
    min_set_size_for_d_prime: 100 # Min samples in D' for Shapiro-Wilk test
    max_samples_per_class_Gc: 1000 # Max samples to store per class in Gc
    distance_metric: 'euclidean'   # Metric for d_min ('cosine', 'cityblock', etc.)
    outlier_std_factor_D: 3.0      # For filtering D to D'
    history_D_size: 5000           # Max size of the global_D deque (d_min history)
    store_history: false           # For BaseDefense: whether to store detailed query info
    # max_history_size: 1000       # For BaseDefense: if store_history is true
```

**Key Constructor Parameters (`args` for `PradaDefense`):**
*   `detection_threshold_delta` (float): The threshold `δ` for the Shapiro-Wilk W-statistic. If `W < δ`, an attack is flagged. Default: `0.9`.
*   `min_set_size_for_d_prime` (int): Minimum number of `d_min` values required in the filtered set `D'` before applying the Shapiro-Wilk test. Default: `100` (must be `>= 3`).
*   `max_samples_per_class_Gc` (Optional[int]): Maximum number of query samples to store in `G_c` for each class. If `None`, stores all. Helps manage memory/computation. Default: `1000`.
*   `distance_metric` (str): The distance metric used by `scipy.spatial.distance.cdist` to calculate `d_min`. Default: `'euclidean'`.
*   `outlier_std_factor_D` (float): When filtering the global set of `d_min` values `D` into `D'`, values outside `mean(D) ± outlier_std_factor_D * std(D)` are considered outliers and removed. Default: `3.0`.
*   `history_D_size` (Optional[int]): The maximum number of `d_min` values to store in the `global_D` deque. If `None`, the deque is unbounded. Default: `5000`.
*   `device` (Optional[str]): Passed to `BaseDefense` for its `ResourceManager`.
*   `defense_name` (str): A custom name for this defense instance. Default: `"PRADA_Defense"`.

**How it's used by `ExperimentRunner`:**
1.  If `defense_params.enabled` is `true`, `DefenseFactory` creates an instance of `PradaDefense`.
2.  This instance is wrapped around the `target_model` using `DefendedModel`.
3.  All queries made to the `DefendedModel` (e.g., during an `AttackPhase` or `BenignSimulationPhase`) will pass through `PradaDefense.monitor_query()`.
4.  `monitor_query()` calls the internal `_detect_attack()` which updates PRADA's state and determines if an attack is detected.
5.  The `defense_metrics` (including TP, FP, TN, FN, and PRADA-specific stats from `get_stats()`) are collected at the end of relevant phases and stored in the experiment results.
6.  `DetectionVisualizer` can then use these metrics, particularly the `prada_collected_d_values_global_D` (or a phase-specific version), to plot distributions (e.g., with `plot_l2_distance_distributions`).

### *(Placeholder for Future Defenses)*
*   *FDINet (Frequency-based Detection of Intellectual Property Infringement for Deep Neural Networks)*
*   *SAME (Stealing Attack and Mitigation Engine)*
*   *Other custom or literature-based defense mechanisms.*

## Extending with New Defenses

To add a new defense mechanism:
1.  **Create a New Class:** Inherit from `BaseDefense` (in `defenses.base_defense.py`).
2.  **Implement `_detect_attack(self, input_data: torch.Tensor, predicted_class: int, features: Optional[Dict[str, Any]]) -> bool`:**
    *   This method contains the core logic of your defense.
    *   It receives the query's input data (on the defense's device) and the model's prediction for it.
    *   It should update any internal state of the defense.
    *   It must return `True` if, after processing this query, the defense considers an attack to be active/detected, and `False` otherwise. This returned boolean will be used by `BaseDefense.monitor_query` to update TP/FP/TN/FN counts.
3.  **Implement `get_query_features(...)` (Optional but Recommended):** If your defense extracts specific features from queries that might be useful for analysis or other components (like a DRL agent), implement this method.
4.  **Override `get_stats()` and `reset()`** as needed to include/reset defense-specific state.
5.  **Register the Defense:** Use the `@defense_registry.register("your_defense_type")` decorator above your class definition.
6.  **Update YAML Configuration:** Add a new entry in your experiment configuration file under `defense_params` to use your new defense, specifying its `defense_type` (the registered name) and any specific `args` it requires.
