# Cerberus AI: A Framework for Reproducible Model Stealing Research

![Framework Logo](docs/logo.jpg)

## Overview

The systematic investigation of model stealing attack and defense scenarios reveals a central challenge in current research: the lack of standardized open-source tools, which leads to a lack of comparability and reproducibility of experiments. To close this research gap, the modular and extensible open-source framework **Cerberus AI** was developed.

The design of Cerberus AI pursues three main goals:

1.  **Reproducibility:** Experiments are defined via declarative YAML configuration files so that they can be replicated exactly by other researchers.
2.  **Extensibility:** The framework enables researchers to integrate new attacks, defenses, or models with minimal effort so that they can be directly compared with existing approaches.
3.  **Realism:** The architecture supports the simulation of complex, multi-phase, and distributed attack scenarios that are more realistic than previous work.

## Architecture

The basic workflow of the framework is designed for maximum flexibility and reproducibility. Each experiment is defined in a single YAML configuration file, which serves as a central blueprint. The `ExperimentRunner` orchestrates the process: it initializes a `DataHandler`, the `Target Model`, and any `Defense` mechanisms. The model is wrapped in a `DefendedModel` object, creating a protected environment that the `Attack` component interacts with. The `ExperimentRunner` then executes the configured phases (e.g., `AttackPhase`, `BenignSimulationPhase`). Finally, results are passed to the `Visualization` and `Export` modules.

![Architecture Diagram](docs/architecture_diagram.png)

## Core Principles for Decoupling and Extensibility

To achieve a modular architecture where components can be flexibly exchanged at runtime, the framework relies on three central mechanisms:

1.  **Interfaces and Base Classes:** Abstract base classes (`BaseAttack`, `BaseModel`, etc.) define a consistent "contract" for all components. This ensures that the `ExperimentRunner` can handle any component uniformly, promoting code reuse and a predictable API.
2.  **Factory Design Pattern:** Components are dynamically instantiated via factories (`core/factory.py`) based on the YAML configuration. This dependency injection approach is crucial for flexibility, allowing attacks, models, or defenses to be swapped easily without changing the core code.
3.  **Dynamic Registration System:** A registry system (`core/registry.py`) with decorators allows new components to be made available to the factories automatically. By adding a decorator like `@attack_registry.register("my_new_attack")` to a new class, it becomes immediately usable in configuration files, making the framework highly extensible.

## Directory Structure

```
model_stealing_detection_framework/
├── attacks/                  # Attack components
│   ├── __init__.py
│   ├── interfaces/
│   │   └── attack_interface.py
│   ├── blackbox/
│   │   |── papernot_attack.py
│   │   ├── tramer_linesearch_attack.py
│   │   └── prada_attack.py
│   ├── whitebox/
│   │   └── jacobian_based_attack.py
│   ├── utils/
│   │   ├── active_learning.py
│   │   ├── adversarial_augmentation.py
│   │   ├── non_targeted_mifgsm.py
│   │   ├── targeted_mifgsm.py
│   │   |── targeted_fgsm.py
│   │   |── non_targeted_fgsm.py
│   │   |── targeted_ifgsm.py
│   │   |── non_targeted_ifgsm.py
│   │   └── papernot_saliency_map.py
│   ├── base_attack.py        # Base class for attacks
├── core/                     # Core components
│   ├── __init__.py
│   ├── factory.py            # Factory classes for DI
│   ├── registry.py           # Component registration
│   ├── config_validator.py   # Configuration validation
│   ├── resource_manager.py   # GPU/memory management
│   └── validation.py         # Validation utilities
├── data/                     # Data handling components
│   ├── __init__.py
│   ├── *place_for_data/*
│   ├── interfaces/
│   │   └── data_interface.py
│   ├── base_dataset.py       # Base class for datasets
│   ├── mnist_dataset.py
│   └── ereno_dataset.py
├── models/                   # Model components
│   ├── __init__.py
│   ├── interfaces/
│   │   └── model_interface.py
│   ├── base_model.py         # Base class for models
│   ├── mnist_model.py
│   ├── ereno_model.py
│   └── defended_model.py     # Wrapper for models with defenses
├── defenses/                 # Defense components
│   ├── __init__.py
│   ├── interfaces/
│   │   └── defense_interface.py
│   ├── base_defense.py       # Base class for defenses
│   ├── cluster_defense.py
│   ├── cluster_group_defense.py
│   ├── cnn_rf_defense.py
│   ├── entropy_defense.py
│   ├── fdinet_defense.py
│   ├── prada_client_defense.py
│   ├── prada_defense.py
│   ├── tensor_defense.py
│   └── tensor_with_feature_defense.py
├── distributed/              # Components for distributed attacks
│   ├── __init__.py
│   ├── interfaces/
│   │   └── coordination_interface.py
│   ├── base_coordinator.py   # Base for coordination strategies
│   ├── distributed_attack_manager.py
│   └── round_robin.py
├── examples/                  # Example YAML configuration files
├── experiment/               # Experiment orchestration
│   ├── __init__.py
│   └── experiment_runner.py  # Main experiment orchestrator
├── simulators/               # User simulators
│   ├── __init__.py
│   └── benign_user.py
├── utils/                    # Utility functions and classes
│   ├── __init__.py
│   ├── export_utils.py
│   ├── fdinet_integration.py
│   ├── logging_utils.py
│   └── tabular_patching.py
├── visualization/            # Visualization components
│   ├── __init__.py
│   ├── interfaces/
│   │   └── base_visualizer.py
│   ├── visualizer_factory.py
│   ├── attack_visualizer.py
│   ├── detection_visualizer.py
│   ├── model_comparison_visualizer.py
│   └── prada_detection_visualizer.py
├── tests/                    # Tests and validation scripts
│   ├── __init__.py
│   ├── utils/
│   │   └── dummy_model.py
│   ├── debug_model_comparison.py
│   ├── debug_visualization.py
│   ├── integration_test.py
│   ├── test_export_utils.py
│   ├── validate_attacks.py
│   ├── validate_models_datasets.py
│   └── validate_visualization.py
├── main.py                   # Main entry point for running experiments
└── README.md
```

## Advanced Experimentation Capabilities

*   **Phase-Based Experiments:** The `ExperimentRunner` uses a phase system (e.g., `AttackPhase`, `BenignSimulationPhase`) defined in the config file. This allows for complex scenarios, such as simulating benign traffic before, during, and after an attack to evaluate a defense's behavior over time.
*   **Distributed Attack Simulation:** The `DistributedAttackManager` can simulate attacks from a large number of clients (`num_clients`). It uses coordination strategies (e.g., `round_robin`) to manage queries, enabling research into the scalability of attacks and defenses against decentralized threats.
*   **Mixed Traffic Simulation:** By combining the `AttackPhase` with the `BenignSimulationPhase` (which uses the `BenignUser` simulator), the framework can test the robustness of defenses under realistic conditions with a mix of malicious and legitimate queries.

## Integrated Analysis and Result Export

Standardized evaluation is integrated directly into the experimental workflow.

*   **Visualization Module:** Activated via the `visualization` block in the config, this module automatically generates plots and graphs. A `VisualizerFactory` instantiates specific visualizers (`AttackVisualizer`, `ModelComparisonVisualizer`, `DetectionVisualizer`) to analyze attack progression, compare stolen and target models, or evaluate defense performance (e.g., ROC curves).
*   **Export Module:** At the end of an experiment, the `export_results` function collects all configurations, metrics, and results and saves them in structured formats like `json`, `csv`, and `markdown`, as specified in the `export_formats` list in the config.

## Running an Experiment

Experiments are run from the command line using `main.py` and a YAML configuration file.

1.  **Create a Configuration File:**
    Define your experiment in a YAML file. See the `examples/` directory for templates.

    ```yaml
    # example_config.yaml
    experiment_name: "MyMNIST_Test"
    device: "cuda" 

    target_model_params:
      model_name: "mnist_model"
      # ...
    
    data_params:
      dataset_type: "mnist_dataset"
      # ...

    attack_params:
      attack_type: "jacobian_based_attack"
      # ...

    defense_params:
      enabled: false 

    phases:
      attack: {type: "attack", enabled: true, evaluate: true}
    
    visualization: {enabled: true}
    export_formats: ["json", "csv", "markdown"]
    ```

2.  **Run from Command Line:**
    ```bash
    python main.py --config path/to/your/example_config.yaml --output-dir ./my_experiment_results --debug
    ```
    *   `--config`: Path to your YAML configuration file (required).
    *   `--output-dir`: Base directory for experiment outputs (default: `./output`).
    *   `--debug`: Enable debug level logging.

3.  **Output:**
    The framework creates a timestamped experiment directory containing logs, models, results (JSON, CSV, Markdown), and visualizations.

## Extensibility

To extend the framework:

*   **New Models/Datasets/Attacks/Defenses:** Implement the corresponding interface (e.g., `AttackInterface`), inherit from the base class (e.g., `BaseAttack`), and register your new component with its decorator (e.g., `@attack_registry.register("your_attack_type")`).
*   **New Visualizers:** Inherit from `BaseVisualizer` and register with `@visualizer_registry.register("your_visualizer_type")`.
*   **New Coordination Strategies:** Implement `CoordinationInterface` and register with `@coordination_registry.register("your_strategy_name")`.

## Future Work

1.  **Comprehensive API Documentation:** Generate detailed API documentation for all modules.
2.  **Tutorials:** Develop tutorials for common research scenarios.
3.  **Automated Testing:** Expand unit and integration tests for all components.
4.  **Integration of More Defenses:** Implement other state-of-the-art defense mechanisms.
5.  **Advanced Distributed Strategies:** Explore more sophisticated coordination strategies.
6.  **Metric Expansion:** Add a broader range of metrics for evaluating attack success and defense effectiveness.