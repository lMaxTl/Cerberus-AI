# Advanced Framework for Model Stealing Attack & Defense Simulation 

## Overview

This framework is designed for simulating and researching Model Stealing Attacks against Machine Learning models, with a particular focus on distributed attack variants and the evaluation of defense mechanisms. Developed as part of a Master's thesis, it emphasizes modularity, extensibility, and ease of use for conducting comprehensive experiments.

The system allows for the configuration and execution of various attack strategies against different target models (currently MNIST and ERENO based) using diverse datasets. It also incorporates functionalities for simulating benign user traffic, implementing and evaluating defense mechanisms (e.g., PRADA), and visualizing experiment outcomes.

## Key Enhancements & Features

This improved framework has been re-architected to provide a more robust and flexible platform for research:

1.  **Modular Architecture:** Clear separation of concerns into distinct components (core, models, data, attacks, defenses, distributed, experiment, visualization, utils) with well-defined interfaces.
2.  **Factory Pattern & Dependency Injection:** Components like models, attacks, datasets, and defenses are created via factories (`ModelFactory`, `AttackFactory`, etc.), reducing coupling and enhancing testability.
    *   *Before:* Direct class instantiation and imports scattered throughout.
    *   *After:* `model = ModelFactory.create_model(config, device=device)`
3.  **Registry System:** A dynamic registry (`core.registry`) allows for easy registration and discovery of new components (e.g., custom attacks, models) using decorators, promoting extensibility without modifying factory code.
    *   Example: `@attack_registry.register("my_custom_attack")`
4.  **Configuration-Driven Experiments:** Experiments are defined via YAML configuration files, ensuring reproducibility and easy parameter tuning.
5.  **Robust Configuration Validation:** A `ConfigValidator` (`core.config_validator`) with predefined schemas ensures that experiment configurations are correct and complete before execution, preventing common errors.
    *   Example: `ConfigValidator.validate(config, ConfigValidator.create_experiment_schema())`
6.  **Resource Management:** A centralized `ResourceManager` (`core.resource_manager`) handles device allocation (CPU/GPU) and basic memory optimization.
7.  **Base Classes & Interfaces:** Standardized interfaces (`ModelInterface`, `AttackInterface`, `DefenseInterface`, `DatasetInterface`, `BaseVisualizer`) and base classes (`BaseModel`, `BaseAttack`, `BaseDefense`, `BaseDataset`) provide common functionalities and reduce code duplication.
8.  **Phase-Based Experiments:** The `ExperimentRunner` (`experiment.experiment_runner`) orchestrates experiments through configurable phases (e.g., initial benign traffic, attack, post-attack benign traffic), allowing for complex and flexible experimental designs.
9.  **Support for Distributed Attacks:** The `distributed/` module provides tools like `DistributedAttackManager` and `CoordinationInterface` (e.g., `RoundRobinCoordinator`) to simulate attacks originating from multiple clients.
10. **Integrated Visualization:** A dedicated `visualization/` module with a factory and specific visualizers (`AttackVisualizer`, `ModelComparisonVisualizer`, `DetectionVisualizer`) for analyzing results.
11. **Utilities:** Includes helpers for logging (`utils.logging_utils`), metric calculation (placeholder), and results exporting (`utils.export_utils` to JSON, CSV, Markdown).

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
│   │   ├── non_targeted_mifgsm.py
│   │   ├── targeted_mifgsm.py
│   │   |── targeted_fgsm.py
|   │   |── non_targeted_fgsm.py
|   │   |── targeted_ifgsm.py
|   │   |── non_targeted_ifgsm.py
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
│   └── prada_defense.py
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
│   ├── logging_utils.py
│   └── export_utils.py
├── visualization/            # Visualization components
│   ├── __init__.py
│   ├── interfaces/
│   │   └── base_visualizer.py
│   ├── visualizer_factory.py
│   ├── attack_visualizer.py
│   ├── detection_visualizer.py
│   └── model_comparison_visualizer.py
├── tests/                    # Tests and validation scripts
│   ├── __init__.py
│   ├── utils/
│   │   └── dummy_model.py
│   └── # (debug scripts, integration tests)
├── main.py                   # Main entry point for running experiments
└── README.md
```

## Core Components

*   **`main.py`**: Entry point to run experiments using command-line arguments.
*   **`core/`**: Contains fundamental building blocks:
    *   **Factories**: For creating instances of models, attacks, datasets, defenses, visualizers.
    *   **Registry**: For dynamic registration and discovery of components.
    *   **ConfigValidator**: For validating experiment configuration files.
    *   **ResourceManager**: For managing compute resources (CPU/GPU).
*   **`experiment/experiment_runner.py:ExperimentRunner`**: Orchestrates the entire experimental workflow, from setup to execution of phases, visualization, and results export. It uses a phase-based system for flexibility.
*   **`experiment/experiment_runner.py:ExperimentPhase`**: Defines different stages of an experiment, like `AttackPhase` or `BenignSimulationPhase`.

## Implemented Components

### Models
*   **`models/mnist_model.py`**: A Convolutional Neural Network for MNIST digit classification.
*   **`models/ereno_model.py`**: A Multi-Layer Perceptron for tabular data classification (e.g., ERENO IDS dataset).
*   **`models/defended_model.py`**: A wrapper that integrates a defense mechanism with a target model.

### Datasets
*   **`data/mnist_dataset.py`**: Handles loading, preprocessing, and serving the MNIST dataset.
*   **`data/ereno_dataset.py`**: Handles loading and preprocessing of the ERENO dataset (ARFF format).

### Attacks
All attacks inherit from `BaseAttack` and implement the `AttackInterface`.
*   **`attacks/whitebox/jacobian_based_attack.py`**: Model extraction using Jacobian matrix substitution.
*   **`attacks/blackbox/papernot_attack.py`**: Implements Papernot's model extraction with iterative refinement and data augmentation.
*   **`attacks/blackbox/prada_attack.py`**: Implements the PRADA attack strategy with hyperparameter optimization and T-RND M-I-FGSM based synthetic data generation.
*   **`attacks/blackbox/tramer_linesearch_attack.py`**: Implements Tramèr et al.'s line-search retraining attack.
*   Adversarial utility functions (e.g., M-I-FGSM) are located in `attacks/utils/`.

### Defenses
All defenses inherit from `BaseDefense` and implement the `DefenseInterface`.
*   **`defenses/prada_defense.py`**: Implementation of the PRADA (Global) defense mechanism for detecting model stealing attacks.
*   *(Placeholder for future defenses like FDINet, SAME)*

### Simulators
*   **`simulators/benign_user.py`**: Simulates benign user queries to the target model, useful for evaluating defense mechanisms under mixed traffic.

### Distributed Capabilities
*   **`distributed/distributed_attack_manager.py`**: Manages and coordinates queries from multiple simulated attacker (or benign) clients.
*   **`distributed/round_robin.py`**: A round-robin strategy for client query coordination.

### Visualization
*   **`visualization/attack_visualizer.py`**: Generates plots for attack query distributions, decision boundaries with queries, and UMAP projections (static and animated).
*   **`visualization/detection_visualizer.py`**: Generates plots for defense mechanism performance, such as ROC/PR curves, D_min distributions, and query patterns.
*   **`visualization/model_comparison_visualizer.py`**: Compares original and stolen models regarding predictions, confidence, decision boundaries, and feature importance.

## Running an Experiment

Experiments are primarily run using `main.py` with a YAML configuration file.

1.  **Create a Configuration File:**
    Define your experiment parameters (target model, dataset, attack, defense, phases, etc.) in a YAML file (see `configs/` directory for examples).

    ```yaml
    # example_config.yaml
    experiment_name: "MyMNIST_Test"
    device: "cuda" 

    target_model_params:
      model_name: "mnist_model"
      module: "models.mnist_model"
      class_name: "MNISTModel"
      args: {input_shape:, num_classes: 10}
      train_new: true
      training_epochs: 5
      model_filename: "my_target_mnist.pth"
    
    data_params:
      dataset_type: "mnist_dataset"
      module: "data.mnist_dataset"
      class_name: "MNISTDataset"
      data_path: "./data"
      args: {download: true, resize: true, target_size:}
      batch_size: 64
      initial_seed_size: 200

    attack_params:
      attack_type: "jacobian_based_attack" # Or "prada_attack", etc.
      module: "attacks.jacobian_based_attack"
      class_name: "JacobianBasedAttack"
      attack_name: "JacobianOnMyMNIST"
      substitute_model_params:
        model_name: "mnist_model"
        module: "models.mnist_model"
        class_name: "MNISTModel"
        args: {input_shape:, num_classes: 10}
      args:
        epochs_substitute: 10 
        # ... other attack-specific args
      store_query_history: true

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
    The framework will create a timestamped experiment directory within the output directory, containing:
    *   `config_used.yaml`: Copy of the experiment configuration.
    *   `logs/`: Log files.
    *   `models/`: Saved target and stolen models.
    *   `results/`: Exported metrics and results in JSON, CSV, and Markdown.
    *   `visualizations/`: Generated plots and diagrams.

## Extensibility

The framework is designed for easy extension:

*   **New Models:** Implement the `ModelInterface` (or inherit from `BaseModel`) and register with `@model_registry.register("your_model_name")`.
*   **New Datasets:** Implement `DatasetInterface` (or inherit from `BaseDataset`) and register with `@dataset_registry.register("your_dataset_type")`.
*   **New Attacks:** Implement `AttackInterface` (or inherit from `BaseAttack`) and register with `@attack_registry.register("your_attack_type")`.
*   **New Defenses:** Implement `DefenseInterface` (or inherit from `BaseDefense`) and register with `@defense_registry.register("your_defense_type")`.
*   **New Visualizers:** Inherit from `BaseVisualizer` and register with `@visualizer_registry.register("your_visualizer_type")`.
*   **New Coordination Strategies:** Implement `CoordinationInterface` and register with `@coordination_registry.register("your_strategy_name")`.

## Benefits for Research

1.  **Simplified Extensibility:** Easily add new attacks, defenses, models, or datasets.
2.  **Improved Reproducibility:** Standardized configuration and validation ensure experiments can be reliably repeated.
3.  **Efficient Resource Usage:** Optimized GPU and memory management.
4.  **Flexible Experiment Design:** Phase-based experiments allow for complex scenarios with configurable components.
5.  **Higher Code Quality:** Reduced code duplication and improved consistency through base classes and interfaces.

## Future Work & Next Steps

1.  **Comprehensive API Documentation:** Generate detailed API documentation for all modules and classes.
2.  **Tutorials:** Develop tutorials for common research scenarios (e.g., setting up a new attack, evaluating a defense).
3.  **Automated Testing:** Expand unit and integration tests for all components.
4.  **Integration of More Defenses:** Implement and integrate other state-of-the-art defense mechanisms like FDINet, SAME.
5.  **Advanced Distributed Strategies:** Explore and implement more sophisticated coordination strategies for distributed attacks.
6.  **Metric Expansion:** Add a broader range of metrics for evaluating attack success and defense effectiveness.
