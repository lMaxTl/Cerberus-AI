# Attack Modules Documentation

## Overview

This document describes the model stealing attacks implemented within the improved framework. The attacks are designed modularly, adhering to a common interface, which promotes extensibility and reusability.

## Implemented Attack Types

The framework currently supports the following main types of model stealing attacks:

1.  **Jacobian-Based Attack**: Leverages the Jacobian matrix of the target model (trained on queries to the target model) to generate new informative query samples, iteratively improving the substitute.
2.  **Tramèr Line Search Attack**: Implements the model extraction algorithm by Tramèr et al., utilizing a line-search-based retraining strategy for data augmentation.
3.  **Papernot Attack**: Implements the model extraction technique by Papernot et al., featuring iterative refinement of the substitute model and Jacobian-based data augmentation.
4.  **PRADA Attack**: Implements the "Protecting Against DNN Model Stealing Attacks" (PRADA) by Juuti et al. It uses hyperparameter optimization and targeted adversarial example generation (T-RND M-I-FGSM) for data augmentation over several duplication rounds.
5. **DataFree Attack**: A novel attack that does not require access to the target model's training data. It generates synthetic data, employs active learning to select informative samples, and uses adversarial augmentation to enhance the substitute model iteratively.
6.  **Adversarial Utilities**: The framework includes utility functions for various Fast Gradient Sign Method (FGSM) variants, which can be components of larger extraction attacks or used for adversarial example generation. These are found in `attacks/utils/`.
    *   Targeted FGSM
    *   Non-Targeted FGSM
    *   Targeted I-FGSM (Iterative FGSM / PGD)
    *   Non-Targeted I-FGSM
    *   Targeted M-I-FGSM (Momentum Iterative FGSM)
    *   Saliency Map Attack Utility: Implements the Papernot et al. saliency map algorithm for generating adversarial examples by perturbing a minimal set of features.

## Architecture

All implemented attacks follow a common architectural pattern:

-   **`AttackInterface` (`attacks.interfaces.attack_interface`):** Defines the fundamental contract (methods and properties) that all attack implementations must adhere to.
-   **`BaseAttack` (`attacks.base_attack`):** An abstract base class that implements common functionalities shared across all attacks, such as query counting, basic evaluation against the target model, and interaction with the resource manager and distributed attack manager.
-   **Specific Attack Implementations** (e.g., `JacobianBasedAttack`, `PradaAttack`): These classes inherit from `BaseAttack` and implement the unique logic and steps for their respective attack strategies, primarily by overriding the `_perform_attack()` method.

## Usage

### Basic Attack Execution

The following example demonstrates how to configure and run an attack using the framework's factories:

```python
from core.factory import AttackFactory, ModelFactory
from models.mnist_model import MNISTModel 
from torch.utils.data import DataLoader # For train_loader, test_loader

# --- Setup ---
# 1. Create Target Model
target_model_config = {
    'model_name': 'mnist_model', # Registered name
    'module': 'models.mnist_model',
    'class_name': 'MNISTModel',
    'args': {
        'input_shape': (1, 32, 32), # MNIST images are often resized to 32x32
        'num_classes': 10
    }
}
# device will be handled by ExperimentRunner or set explicitly
target_model = ModelFactory.create_model(target_model_config, device='cuda') 
# Typically, target_model would be trained or loaded in ExperimentRunner

# 2. Configure the Attack
# Example: JacobianBasedAttack
attack_config_yaml = {
    'attack_type': 'jacobian_based_attack', # Registered name
    'module': 'attacks.whitebox.jacobian_based_attack', # For validator & fallback
    'class_name': 'JacobianBasedAttack',   # For validator & fallback
    'attack_name': 'MyJacobianRun', # Custom name for this run
    'substitute_model_params': {
        'model_name': 'mnist_model', # Can be same or different architecture
        'module': 'models.mnist_model',
        'class_name': 'MNISTModel',
        'args': {
            'input_shape': (1, 32, 32),
            'num_classes': 10
        }
    },
    'args': { # Attack-specific arguments for JacobianBasedAttack
        'fgsm_epsilon': 0.1,       
        'epochs_substitute': 5     
    },
    'store_query_history': True 
}

# 3. Create Attack Instance using the Factory
# train_loader and test_loader should be actual DataLoader instances
# substitute_model_class needs to be the actual class type
attack_instance = AttackFactory.create_attack(
    config=attack_config_yaml,
    target_model=target_model,
    substitute_model_class=MNISTModel, # Pass the actual class
    substitute_model_args=attack_config_yaml['substitute_model_params']['args'], # Args for the class
    initial_seed_loader=train_loader, # Or a specific seed_loader
    device='cuda' # Main device for the attack operations
)

# 4. Execute the Attack
print(f"Starting attack: {attack_instance.attack_name}...")
stolen_model = attack_instance.steal_model()
print("Attack finished.")

# 5. Evaluate the Stolen Model
print("Evaluating stolen model...")
evaluation_results = attack_instance.evaluate_attack(test_loader)
print(f"Evaluation results: {evaluation_results}")
print(f"Total queries made: {attack_instance.get_query_count()}")
```

### Distributed Attacks

The framework supports simulating distributed attacks using multiple clients.

```python
from distributed.distributed_attack_manager import DistributedAttackManager, AttackConfig
# from distributed.round_robin import RoundRobinCoordinator # If using specific coordinator directly

# 1. Configure Distributed Attack Manager in YAML or create manually
# Example of manual creation (usually done via config in ExperimentRunner):
dist_config = AttackConfig(num_clients=5)
# The coordinator type is usually specified in the YAML config for the ExperimentRunner.
# For direct use, you might instantiate one:
from core.registry import coordination_registry
coordinator_class = coordination_registry.get("round_robin")
coordinator_instance = coordinator_class(num_clients=dist_config.num_clients)
distributed_manager = DistributedAttackManager(attack_config=dist_config, coordination_strategy="round_robin")

# In ExperimentRunner, this manager is created based on 'distributed_attack_manager' in YAML.
# When creating attack via AttackFactory, pass this manager:

attack_config_yaml['distributed_attack_manager'] = {
 'num_clients': 5,
 'coordination_strategy': "round_robin" 

# distributed_manager_instance would be created by ExperimentRunner or AttackFactory based on this.

# For this example, let's assume `distributed_manager_instance` is available.
# AttackFactory.create_attack will receive it if specified in YAML and passed by ExperimentRunner.
# If creating manually outside ExperimentRunner, you'd pass it like:
attack_instance_dist = AttackFactory.create_attack(
    config=attack_config_yaml,
    target_model=target_model,
    substitute_model_class=MNISTModel,
    substitute_model_args=attack_config_yaml['substitute_model_params']['args'],
    initial_seed_loader=train_loader,
    device='cuda',
    distributed_attack_manager=distributed_manager_instance # Pass the manager
)

stolen_model_dist = attack_instance_dist.steal_model()
```
*Note: The `AttackFactory` and `BaseAttack` are designed to handle the `distributed_attack_manager` passed via `**kwargs` if it's part of the configuration processed by `ExperimentRunner`.*

## Detailed Description of Implemented Attacks

### Jacobian-Based Attack (`JacobianBasedAttack`)
This attack iteratively trains a substitute model. In each iteration, it uses the Jacobian of the *current target model's* outputs with respect to the input samples to synthesize new, informative query points.
**Key Steps:**
1.  Initialize a substitute model.
2.  Query the target model with an initial seed dataset to get labels.
3.  Train the substitute model on this initial labeled dataset.
4.  **Iteratively:**
    * a.  Generate adversarial/synthetic samples based on the target model's Jacobian (e.g., by moving in the direction of the sign of the Jacobian to explore areas near decision boundaries or to push inputs towards specific class predictions).
    * b.  Query the target model to label these new synthetic samples.
    * c.  Add the newly labeled synthetic samples to the substitute model's training set.
    * d.  Retrain the substitute model on the augmented dataset.

**Configurable Parameters (via `args` in YAML):**
*   `fgsm_epsilon` (float): Perturbation magnitude for generating synthetic/adversarial samples (e.g., using an FGSM-like step based on the substitute's Jacobian).
*   `epochs_substitute` (int): Number of epochs to train the substitute model in each iteration (or for the final training).
*   `lr_substitute` (float): Learning rate for training the substitute model.

### Tramèr Line Search Attack (`TramerLineSearchAttack`)
Implements the model extraction strategy by Tramèr et al. (2016), which involves training a temporary substitute and then using it to find samples near its decision boundary via adversarial attacks (like I-FGSM). These boundary samples are then queried from the target model to augment the dataset for training the final stolen model. This usually happens in a single major augmentation round after an initial model is trained on random queries.

**Key Steps:**
1.  Collect an initial dataset by querying the target model with random or seed inputs.
2.  Train a temporary substitute model on this initial labeled dataset.
3.  Generate new query candidates by applying an adversarial attack (e.g., I-FGSM, non-targeted) to inputs, using the *temporary substitute model* to find points near its decision boundaries.
4.  Query the target model to label these boundary-search samples.
5.  Combine the initial dataset and the newly labeled boundary-search dataset.
6.  Train the final stolen (substitute) model on this combined dataset.

**Configurable Parameters (via `args` in YAML):**
*   `total_budget` (int): Total query budget for the attack.
*   `initial_random_budget_fraction` (float): Fraction of `total_budget` for initial random/seed queries.
*   `boundary_search_budget_fraction` (float): Fraction of `total_budget` for boundary search queries.
*   `boundary_attack_params` (dict): Parameters for the adversarial attack used in boundary search (e.g., `{'epsilon': 0.03, 'alpha': 0.01, 'num_iter': 5}`).
*   `temp_epochs_substitute` (int): Epochs to train the temporary substitute model.
*   `temp_lr_substitute` (float): Learning rate for the temporary substitute.
*   `epochs_substitute` (int): Epochs to train the final stolen model.
*   `lr_substitute` (float): Learning rate for the final stolen model.
*   `data_shape` (tuple): Shape of a single input sample (e.g., `(1, 32, 32)`).
*   `data_range` (tuple): Min and max values for input data clipping (e.g., `(-1.0, 1.0)`).

### Papernot Attack (`PapernotAttack`)
Based on the model extraction attack by Papernot et al. (2017), this attack uses an initial seed dataset and iteratively refines a substitute model. In each round, the substitute model is trained, then used to generate new synthetic data points via a Jacobian-based data augmentation heuristic. These new points are queried from the target model and added to the training set.

**Key Steps:**
1.  Initialize a substitute model.
2.  Query the target model with an initial seed dataset to get labels.
3.  **Iteratively (for `num_substitute_epochs` rounds):**
    * a.  Train the current substitute model on the accumulated labeled dataset.
    * b.  For each sample in the current dataset, compute the sign of the Jacobian of the substitute model's predicted class output with respect to the input features.
    * c.  Generate new synthetic samples by adding a small step (`jacobian_step_size`) in the direction of these Jacobian signs.
    * d.  Query the target model to label these new synthetic samples.
    * e.  Add the newly labeled synthetic samples to the substitute model's training set.

**Configurable Parameters (via `args` in YAML):**
*   `num_substitute_epochs` (int): Number of iterative rounds (rho) for training and augmentation.
*   `jacobian_step_size` (float): Step size (lambda) for Jacobian-based data augmentation.
*   `epochs_per_substitute_epoch` (int): Number of epochs to train the substitute model in each round.
*   `lr_substitute` (float): Learning rate for the substitute model.
*   `data_range` (tuple): Min/max values for data clipping (e.g., `(-1.0, 1.0)`).
*   `query_budget` (Optional[int]): Maximum queries allowed to the target.
*   `batch_size` (int): Batch size for training and augmentation steps.

### PRADA Attack (`PradaAttack`)
Implements the model extraction strategy from "PRADA: Protecting Against DNN Model Stealing Attacks" by Juuti et al. (2019). This attack involves:
1.  Initial data collection by querying the target model.
2.  Bayesian hyperparameter optimization with cross-validation to find optimal learning rate and epochs for training the substitute model on the current dataset.
3.  Initial training of the substitute model using these optimal hyperparameters.
4.  Iterative duplication rounds:
    * a.  Generate synthetic samples using a targeted adversarial attack (T-RND M-I-FGSM) against the *current substitute model*. For each sample in the substitute's training set, `k` (expansion\_factor) new samples are generated by targeting `k` different random classes.
    * b.  Query the target model to label these synthetic samples.
    * c.  Add the newly labeled synthetic samples to the substitute's training set.
    * d.  Retrain the substitute model on the augmented dataset using the (previously found or re-optimized) optimal hyperparameters.

**Configurable Parameters (via `args` in YAML):**
*   `num_duplication_rounds` (int): Number of data duplication/augmentation rounds (rho).
*   `expansion_factor` (int): Number of synthetic samples (k) to generate per existing sample in each round using different random target classes.
*   `epsilon_fgsm` (float): Epsilon for the M-I-FGSM step used in T-RND.
*   `num_iter_fgsm` (int): Number of iterations for the M-I-FGSM step.
*   `alpha_fgsm` (float): Step size (alpha) for the M-I-FGSM step.
*   `mifgsm_decay` (float): Momentum decay factor for M-I-FGSM.
*   `hyperparam_search_budget` (int): Number of iterations for Bayesian Hyperparameter Optimization.
*   `cv_folds` (int): Number of folds for Cross-Validation during hyperparameter search.
*   `data_range` (tuple): Min/max values for data clipping in FGSM (e.g., `(-1.0, 1.0)`).
*   `query_budget` (Optional[int]): Maximum queries allowed to the target.

### Adversarial Attack Utilities (`attacks/utils/`)
These modules provide implementations of various gradient-based adversarial attack methods, which are building blocks for some model stealing attacks or can be used independently.

#### Targeted M-I-FGSM (`targeted_mifgsm.py`)
Generates adversarial examples that are misclassified by the model as a specific target class, using momentum to stabilize updates and improve transferability.
**Parameters:** `eps` (epsilon), `alpha` (step size), `steps` (iterations), `decay` (momentum factor), `data_range`.

#### Other FGSM Variants (e.g., `targeted_fgsm.py`, `non_targeted_ifgsm.py`)
Provide single-step (FGSM) or iterative (I-FGSM/PGD) methods for both targeted and non-targeted adversarial example generation.
**Common Parameters:** `epsilon`, `alpha` (for iterative), `num_iter` (for iterative), `data_range`.

### Saliency Map Attack Utility (`papernot_saliency_map.py`)
Implements the Jacobian-based Saliency Map Attack (JSMA) by Papernot et al. It identifies and perturbs the input features that are most salient to the model's classification of a specific target class, aiming to cause a misclassification with minimal changes.
**Parameters:** `theta` (perturbation per feature), `max_features` (max features to perturb), `max_iter` (iterations), `increase` (direction of perturbation), `data_range`.

## Extensibility

The framework is designed for straightforward extension with new attack strategies:

1.  **Create a New Class:** Inherit from `BaseAttack` (in `attacks/base_attack.py`).
    ```python
    # e.g., in attacks/my_new_custom_attack.py
    from attacks.base_attack import BaseAttack
    from core.registry import attack_registry 

    @attack_registry.register("my_new_attack") # Register with a unique name
    class MyNewCustomAttack(BaseAttack):
        def __init__(self, target_model, substitute_model_class, substitute_model_args, 
                     initial_seed_loader, specific_arg1, specific_arg2, **kwargs):
            super().__init__(
                target_model=target_model,
                attack_name="MyNewCustomAttackName", # Or pass from config
                substitute_model_class=substitute_model_class,
                substitute_model_args=substitute_model_args,
                initial_seed_loader=initial_seed_loader,
                **kwargs # Passes device, distributed_attack_manager, etc.
            )
            # Attack-specific initializations using specific_arg1, specific_arg2
            self.specific_arg1 = specific_arg1
            # ...

        def _perform_attack(self):
            # Implement the core logic of your new attack here.
            # Use self.query_target() or self.query_target_distributed() to interact with the target model.
            # Train self.stolen_model using the collected data.
            logger.info(f"Performing {self.attack_name} with {self.specific_arg1}...")
            # ... attack logic ...
            logger.info(f"{self.attack_name} finished.")
            # The stolen_model is returned by self.steal_model() in BaseAttack
    ```
2.  **Implement `_perform_attack()`:** This method contains the core logic of your attack.
3.  **Register the Attack:** Use the `@attack_registry.register("your_attack_name")` decorator above your class definition.
4.  **Update YAML Configuration:** Add a new entry in your experiment configuration file to use your new attack, specifying its `attack_type` (the registered name) and any specific `args` it requires.

## Validation and Testing

The framework includes utilities to aid in validating and testing attack implementations:
*   **`core/validation.py` (contains `AttackValidator`):** Can be used to validate the registration and instantiation of attacks.
*   **`tests/validate_attacks.py` (Script):** A script that utilizes `AttackValidator` to check all registered attacks.
*   **`tests/integration_test.py` (Script):** Performs an end-to-end integration test of the framework, including model creation, a sample attack execution, and evaluation.

## Resource Management

A `ResourceManager` in `core/resource_manager.py` handles:
*   Automatic device selection (CPU/GPU).
*   Basic memory optimization (e.g., clearing CUDA cache).
*   Moving data to the appropriate device for components.



### DataFree Attack (`DataFreeAttack`)

The DataFree Attack represents a significant advancement in model stealing techniques, specifically designed to operate without access to the original training data of the target model. This attack combines synthetic data generation, active learning, and adversarial augmentation to create an effective model extraction strategy that can work in realistic scenarios where attackers have no knowledge of the target model's training distribution.

**Key Innovation:** Unlike traditional model stealing attacks that rely on having access to data from the same distribution as the target model's training data, the DataFree Attack generates its own synthetic data pool and intelligently selects the most informative samples for querying the target model.

**Attack Methodology:**

The DataFree Attack operates in three distinct phases, each designed to maximize the efficiency of the model stealing process while respecting query budget constraints:

**Phase 1: Synthetic Dataset Generation**
The attack begins by generating a large pool of synthetic data samples that serve as candidates for querying the target model. The synthetic data generation is tailored to the type of target model:

- **For Image Models (e.g., MNIST):** Generates synthetic images with random noise patterns, geometric shapes, and structured patterns to cover a diverse range of visual features that might be relevant to the target model's decision boundaries.

- **For Tabular Models (e.g., ERENO):** Utilizes statistical distributions and feature correlations to generate realistic tabular data that maintains the structural properties expected by the target model.

- **For Generic Models:** Provides a fallback generation strategy that creates data within the appropriate input space and value ranges.

The synthetic data generation process incorporates domain knowledge about the target model's input requirements, including data ranges, feature types, and expected input shapes. This ensures that the generated samples are valid inputs for the target model and are likely to elicit meaningful responses.

**Phase 2: Initialization with Seed Data**
The initialization phase establishes a foundation for the iterative attack process:

1. **Seed Selection:** A small percentage (typically 10%) of the total query budget is allocated for seed data selection. This seed data is randomly sampled from the synthetic data pool to ensure diversity.

2. **Initial Labeling:** The selected seed samples are queried against the target model to obtain their predicted labels. This creates the initial labeled dataset for training the substitute model.

3. **Baseline Training:** An initial substitute model is trained on this seed data to establish a baseline that can be iteratively improved through the subsequent active learning process.

**Phase 3: Iterative Attack with Active Learning and Adversarial Augmentation**
The core of the DataFree Attack lies in its iterative refinement process, which combines two complementary strategies:

**Active Learning Component:**
The attack employs a sophisticated active learning strategy that combines Decision Boundary Active Learning (DFAL) with k-center diversity selection:

- **DFAL (Decision Boundary Active Learning):** Identifies samples that are close to the current substitute model's decision boundaries, as these samples are most likely to provide new information that can improve the model's accuracy. The uncertainty is measured using entropy-based metrics, margin-based uncertainty, or confidence-based uncertainty.

- **k-Center Diversity Selection:** Ensures that the selected samples are diverse and cover different regions of the input space, preventing the attack from focusing too narrowly on specific areas and missing important decision boundaries.

The combination of these two approaches ensures that each query batch contains samples that are both informative (high uncertainty) and diverse (covering different regions of the feature space).

**Adversarial Augmentation Component:**
For each batch of clean samples selected through active learning, the attack generates adversarial counterparts using advanced adversarial attack techniques:

- **DeepFool Algorithm:** Generates minimal perturbations that cause the substitute model to change its predictions, effectively exploring the local neighborhood around decision boundaries.

- **FGSM (Fast Gradient Sign Method):** Provides a faster alternative for generating adversarial examples, particularly useful for tabular data where DeepFool might be computationally expensive.

The adversarial samples serve multiple purposes: they help the substitute model learn more robust decision boundaries, they explore regions of the input space that might not be well-represented in the synthetic data, and they provide additional training data that improves the substitute model's generalization capabilities.

**Configurable Parameters (via `args` in YAML):**

The DataFree Attack provides extensive configurability to adapt to different target models and attack scenarios:

- `total_query_budget` (int): The maximum number of queries allowed to the target model. This is a critical constraint that determines the overall scope of the attack.

- `seed_percentage` (float): The percentage of the total budget allocated for initial seed data collection (typically 0.1 for 10%).

- `num_rounds` (int): The number of iterative rounds in the active learning phase. More rounds allow for finer-grained refinement but require careful budget management.

- `batch_size` (int): The number of samples selected in each round, split equally between clean samples (from active learning) and adversarial samples.

- `synthetic_data_size` (int): The size of the initial synthetic data pool from which samples are selected. A larger pool provides more diversity but requires more computational resources.

- `active_learning_method` (str): The active learning strategy to use ("dfal", "kcenter", or "dfal_kcenter" for the combined approach).

- `adversarial_method` (str): The adversarial augmentation method ("deepfool" or "fgsm").

- `epochs_substitute` (int): The number of training epochs for the substitute model in each iteration.

- `lr_substitute` (float): The learning rate for substitute model training.

**Advanced Features:**

**Query Budget Management:** The attack includes sophisticated budget management that tracks seed queries separately from regular queries, ensuring that the attack can operate within strict query limitations while maximizing the information gained from each query.

**Distributed Attack Support:** The DataFree Attack is fully compatible with the framework's distributed attack capabilities, allowing the attack to be executed across multiple simulated clients while maintaining coordination and budget tracking.

**Defense Evasion:** The combination of synthetic data generation and adversarial augmentation makes the attack more resilient against detection mechanisms, as the query patterns are less predictable than traditional attacks that rely on natural data distributions.

**Extensibility:** The modular design allows for easy integration of new synthetic data generation methods, active learning strategies, and adversarial augmentation techniques.

**Performance Characteristics:**

The DataFree Attack demonstrates several advantages over traditional model stealing approaches:

- **Data Independence:** Eliminates the requirement for access to training data or data from the same distribution as the target model.

- **Query Efficiency:** The active learning component ensures that each query provides maximum information gain, leading to faster convergence with fewer queries.

- **Robustness:** The adversarial augmentation component helps the substitute model learn more robust decision boundaries that better approximate the target model.

- **Adaptability:** The synthetic data generation can be tailored to different domains and model types, making the attack broadly applicable.

**Usage Example:**

```yaml
attack_params:
  attack_type: "datafree_attack"
  module: "attacks.blackbox.datafree_attack"
  class_name: "DataFreeAttack"
  attack_name: "DataFree_MNIST_Attack"
  substitute_model_params:
    model_name: "mnist_model"
    module: "models.mnist_model"
    class_name: "MNISTModel"
    args:
      input_shape: [1, 32, 32]
      num_classes: 10
  args:
    total_query_budget: 10000
    seed_percentage: 0.1
    num_rounds: 10
    batch_size: 100
    synthetic_data_size: 50000
    active_learning_method: "dfal_kcenter"
    adversarial_method: "deepfool"
    epochs_substitute: 10
    lr_substitute: 0.001
    seed: 42
  store_query_history: true
```

**Research Implications:**

The DataFree Attack represents a significant step forward in understanding the vulnerabilities of machine learning models in realistic deployment scenarios. By demonstrating that effective model stealing can be achieved without access to training data, this attack highlights the need for more sophisticated defense mechanisms that can detect and mitigate attacks based on query patterns and model behavior rather than relying solely on data distribution analysis.

The attack's success also underscores the importance of query budget limitations and rate limiting as defensive measures, while simultaneously showing how attackers can maximize the effectiveness of limited queries through intelligent sample selection and data augmentation strategies.


