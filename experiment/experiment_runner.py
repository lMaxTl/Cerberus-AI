"""
Experiment runner module.

This module provides the ExperimentRunner class for orchestrating model stealing experiments.
"""

import os
import yaml
import time
import logging
import datetime
from typing import Dict, Any, Optional, List
import torch
import numpy as np

from core.factory import ModelFactory, AttackFactory, DefenseFactory, DatasetFactory
from core.config_validator import ConfigValidator, ConfigValidationError
from core.resource_manager import ResourceManager
from models.interfaces.model_interface import ModelInterface
from attacks.interfaces.attack_interface import AttackInterface
from defenses.interfaces.defense_interface import DefenseInterface
from defenses.prada_defense import PradaDefense
from data.interfaces.data_interface import DatasetInterface
from distributed.distributed_attack_manager import DistributedAttackManager, AttackConfig
from utils.logging_utils import setup_logging
from utils.export_utils import export_results
from visualization.attack_visualizer import AttackVisualizer
from visualization.detection_visualizer import DetectionVisualizer
from visualization.prada_detection_visualizer import PradaDetectionVisualizer
from visualization.model_comparison_visualizer import ModelComparisonVisualizer
from visualization.visualizer_factory import VisualizerFactory

logger = logging.getLogger(__name__)

class ExperimentPhase:
    """
    Represents a phase in an experiment.
    
    This class encapsulates the configuration and execution of a specific phase
    in a model stealing experiment, such as attack, benign simulation, or evaluation.
    """
    
    def __init__(self, name: str, config: Dict[str, Any], experiment_runner: 'ExperimentRunner'):
        """
        Initialize the experiment phase.
        
        Args:
            name: Name of the phase
            config: Configuration for the phase
            experiment_runner: Reference to the parent ExperimentRunner
        """
        self.name = name
        self.config = config
        self.experiment_runner = experiment_runner
        self.enabled = config.get('enabled', True)
        self.results: Dict[str, Any] = {}
        
    def execute(self) -> Dict[str, Any]:
        """
        Executes the phase.
        
        Returns:
            Dictionary with phase results
        """
        if not self.enabled:
            logger.info(f"Phase '{self.name}' is disabled. Skipping.")
            self.results['status'] = 'SKIPPED' 
            self.results['type'] = self.config.get('type', self.name) 
            return self.results
        
        logger.info(f"--- EXECUTE PHASE: {self.name.upper()} ---")
        start_time = time.time()

        self.results = {
            'type': self.config.get('type', self.name) #
        }
        
        try:
            # Execute phase-specific logic
            self._execute_phase()

            if self.experiment_runner.active_defense and isinstance(self.experiment_runner.active_defense, PradaDefense):
                current_d_values = self.experiment_runner.active_defense.get_collected_d_values_snapshot()
                if 'defense_metrics' not in self.results:
                    self.results['defense_metrics'] = {}
                self.results['defense_metrics']['prada_d_values_at_phase_end'] = current_d_values
            
            end_time = time.time()
            self.results['duration_seconds'] = end_time - start_time
            self.results['status'] = 'COMPLETED'
            
            logger.info(f"Phase '{self.name}' completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            logger.exception(f"Error executing phase '{self.name}': {e}")
            self.results['status'] = 'FAILED'
            self.results['error'] = str(e)
        
        return self.results
    
    def _execute_phase(self) -> None:
        """
        Executes the phase-specific logic.
        
        This method should be overridden by subclasses.
        """
        raise NotImplementedError("Subclasses must implement _execute_phase()")


class AttackPhase(ExperimentPhase):
    """
    Represents the attack phase in an experiment.
    """
    
    def _execute_phase(self) -> None:
        """
        Executes the attack phase.
        """
        # Get the attack instance
        attack = self.experiment_runner.attack_instance
        
        if attack is None:
            raise ValueError("No attack instance available. Initialize attack first.")
        
        # Execute the attack
        stolen_model = attack.steal_model()
        
        # Save the stolen model
        stolen_model_path = os.path.join(
            self.experiment_runner.models_dir, 
            f"{attack.attack_name}_stolen_model.pth"
        )
        stolen_model.save(stolen_model_path)
        
        # Store results
        self.results['stolen_model_path'] = stolen_model_path
        self.results['query_count'] = attack.get_query_count()
        
        # Store defense metrics if available
        defense = self.experiment_runner.active_defense
        if defense:
            self.results['defense_metrics'] = defense.get_stats()
            
        # Evaluate the attack
        if self.config.get('evaluate', True):
            metrics = attack.evaluate_attack(self.experiment_runner.test_loader)
            self.results['metrics'] = metrics
            
            logger.info(f"Attack evaluation metrics: {metrics}")


class BenignSimulationPhase(ExperimentPhase):
    """
    Represents the benign user simulation phase in an experiment.
    """
    
    def _execute_phase(self) -> None:
        """
        Executes the benign user simulation phase.
        """
        from simulators.benign_user import BenignUser
        
        # Get the target model
        model_to_query = self.experiment_runner.defended_target_model or self.experiment_runner.target_model
        
        # Determine number of queries
        num_benign_queries = 0
        ratio = self.config.get('num_queries_ratio_to_attack')
        fixed_queries = self.config.get('num_fixed_queries')
        
        if ratio is not None:
            attack_results = self.experiment_runner.results.get('phases', {}).get('attack', {})
            attacker_queries = attack_results.get('query_count', 0)
            num_benign_queries = int(attacker_queries * ratio)
        elif fixed_queries is not None:
            num_benign_queries = int(fixed_queries)
        
        if num_benign_queries <= 0:
            logger.info(f"Skipping benign simulation (0 queries calculated/configured)")
            return
        
        if self.experiment_runner.validation_loader is None:
            logger.warning("Validation loader is not available for BenignSimulationPhase. Skipping.")
            return
        
        # Set up distributed manager for benign users
        benign_log_dir = os.path.join(self.experiment_runner.log_dir, f'benign_user_logs_{self.name}')
        os.makedirs(benign_log_dir, exist_ok=True)
        
        benign_num_clients = self.config.get('num_clients', 1)
        
        benign_manager = DistributedAttackManager(
            AttackConfig(num_clients=benign_num_clients),
            coordination_strategy=self.config.get('coordination_strategy', "round_robin"),
            log_dir=benign_log_dir
        )
        
        # Create and run benign user
        benign_user = BenignUser(
            validation_loader=self.experiment_runner.validation_loader,
            target_model=model_to_query,
            distributed_manager=benign_manager,
            device=str(self.experiment_runner.device) # Ensure global device is used
        )
        
        # Perform queries
        benign_user.query(num_benign_queries)
        
        # Store results
        self.results['query_count'] = benign_manager.get_total_queries()
        self.results['num_clients'] = benign_num_clients
        self.results['benign_queries'] = benign_user.get_queried_inputs()
        
        # Store defense metrics if available
        defense = self.experiment_runner.active_defense
        if defense:
            self.results['defense_metrics'] = defense.get_stats()


class DatasetGenerationPhase(ExperimentPhase):
    """
    Represents the dataset generation phase for attack detection ML training.
    Uses the built-in export_query_history_for_ml method from BaseAttack.
    """
    
    def _execute_phase(self) -> None:
        """
        Executes the dataset generation phase using BaseAttack's export functionality.
        """
        logger.info("Starting dataset generation phase...")
        
        # Get dataset generation configuration
        dataset_config = self.config.get('dataset_generation', {})
        output_path = dataset_config.get('output_path', 'output/attack_detection_dataset')
        
        # Ensure output path is absolute
        if not os.path.isabs(output_path):
            output_path = os.path.join(self.experiment_runner.experiment_dir, output_path)
        
        try:
            # Use BaseAttack's built-in export method
            if self.experiment_runner.attack_instance:
                if hasattr(self.experiment_runner.attack_instance, 'export_query_history_for_ml'):
                    logger.info("Exporting query history using BaseAttack's export method...")
                    
                    # Export dataset
                    dataset = self.experiment_runner.attack_instance.export_query_history_for_ml(
                        output_path=output_path
                    )
                    
                    # Store results
                    self.results['dataset_path'] = output_path
                    self.results['total_queries_processed'] = dataset.get('metadata', {}).get('total_queries', 0)
                    self.results['attack_queries'] = dataset.get('metadata', {}).get('attack_queries', 0)
                    self.results['benign_queries'] = dataset.get('metadata', {}).get('benign_queries', 0)
                    
                    logger.info(f"Dataset generation completed successfully. Exported to: {output_path}")
                    logger.info(f"Total queries: {self.results['total_queries_processed']}")
                    logger.info(f"Attack queries: {self.results['attack_queries']}")
                    logger.info(f"Benign queries: {self.results['benign_queries']}")
                    
                else:
                    logger.warning("Attack instance does not have export_query_history_for_ml method. Skipping phase.")
                    self.results['status'] = 'SKIPPED'
                    self.results['reason'] = 'No export method available'
                    return
            else:
                logger.warning("No attack instance available for dataset generation. Skipping phase.")
                self.results['status'] = 'SKIPPED'
                self.results['reason'] = 'No attack instance available'
                return
                
        except Exception as e:
            logger.error(f"Error during dataset generation: {e}")
            self.results['status'] = 'FAILED'
            self.results['error'] = str(e)
            raise


class ExperimentRunner:
    """
    Orchestrates model stealing experiments with configurable phases.
    """
    
    def __init__(self, config_path: str, output_dir_base: str = './experiments_output'):
        """
        Initialize the ExperimentRunner.
        
        Args:
            config_path: Path to the experiment configuration file
            output_dir_base: Base directory for experiment outputs
        """
        # Load and validate configuration
        self.config_path = config_path
        self.config = self._load_config(config_path)
        
        try:
            self._validate_config(self.config)
        except ConfigValidationError as e:
            raise ValueError(f"Invalid configuration: {e}")
        
        # Set up experiment directories
        self.output_dir_base = output_dir_base
        self.experiment_name = self.config.get('experiment_name', 'unnamed_experiment')
        self.experiment_id = f"{self.experiment_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_dir = os.path.join(output_dir_base, self.experiment_id)
        
        self._setup_directories()
        self._save_config()
        
        # Set up logging
        self.log_dir = os.path.join(self.experiment_dir, 'logs')
        setup_logging(self.log_dir)
        
        # Set up resource manager
        self.resource_manager = ResourceManager(preferred_device=self.config.get('device'))
        self.device = self.resource_manager.get_device()
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.data_handler: Optional[DatasetInterface] = None
        self.train_loader = None
        self.test_loader = None
        self.validation_loader = None
        self.initial_seed_loader = None
        
        self.target_model: Optional[ModelInterface] = None
        self.defended_target_model = None
        self.active_defense: Optional[DefenseInterface] = None
        
        self.attack_instance: Optional[AttackInterface] = None
        self.distributed_attack_manager: Optional[DistributedAttackManager] = None
        
        # Results storage
        self.results: Dict[str, Any] = {
            'config': self.config,
            'metrics': {},
            'phases': {}
        }
        
        logger.info(f"ExperimentRunner initialized for: {self.experiment_id}")
        logger.info(f"Experiment Directory: {self.experiment_dir}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """
        Loads the experiment configuration from a YAML file.
        
        Args:
            config_path: Path to the configuration file
            
        Returns:
            Configuration dictionary
        """
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load configuration from {config_path}: {e}")
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        Validates the experiment configuration.
        
        Args:
            config: Configuration dictionary
            
        Raises:
            ConfigValidationError: If the configuration is invalid
        """
        ConfigValidator.validate(config, ConfigValidator.create_experiment_schema())
    
    def _setup_directories(self) -> None:
        """
        Creates necessary directories for the experiment.
        """
        os.makedirs(self.experiment_dir, exist_ok=True)
        for sub_dir in ['models', 'results', 'visualizations', 'logs']:
            os.makedirs(os.path.join(self.experiment_dir, sub_dir), exist_ok=True)
        
        self.results_dir = os.path.join(self.experiment_dir, 'results')
        self.models_dir = os.path.join(self.experiment_dir, 'models')
        self.viz_dir = os.path.join(self.experiment_dir, 'visualizations')
    def _save_config(self) -> None:
        """
        Saves the experiment configuration.
        """
        config_save_path = os.path.join(self.experiment_dir, 'config_used.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        logger.info(f"Experiment configuration saved to: {config_save_path}")
    
    def initialize_components(self) -> None:
        """
        Initializes all experiment components.
        """
        self._init_data_handler()
        self._init_target_model()
        self._init_defense()
        self._init_attack()
    
    def _init_data_handler(self) -> None:
        """
        Initializes the data handler and data loaders.
        """
        logger.info("--- Initializing Data Handler ---")
        data_config = self.config['data_params']
        
        try:
            self.data_handler = DatasetFactory.create_dataset(
                data_config,
                device=str(self.device) 
            )
            
            self.train_loader, self.test_loader = self.data_handler.load_data(
                batch_size=data_config['batch_size']
            )
            
            self.validation_loader = self.data_handler.get_validation_loader(
                batch_size=data_config['batch_size']
            )

            if self.validation_loader is None:
                 logger.warning("Validation loader was not created by the data handler. BenignUser in attack phase might not function as expected.")

            
            self.initial_seed_loader = self.data_handler.get_seed_loader(
                seed_size=data_config.get('initial_seed_size', 100),
                batch_size=data_config['batch_size']
            )
            
            self.results['dataset_info'] = {
                'train_size': len(self.train_loader.dataset),
                'test_size': len(self.test_loader.dataset),
                'validation_size': len(self.validation_loader.dataset),
                'initial_seed_size': len(self.initial_seed_loader.dataset)
            }
            
            logger.info(f"Data handler initialized: {self.data_handler.__class__.__name__}")
            
        except Exception as e:
            logger.exception(f"Error initializing data handler: {e}")
            raise
    
    def _init_target_model(self) -> None:
        """
        Initializes or loads the target model.
        """
        logger.info("--- Initializing Target Model ---")
        model_config = self.config['target_model_params']
        
        try:
            self.target_model = ModelFactory.create_model(
                model_config, 
                device=str(self.device) # Ensure global device is used
            )

            existing_model_path = model_config.get('existing_model_path')
            
            target_model_path = os.path.join(
                self.models_dir,
                model_config.get('model_name', 'target_model.pth')
            )
            
            if model_config.get('train_new', False) or not os.path.exists(existing_model_path):
                logger.info(f"Training new target model. Saving to {target_model_path}")
                self.target_model.train(
                    self.train_loader,
                    num_epochs=model_config.get('training_epochs', 10),
                    validation_loader=self.validation_loader,
                    verbose=model_config.get('verbose', 1)
                )
                self.target_model.save(target_model_path)
            else:
                logger.info(f"Loading existing target model from {existing_model_path}")
                self.target_model.load(existing_model_path)
            
            accuracy = self.target_model.evaluate(self.test_loader)
            logger.info(f"Target Model Accuracy on test set: {accuracy:.2f}%")
            self.results['metrics']['target_model_accuracy_on_test'] = accuracy
            
        except Exception as e:
            logger.exception(f"Error initializing target model: {e}")
            raise
    
    def _init_defense(self) -> None:
        """
        Initializes the defense mechanism, if configured.
        """
        if 'defense_params' not in self.config or not self.config['defense_params'].get('enabled', False):
            logger.info("--- No defense mechanism configured or enabled. ---")
            self.active_defense = None
            self.defended_target_model = None
            return
        
        logger.info("--- Initializing Defense Mechanism ---")
        defense_config = self.config['defense_params']
        
        try:
            from models.defended_model import DefendedModel
            
            self.active_defense = DefenseFactory.create_defense(
                defense_config,
                device=str(self.device) 
            )
            
            self.defended_target_model = DefendedModel(
                target_model=self.target_model,
                defense=self.active_defense,
                device=str(self.device) 
            )
            
            logger.info(f"Defense {self.active_defense.__class__.__name__} initialized")
            
        except Exception as e:
            logger.exception(f"Error initializing defense: {e}")
            raise
    
    def _init_attack(self) -> None:
        """
        Initializes the attack.
        """
        logger.info("--- Initializing Attack ---")
        attack_params_config = self.config.get('attack_params') # The whole block for attack
        if not attack_params_config:
            logger.info("No attack parameters configured. Skipping attack initialization.")
            self.attack_instance = None
            return
        
        try:
            # Set up distributed attack manager for the main attack phase
            dist_cfg = attack_params_config.get('distributed_attack_manager', {})
            attack_log_dir_name = attack_params_config.get('attack_name', 'main_attack_dist_logs')
            attack_dist_log_dir = os.path.join(self.log_dir, attack_log_dir_name)
            os.makedirs(attack_dist_log_dir, exist_ok=True)
            
            self.distributed_attack_manager = DistributedAttackManager(
                AttackConfig(num_clients=dist_cfg.get('num_clients', 1)),
                coordination_strategy=dist_cfg.get('coordination_strategy', "round_robin"),
                log_dir=attack_dist_log_dir
            )
            logger.info(f"ATTACK PHASE: Initialized main DistributedAttackManager with "
                        f"{self.distributed_attack_manager.attack_config.num_clients} clients and "
                        f"'{self.distributed_attack_manager.coordinator.strategy_name}' coordination strategy.")

            # Determine which model to attack (defended or original)
            model_to_attack = self.defended_target_model if self.active_defense else self.target_model
            if not model_to_attack:
                 raise ValueError("Target model (or defended version) not available for attack initialization.")

            # Prepare substitute model class and args
            sub_model_config = attack_params_config['substitute_model_params']
            sub_model_class = ModelFactory.import_class(
                sub_model_config['module'],
                sub_model_config['class_name']
            )
            sub_model_args = {
                **sub_model_config.get('args', {}),
                'device': str(self.device) # Ensure global device is passed to sub model
            }

            # Get the validation loader for BenignUser initialization in BaseAttack
            # self.validation_loader should be populated by _init_data_handler by now
            benign_loader_for_attack = self.validation_loader
            if benign_loader_for_attack is None:
                logger.warning(
                    "self.validation_loader is None during _init_attack. "
                    "If benign_query_percentage > 0 in attack_params, BenignUser in BaseAttack might not be properly initialized."
                )
            
            # Create attack instance using AttackFactory
            is_tabular = self.data_handler and hasattr(self.data_handler, 'is_tabular') and self.data_handler.is_tabular()
            self.attack_instance : AttackInterface = AttackFactory.create_attack(
                config=attack_params_config, 
                target_model=model_to_attack,
                substitute_model_class=sub_model_class,
                substitute_model_args=sub_model_args,
                initial_seed_loader=self.initial_seed_loader,
                distributed_attack_manager=self.distributed_attack_manager, 
                device=str(self.device), 
                attack_name=attack_params_config.get('attack_name', 'GenericAttack'),
                benign_user_validation_loader=benign_loader_for_attack,
                data_handler=self.data_handler if is_tabular else None,
                experiment_config=self.config 
            )
            
            logger.info(f"Attack {self.attack_instance.__class__.__name__} initialized: {self.attack_instance.attack_name}")
            
        except Exception as e:
            logger.exception(f"Error initializing attack: {e}")
            raise
    
    def run_experiment(self) -> Dict[str, Any]:
        """
        Runs the experiment with all configured phases.
        
        Returns:
            Dictionary with experiment results
        """
        logger.info(f"--- Starting Experiment: {self.experiment_id} ---")
        start_time = time.time()
        
        try:
            # Initialize components
            self.initialize_components()
            
            # Execute phases
            self.results['phases_execution_order'] = list(self.config.get('phases', {}).keys())
            self._execute_phases()
            
            # Generate visualizations
            if self.config.get('visualization', {}).get('enabled', True):
                self._generate_visualizations()
            
            # Export results
            self._export_results()
            
            end_time = time.time()
            self.results['duration_seconds'] = end_time - start_time
            self.results['status'] = 'COMPLETED'
            
            logger.info(f"Experiment completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            logger.exception(f"Error running experiment: {e}")
            self.results['status'] = 'FAILED'
            self.results['error'] = str(e)
        
        return self.results
    
    def _execute_phases(self) -> None:
        """
        Executes all configured experiment phases.
        """
        # Default phases if not specified
        default_phases = {
            'attack': {'type': 'attack', 'enabled': True, 'evaluate': True}
        }
        
        # Get phases from config or use defaults
        phases_config = self.config.get('phases', default_phases)
        
        # Execute each phase
        for phase_name, phase_config in phases_config.items():
            phase_type = phase_config.get('type', phase_name)
            
            # Create and execute the appropriate phase
            if phase_type == 'attack':
                phase = AttackPhase(phase_name, phase_config, self)
            elif phase_type == 'benign_simulation':
                phase = BenignSimulationPhase(phase_name, phase_config, self)
            elif phase_type == 'dataset_generation':
                phase = DatasetGenerationPhase(phase_name, phase_config, self)
            else:
                logger.warning(f"Unknown phase type: {phase_type}. Skipping phase {phase_name}.")
                continue
            
            # Execute the phase and store results
            phase_results = phase.execute()
            self.results['phases'][phase_name] = phase_results

    def _get_stolen_model_instance(self) -> Optional[ModelInterface]:
        """
        Returns the stolen model instance if available.
        """
        if self.attack_instance and hasattr(self.attack_instance, 'stolen_model'):
            return self.attack_instance.stolen_model
        return None
        
    def _generate_visualizations(self) -> None:
        """
        Generates visualizations for the experiment.
        """
        logger.info("--- Generating Visualizations ---")

        viz_config = self.config.get('visualization', {})
        if not viz_config.get('enabled', True):
            logger.info("Visualization is disabled in the configuration. Skipping.")
            return
        
        if not self.data_handler:
            logger.warning("Data handler is not initialized. Cannot generate visualizations.")
            return
        
        dataset_name = self.data_handler.get_dataset_info().get('name', 'UnknownDataset')
        

        try:
            # Attack visualizations
            if self.attack_instance:
                attack_viz_config = viz_config.get('attack_visualizer', {})
                attack_viz_args = {'output_dir': self.viz_dir, **attack_viz_config.get('args', {})}
                attack_visualizer_type = attack_viz_config.get('type', 'attack_visualizer')

                attack_visualizer_instance : AttackVisualizer = VisualizerFactory.create_visualizer(
                    visualizer_type=attack_visualizer_type,
                    config=attack_viz_args
                )

                logger.info(f"Generating Query Distribution Visualization")
                attack_visualizer_instance.plot_query_distribution(
                    attack=self.attack_instance,
                    data_name=dataset_name
                )

                benign_simulation_results = self.results.get('phases', {}).get('benign_simulation', {})
                benign_queries_tensor = benign_simulation_results.get('benign_queries')


                logger.info(f"Generating Decision Boundary Plot (PCA) for Attack")
                attack_visualizer_instance.plot_decision_boundary_with_queries(
                    model=self.target_model,
                    attack=self.attack_instance,
                    test_loader=self.test_loader,
                    data_name=f"{dataset_name}_{self.attack_instance.attack_name}",
                    benign_queries_tensor=benign_queries_tensor,
                )

                logger.info(f"Generating UMAP Projection Plot for Attack")
                attack_visualizer_instance.plot_umap_projection(
                        model=self.target_model, 
                        attack=self.attack_instance,
                        test_loader=self.test_loader,
                        data_name=f"{dataset_name}_{self.attack_instance.attack_name}",
                        benign_queries_tensor=benign_queries_tensor, 
                        max_plot_queries=attack_viz_config.get('args', {}).get('max_plot_queries_umap', 1000),
                        max_plot_benign_queries=attack_viz_config.get('args', {}).get('max_plot_benign_queries_umap', 10000)
                )

                logger.info("Generating UMAP Animation for Attack")
                attack_visualizer_instance.plot_umap_projection_animated(
                    model=self.target_model, 
                    attack=self.attack_instance,
                    test_loader=self.test_loader,
                    data_name=f"{dataset_name}_{self.attack_instance.attack_name}",
                    benign_queries_tensor=benign_queries_tensor, 
                    frame_interval=attack_viz_config.get('args', {}).get('umap_gif_frame_interval', 50),
                    max_plot_queries=attack_viz_config.get('args', {}).get('max_plot_queries_gif', 1000),
                    max_plot_benign_queries=attack_viz_config.get('args', {}).get('max_plot_benign_queries_gif', 10000)
                )

            # Defense visualizations
            if self.active_defense:
                detection_viz_config = viz_config.get('defense_visualizer', {})
                detection_viz_args = {'output_dir': self.viz_dir, **detection_viz_config.get('args', {})}
                if isinstance(self.active_defense, PradaDefense):
                    defense_visualizer_type = detection_viz_config.get('type', 'prada_detection_visualizer')
                    detection_viz : PradaDetectionVisualizer = VisualizerFactory.create_visualizer(
                        visualizer_type=defense_visualizer_type,
                        config=detection_viz_args
                    )

                    detection_viz.plot_prada_dmin_phase_distributions(
                        experiment_results=self.results,
                        attack_instance=self.attack_instance,
                        defense_instance=self.active_defense
                    )

                detection_viz : DetectionVisualizer = VisualizerFactory.create_visualizer(
                    visualizer_type=detection_viz_config.get('type', 'detection_visualizer'),
                    config=detection_viz_args
                )

                 # Get all stats, including the new arrays for curves and features
                defense_stats = self.active_defense.get_stats()
                defense_name_str = defense_stats.get('defense_name', 'unknown_defense')
                plot_filename_base = f"{self.experiment_id}_{defense_name_str}"

                # ROC Curve
                roc_fpr = defense_stats.get('roc_fpr')
                roc_tpr = defense_stats.get('roc_tpr')
                if roc_fpr is not None and roc_tpr is not None:
                    logger.info(f"Generating ROC Curve for {defense_name_str}")
                    try:
                        detection_viz.plot_detection_roc(
                            fpr=roc_fpr,
                            tpr=roc_tpr,
                            detection_name=defense_name_str,
                            filename=f"{plot_filename_base}_roc.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting ROC curve for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping ROC curve for {defense_name_str} due to missing fpr/tpr data.")

                # Precision-Recall Curve
                pr_precision = defense_stats.get('pr_precision')
                pr_recall = defense_stats.get('pr_recall')
                if pr_precision is not None and pr_recall is not None:
                    logger.info(f"Generating Precision-Recall Curve for {defense_name_str}")
                    try:
                        detection_viz.plot_precision_recall(
                            precision=pr_precision, 
                            recall=pr_recall,
                            detection_name=defense_name_str,
                            filename=f"{plot_filename_base}_pr_curve.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting Precision-Recall curve for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping Precision-Recall curve for {defense_name_str} due to missing precision/recall data.")
                
                # Threshold Analysis
                roc_thresholds = defense_stats.get('roc_thresholds')
                if roc_fpr is not None and roc_tpr is not None and roc_thresholds is not None:
                    logger.info(f"Generating Threshold Analysis for {defense_name_str}")
                    try:
                        detection_viz.plot_detection_threshold_analysis(
                            fpr_values=roc_fpr,
                            tpr_values=roc_tpr,
                            thresholds=roc_thresholds,
                            detection_name=defense_name_str,
                            filename=f"{plot_filename_base}_threshold_analysis.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting Threshold Analysis for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping Threshold Analysis for {defense_name_str} due to missing data.")

                # Query Patterns t-SNE
                normal_query_features = defense_stats.get('normal_query_features')
                attack_query_features = defense_stats.get('attack_query_features')

                if normal_query_features is not None and attack_query_features is not None:
                    logger.info(f"Generating Query Patterns t-SNE Plot for {defense_name_str}")
                    try:
                        detection_viz.plot_query_patterns(
                            normal_query_features=normal_query_features, 
                            attack_query_features=attack_query_features, 
                            detection_name=defense_name_str,
                            filename=f"{plot_filename_base}_query_patterns.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting Query Patterns for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping Query Patterns plot for {defense_name_str} due to missing normal or attack query feature data.")

                # Detection Over Time
                cumulative_true_positives_ts = defense_stats.get('cumulative_true_positives_ts')
                cumulative_false_positives_ts = defense_stats.get('cumulative_false_positives_ts')
                actual_attack_indices_ts = defense_stats.get('actual_attack_indices_ts')
                total_hist_queries = len(self.active_defense.query_history) if self.active_defense and self.active_defense.store_history else 0


                if cumulative_true_positives_ts is not None and \
                   cumulative_false_positives_ts is not None and \
                   actual_attack_indices_ts is not None:
                    logger.info(f"Generating Detection Performance Over Time Plot for {defense_name_str}")
                    try:
                        detection_viz.plot_detection_over_time(
                            cumulative_true_positives=cumulative_true_positives_ts,
                            cumulative_false_positives=cumulative_false_positives_ts,
                            actual_attack_timesteps=actual_attack_indices_ts,
                            detection_name=defense_name_str,
                            total_queries_in_history=total_hist_queries,
                            filename=f"{plot_filename_base}_detection_performance_over_time.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting Detection Performance Over Time for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping Detection Performance Over Time plot for {defense_name_str} due to missing time-series data (TP, FP, or attack indices).")

                # L2 Distance Distributions
                # normal_query_features and attack_query_features already fetched
                if normal_query_features is not None and attack_query_features is not None:
                    logger.info(f"Generating L2 Distance Distributions for {defense_name_str}")
                    try:
                        detection_viz.plot_l2_distance_distributions(
                            normal_query_features=normal_query_features,
                            attack_query_features=attack_query_features,
                            plot_title=f"L2 Distance Distributions for {defense_name_str}",
                            filename=f"{plot_filename_base}_l2_distances.png"
                        )
                    except Exception as e:
                        logger.error(f"Error plotting L2 Distance Distributions for {defense_name_str}: {e}", exc_info=True)
                else:
                    logger.warning(f"Skipping L2 Distance Distributions plot for {defense_name_str} due to missing query feature data.")

  
            # Model comparison visualizations
            stolen_model_instance = self._get_stolen_model_instance()
            if self.target_model and stolen_model_instance:    
                model_comp_viz_section_config = viz_config.get('model_comparison_visualizer')
                
                model_comp_viz_args_from_config = {}
                model_comp_visualizer_type_from_config = 'model_comparison_visualizer' 

                if isinstance(model_comp_viz_section_config, dict):
                    model_comp_viz_args_from_config = model_comp_viz_section_config.get('args', {})
                    model_comp_visualizer_type_from_config = model_comp_viz_section_config.get('type', 'model_comparison_visualizer')
                elif model_comp_viz_section_config is not None:
                    logger.warning(f"model_comparison_visualizer in config is not none but also not a dictionary: {model_comp_viz_section_config}. Using defaults.")

                model_comp_viz_args = {'output_dir': self.viz_dir, 'original_model': self.target_model, 'stolen_model': stolen_model_instance}
                
                model_comp_viz_type = model_comp_visualizer_type_from_config

                model_comp_viz : ModelComparisonVisualizer = VisualizerFactory.create_visualizer(
                    visualizer_type=model_comp_viz_type,
                    config=model_comp_viz_args
                )



                if self.test_loader:
                    logger.info("Generate Prediction Comparison Plot...")
                    model_comp_viz.compare_predictions(
                        test_data=self.test_loader
                    )
                    
                    logger.info("Generate Confidence Distribution Comparison Plot...")
                    model_comp_viz.compare_confidence_distributions(
                        test_data=self.test_loader
                    )

                    #logger.info("Generate Feature Importance Plot...")
                    #model_comp_viz.plot_feature_importance(
                    #    test_data=self.test_loader
                    #)

                    logger.info("Generate Decision Boundary Comparison Plot...")
                    model_comp_viz.compare_decision_boundaries(
                        test_data=self.test_loader,
                    )

                else:
                    logger.warning("Test loader is not available. Cannot generate prediction comparison plot.")

            
        except Exception as e:
            logger.exception(f"Error generating visualizations: {e}")
    
    def _export_results(self) -> None:
        """
        Exports experiment results.
        """
        logger.info("--- Exporting Results ---")
        
        try:

            self.results['experiment_id'] = self.experiment_id
            self.results['timestamp'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            serializable_results = self._make_serializable(self.results) 

            export_results(
                results=serializable_results, 
                output_dir=self.results_dir,
                formats=self.config.get('export_formats', ['json', 'csv', 'markdown'])
            )
            logger.info(f"Results exported to: {self.results_dir}")
        except Exception as e:
            logger.exception(f"Error exporting results: {e}")

    def _make_serializable(self, obj: Any) -> Any:
        """
        Converts non-serializable objects to serializable ones recursively.
        Handles nested dicts, lists, numpy types, and torch tensors.
        """
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, torch.Tensor):
            if obj.numel() == 1:
                return obj.item() 
            else:
                return obj.cpu().tolist() 
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.float32, np.float64)): 
            return float(obj)
        elif isinstance(obj, (bool)):
            return bool(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        else:
            logger.debug(f"Warning: Object of type {type(obj)} converted to string in _make_serializable.")
            return str(obj)

