import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, Subset
from sklearn.model_selection import KFold
from skopt import gp_minimize
from skopt.space import Real as SkoptReal, Integer as SkoptInteger
import numpy as np
import time
from typing import Any, Dict, List, Optional, Type, Tuple
import logging

from attacks.base_attack import BaseAttack
from models.base_model import BaseModel
from core.registry import attack_registry
from attacks.utils.targeted_mifgsm import targeted_mifgsm_attack

logger = logging.getLogger(__name__)

@attack_registry.register("prada_attack")
class PradaAttack(BaseAttack):
    """
    Implementation of the Model Extraction Attack from Juuti et al., "PRADA: Protecting Against DNN Model Stealing Attacks".
    Uses initial seed data, hyperparameter optimization (Bayesian Opt. with CV)
    and iterative rounds of synthetic data generation (T-RND M-I-FGSM).
    """

    def __init__(
        self,
        target_model: BaseModel,
        substitute_model_class: Type[BaseModel],
        substitute_model_args: Dict[str, Any],
        initial_seed_loader: DataLoader, 
        num_duplication_rounds: int = 10,
        expansion_factor: int = 4,
        epsilon_mifgsm: float = 0.1,
        num_iter_mifgsm: int = 10,
        alpha_mifgsm: float = 0.01,
        decay_factor_mifgsm: float = 1.0,
        hyperparam_search_budget: int = 20,
        cv_folds: int = 3,
        data_range: Tuple[float, float] = (-1.0, 1.0),
        attack_name: str = "PRADA_Attack",
        device: Optional[str] = None,
        query_budget: Optional[int] = None, 
        **kwargs 
    ):
        """
        Initialize the PRADA attack.
        Args:
            target_model: Target model
            substitute_model_class: Class of the substitute model
            substitute_model_args: Arguments for the substitute model
            initial_seed_loader: DataLoader for the initial seed data
            num_duplication_rounds: Number of rounds for synthetic data generation
            expansion_factor: Number of synthetic samples to generate per original sample
            epsilon_fgsm: Epsilon for M-I-FGSM attack
            num_iter_fgsm: Number of iterations for M-I-FGSM attack
            alpha_fgsm: Alpha for M-I-FGSM attack
            mifgsm_decay_factor: Decay factor for M-I-FGSM
            hyperparam_search_budget: Number of iterations for hyperparameter search
            cv_folds: Number of folds for cross-validation
            data_range: Range of the input data (min, max)
            attack_name: Name of the attack
            device: Device to use (CPU or GPU)
            query_budget: Total query budget for the attack
            **kwargs: Additional arguments
        """
        super().__init__(
            target_model=target_model,
            attack_name=attack_name,
            substitute_model_class=substitute_model_class,
            substitute_model_args=substitute_model_args,
            initial_seed_loader=initial_seed_loader,
            device=device,
            **kwargs 
        )

        self.num_duplication_rounds = num_duplication_rounds
        self.expansion_factor = expansion_factor
        self.epsilon_mifgsm = epsilon_mifgsm
        self.num_iter_mifgsm = num_iter_mifgsm
        self.alpha_mifgsm = alpha_mifgsm
        self.decay_factor_mifgsm = decay_factor_mifgsm
        self.hyperparam_search_budget = hyperparam_search_budget
        self.cv_folds = cv_folds
        self.data_range = data_range
        
        self.query_budget = query_budget 
        self.queries_used_by_prada = 0 
        self.budget_exhausted_by_prada = False

        self.labeled_dataset: Optional[TensorDataset] = None 
        self.best_hyperparams: Optional[Dict[str, Any]] = None

        target_model_info = self.target_model.get_model_info()
        loss_function_name = target_model_info.get('loss_function', 'CrossEntropyLoss')
        
        if loss_function_name == 'NLLLoss':
            self.substitute_loss_fn = nn.NLLLoss()
        elif loss_function_name == 'CrossEntropyLoss':
            self.substitute_loss_fn = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unsupported loss function: {loss_function_name}. "
                            "PradaAttack is designed for models that output LogSoftmax or Logits.")
        
        self.num_classes = target_model_info.get('output_classes')
        if self.num_classes is None:
            raise ValueError("Could not determine number of classes from target model info.")

        logger.info(f"Initialized {self.attack_name} targeting {target_model_info.get('model_name', 'Unknown')} "
                    f"with substitute {self.substitute_model_class.__name__} on device {self.device}.")
        logger.info(f"Params: Duplication Rounds={num_duplication_rounds}, Expansion Factor={expansion_factor}, "
                    f"FGSM (eps={epsilon_mifgsm}, iter={num_iter_mifgsm}, alpha={alpha_mifgsm}), HP Budget={hyperparam_search_budget}, CV Folds={cv_folds}")
        if self.query_budget is not None:
            logger.info(f"Total Query Budget for attack: {self.query_budget}")


    def _query_target_model_for_labels(self, unlabeled_data_tensor: torch.Tensor) -> Optional[TensorDataset]:
        """
        Queries the target model for labels for a batch of unlabeled data.
        Handles query budget.

        Args:
            unlabeled_data_tensor: Tensor of unlabeled input data (N, C, H, W) or (N, D).
                                   Assumed to be on CPU.

        Returns:
            TensorDataset with (inputs, predicted_labels_from_target) on CPU, or None if budget exhausted.
        """
        if self.budget_exhausted_by_prada:
            logger.info("PRADA Budget: Budget exhausted. Cannot query target model.")
            return None
            
        num_to_query = unlabeled_data_tensor.size(0)
        queries_available_for_prada = float('inf')
        
        if self.query_budget is not None:
            remaining_total_budget = self.query_budget - self.get_query_count() 
            if remaining_total_budget <= 0:
                logger.info("PRADA Budget: Total query budget exhausted based on BaseAttack count. Cannot query.")
                self.budget_exhausted_by_prada = True
                return None
            queries_available_for_prada = remaining_total_budget
        
        if num_to_query > queries_available_for_prada:
            logger.warning(f"PRADA Budget: Attempting to query {num_to_query} samples, "
                          f"but only {queries_available_for_prada} queries remaining in budget. "
                          f"Querying only {queries_available_for_prada} samples.")
            unlabeled_data_tensor = unlabeled_data_tensor[:int(queries_available_for_prada)]
            num_to_query = unlabeled_data_tensor.size(0)
            if num_to_query == 0: return None

        if num_to_query == 0:
            logger.info("PRADA: No data provided to _query_target_model_for_labels.")
            return None

        logger.info(f"PRADA: Querying target model for {num_to_query} labels...")
        start_time = time.time()
        
        if self.distributed_attack_manager:
            predicted_labels, _ = self.query_target_distributed(unlabeled_data_tensor.cpu())
        else:
            predicted_labels, _ = self.query_target(unlabeled_data_tensor.cpu())
        
        self.queries_used_by_prada += num_to_query
        
        if self.query_budget is not None and self.get_query_count() >= self.query_budget:
            logger.info(f"PRADA Budget: Total query budget of {self.query_budget} reached after querying.")
            self.budget_exhausted_by_prada = True

        end_time = time.time()
        logger.info(f"PRADA: Target model querying finished in {end_time - start_time:.2f}s. Got {predicted_labels.size(0)} labels.")
        
        return TensorDataset(unlabeled_data_tensor.cpu(), predicted_labels.cpu())
    
    def _cv_search_objective(self, params: List) -> float:
        """Objective function for Bayesian Optimization (hyperparameter search)."""
        lr = params[0]
        epochs = int(params[1])
        logger.debug(f"  CV evaluating: lr={lr:.6f}, epochs={epochs}")

        if self.labeled_dataset is None or len(self.labeled_dataset) == 0:
             logger.error("Initial labeled dataset not created or empty before CV search.")
             return 0.0 # Return a bad score (0% accuracy means large negative value)

        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        fold_accuracies = []

        temp_model_args_cv = self.substitute_model_args.copy()
        temp_model_args_cv['device'] = str(self.device)

        for fold, (train_idx, val_idx) in enumerate(kf.split(self.labeled_dataset)):
            if len(train_idx) == 0 or len(val_idx) == 0:
                logger.warning(f"Fold {fold+1} has 0 samples in train or val set. Skipping.")
                fold_accuracies.append(0.0) # Bad score for this fold
                continue

            temp_model_cv = self.substitute_model_class(**temp_model_args_cv, resource_manager=self.resource_manager)

            train_subset = Subset(self.labeled_dataset, train_idx)
            val_subset = Subset(self.labeled_dataset, val_idx)

            cv_batch_size = self.substitute_model_args.get('cv_batch_size', 64)
            train_loader = DataLoader(train_subset, batch_size=cv_batch_size, shuffle=True, pin_memory=(self.device.type == 'cuda'))
            val_loader = DataLoader(val_subset, batch_size=cv_batch_size, shuffle=False, pin_memory=(self.device.type == 'cuda'))

            try:
                temp_model_cv.train(train_loader, num_epochs=epochs, verbose=0) # verbose=0 for CV
                accuracy = temp_model_cv.evaluate(val_loader)
                fold_accuracies.append(accuracy)
            except Exception as e:
                 logger.error(f"Error during training/evaluation in CV Fold {fold+1} (lr={lr}, epochs={epochs}): {e}", exc_info=True)
                 fold_accuracies.append(-100.0) # Very bad score on error
            finally:
                del temp_model_cv # Free memory
                if self.device.type == 'cuda': torch.cuda.empty_cache()


        avg_accuracy = np.mean(fold_accuracies) if fold_accuracies else 0.0
        logger.debug(f"  CV result for lr={lr:.6f}, epochs={epochs}: Avg Accuracy = {avg_accuracy:.2f}%")
        return -avg_accuracy # gp_minimize minimizes
    
    def _resolve_hyperparameters(self):
        """Executes Cross-Validation Search with Bayesian Optimization."""
        logger.info("Starting hyperparameter search using Bayesian Optimization...")
        start_time = time.time()

        # Search space for learning rate and epochs
        search_space = [
            SkoptReal(1e-5, 1e-2, prior='log-uniform', name='learning_rate'),
            SkoptInteger(10, 100, name='epochs') # Reduced for faster tests; Paper: 10-320
        ]

        # Take fewer initial points if hyperparam_search_budget is small
        n_initial_points_skopt = min(10, max(1, self.hyperparam_search_budget // 3))

        result = gp_minimize(
            func=self._cv_search_objective,
            dimensions=search_space,
            n_calls=self.hyperparam_search_budget,
            random_state=42,
            n_initial_points=n_initial_points_skopt,
            acq_func="EI" # Expected Improvement
        )
        end_time = time.time()
        logger.info(f"Hyperparameter search finished in {end_time - start_time:.2f} seconds.")

        self.best_hyperparams = {'lr': result.x[0], 'epochs': int(result.x[1])}
        logger.info(f"Best hyperparameters found: LR={self.best_hyperparams['lr']:.6f}, Epochs={self.best_hyperparams['epochs']}")
        logger.info(f"Best average CV accuracy during search: {-result.fun:.2f}%")

    def _create_synthetic_samples_t_rnd(self) -> Optional[torch.Tensor]:
        """Creates synthetic samples using T-RND M-I-FGSM."""
        if self.stolen_model is None or not hasattr(self.stolen_model, 'model'):
            logger.warning("Substitute model (or its nn.Module) not initialized. Cannot create synthetic samples.")
            return None
        if self.labeled_dataset is None or len(self.labeled_dataset) == 0:
            logger.warning("No labeled data available. Cannot create synthetic samples.")
            return None

        logger.info(f"Generating synthetic samples using T-RND M-I-FGSM (eps={self.epsilon_mifgsm}, iter={self.num_iter_mifgsm}, alpha={self.alpha_mifgsm}, k={self.expansion_factor})")
        
        #substitute_nn_model = self.stolen_model.model.to(self.device)
        #substitute_nn_model.eval()

        synthetic_samples_list = []
        current_data_loader = DataLoader(self.labeled_dataset, batch_size=64, shuffle=False)

        adv_example_count = 0
        successful_adv_attacks = 0

        for inputs_cpu, labels_cpu in current_data_loader:
            inputs_device = inputs_cpu.to(self.device) 
            # labels_device = labels_cpu.to(self.device) 

            batch_synthetic_for_this_input_batch = []
            for i in range(inputs_device.size(0)): 
                x_orig_sample = inputs_device[i].unsqueeze(0) # (1, C, H, W)
                y_orig_label_scalar = labels_cpu[i].item()   

                possible_target_classes = [c for c in range(self.num_classes) if c != y_orig_label_scalar]
                if not possible_target_classes: 
                    logger.debug(f"Only one class or no other target possible for sample {i}. Skipping T-RND for this sample.")
                    continue
                
                num_targets_to_generate = min(self.expansion_factor, len(possible_target_classes))
                chosen_target_labels_np = np.random.choice(possible_target_classes, size=num_targets_to_generate, replace=False)
                
                for y_target_scalar in chosen_target_labels_np:
                    target_class_tensor = torch.tensor([y_target_scalar], dtype=torch.long, device=self.device)
                    

                    x_adv_sample = targeted_mifgsm_attack(
                        model=self.stolen_model.model,   
                        loss_fn=self.substitute_loss_fn,
                        x=x_orig_sample,      
                        target_labels=target_class_tensor, 
                        eps=self.epsilon_mifgsm,          
                        alpha=self.alpha_mifgsm,       
                        steps=self.num_iter_mifgsm, 
                        decay=self.decay_factor_mifgsm,
                        data_range=self.data_range,  
                        device=self.device,
                        feature_metadata=self.feature_metadata                
                    )

                    # Get prediction from substitute model for the adversarial example
                    with torch.no_grad():
                        adv_pred, _ = self.stolen_model.predict(x_adv_sample)
                        adv_pred_scalar = adv_pred[0].item()

                        adv_example_count += 1
                        if adv_pred_scalar == y_target_scalar:
                            successful_adv_attacks += 1

                    # Store information about the adversarial example
                    self.store_adversarial_example(
                        original_image=x_orig_sample.squeeze(0),
                        adversarial_image=x_adv_sample.squeeze(0),
                        creation_time_prediction=adv_pred_scalar,
                        original_class=y_orig_label_scalar,
                        target_class=y_target_scalar,
                        epsilon=self.epsilon_mifgsm,
                        num_iterations=self.num_iter_mifgsm
                    )



                    batch_synthetic_for_this_input_batch.append(x_adv_sample.squeeze(0).cpu())
            
            synthetic_samples_list.append(torch.stack(batch_synthetic_for_this_input_batch, dim=0))

        #substitute_nn_model.train() # Zurück in den Train-Modus
        logger.info(f"Generated {len(synthetic_samples_list)} batches of synthetic samples.")
        logger.info(f"Total adversarial examples created: {adv_example_count}, "
                    f"successful attacks: {successful_adv_attacks} ({successful_adv_attacks / adv_example_count * 100:.2f}%)")
        
        if not synthetic_samples_list:
            logger.info("No synthetic samples were generated in this round.")
            return None

        all_synthetic_samples = torch.cat(synthetic_samples_list, dim=0)
        logger.info(f"Generated {all_synthetic_samples.size(0)} synthetic samples in total for this round.")
        return all_synthetic_samples
    
    def _perform_attack(self) -> None:
        """Executes the entire PRADA extraction process."""
        logger.info(f"\n--- Starting PRADA Attack Logic ({self.attack_name}) ---")

        # 1. Initial Data Collection & Labeling
        logger.info("\nStep 1: Initial Data Collection and Labeling...")
        if self.labeled_dataset is None:
            if self.budget_exhausted_by_prada: 
                raise RuntimeError("Query budget (PRADA) exhausted before initial data collection.")
            

            initial_X_list = []
            for x, _ in self.initial_seed_loader: initial_X_list.append(x)
            if not initial_X_list: raise ValueError("Initial seed loader provided no data.")
            initial_X_tensor = torch.cat(initial_X_list, dim=0)

            self.labeled_dataset = self._query_target_model_for_labels(initial_X_tensor)
            if self.labeled_dataset is None or len(self.labeled_dataset) == 0:
                raise RuntimeError("Initial data labeling failed or resulted in 0 samples (possibly due to budget).")
            logger.info(f"Collected initial labeled dataset with {len(self.labeled_dataset)} samples. "
                        f"Total queries used so far (BaseAttack): {self.get_query_count()}")
        else:
            logger.info("Using previously collected initial labeled dataset.")

        # 2. Resolve Hyperparameters
        logger.info("\nStep 2: Resolving Hyperparameters via CV-Search...")
        if self.best_hyperparams is None:
            if self.hyperparam_search_budget > 0:
                self._resolve_hyperparameters()
            else:
                logger.warning("Hyperparameter search skipped (budget 0). Using defaults.")
                self.best_hyperparams = {'lr': 0.001, 'epochs': 30} 
        else:
            logger.info("Using previously resolved hyperparameters.")

        # 3. Initial Training of Substitute Model
        logger.info("\nStep 3: Initial Training of Substitute Model...")
        if len(self.labeled_dataset) > 0:
            initial_train_loader = DataLoader(self.labeled_dataset, 
                                            batch_size=self.substitute_model_args.get('batch_size', 128), 
                                            shuffle=True, pin_memory=(self.device.type == 'cuda'))
            self.stolen_model.train( 
                initial_train_loader,
                num_epochs=self.best_hyperparams['epochs'],
                verbose=1 
            )
            logger.info("Initial training of substitute model complete.")
        else:
            logger.warning("No labeled data available for initial training. Skipping.")


        # 4. Duplication Rounds
        logger.info(f"\nStep 4: Starting {self.num_duplication_rounds} Duplication Rounds...")
        for round_idx in range(self.num_duplication_rounds):
            logger.info(f"\n--- Duplication Round {round_idx + 1}/{self.num_duplication_rounds} ---")
            if self.budget_exhausted_by_prada:
                logger.info("Query budget (PRADA) exhausted. Stopping duplication rounds.")
                break

            # 4a. Create Synthetic Samples
            synthetic_data_unlabeled = self._create_synthetic_samples_t_rnd()
            if synthetic_data_unlabeled is None or synthetic_data_unlabeled.size(0) == 0:
                logger.warning("No synthetic samples generated in this round. Ending duplication rounds.")
                break
            
            # 4b. Label Synthetic Samples
            newly_labeled_synthetic_dataset = self._query_target_model_for_labels(synthetic_data_unlabeled)
            if newly_labeled_synthetic_dataset is None or len(newly_labeled_synthetic_dataset) == 0:
                logger.info("Labeling synthetic samples resulted in 0 new samples (possibly budget). Stopping duplication rounds.")
                break
            
            # 4c. Add to Labeled Set
            logger.info(f"Adding {len(newly_labeled_synthetic_dataset)} newly labeled synthetic samples to dataset.")
            combined_inputs = torch.cat((self.labeled_dataset.tensors[0], newly_labeled_synthetic_dataset.tensors[0]), dim=0)
            combined_labels = torch.cat((self.labeled_dataset.tensors[1], newly_labeled_synthetic_dataset.tensors[1]), dim=0)
            self.labeled_dataset = TensorDataset(combined_inputs, combined_labels)
            logger.info(f"Total labeled dataset size: {len(self.labeled_dataset)}. "
                        f"Total queries (BaseAttack): {self.get_query_count()}")

            # 4d. Retrain Substitute Model
            logger.info("Retraining substitute model with augmented dataset...")
            augmented_train_loader = DataLoader(self.labeled_dataset, 
                                            batch_size=self.substitute_model_args.get('batch_size', 128),
                                            shuffle=True, pin_memory=(self.device.type == 'cuda'))
            self.stolen_model.train(
                augmented_train_loader,
                num_epochs=self.best_hyperparams['epochs'],
                lr=self.best_hyperparams['lr'],
                verbose=0
            )
            logger.info("Retraining complete for this round.")


        logger.info(f"\n--- PRADA Attack Finished ({self.attack_name}) ---")
        if hasattr(self.stolen_model, 'model') and isinstance(self.stolen_model.model, nn.Module):
            self.stolen_model.model.eval()

    def get_attack_info(self) -> Dict[str, Any]:
        """Returns information about the PRADA attack, including hyperparameters."""
        info = super().get_attack_info() 
        
        info['attack_specific_params'] = {
            'num_duplication_rounds': self.num_duplication_rounds,
            'expansion_factor': self.expansion_factor,
            'epsilon_mifgsm': self.epsilon_mifgsm,
            'num_iter_mifgsm': self.num_iter_mifgsm,
            'alpha_mifgsm': self.alpha_mifgsm,
            'decay_factor_mifgsm': self.decay_factor_mifgsm,
            'hyperparam_search_budget': self.hyperparam_search_budget,
            'cv_folds': self.cv_folds,
            'data_range': self.data_range,
            'initial_seed_size': len(self.initial_seed_loader.dataset) if self.initial_seed_loader else 'N/A',
            'query_budget_for_attack': self.query_budget, 
            'queries_used_by_prada_logic': self.queries_used_by_prada,
            'best_hyperparams_found_cv': self.best_hyperparams,
            'budget_exhausted_flag': self.budget_exhausted_by_prada
        }
        return info