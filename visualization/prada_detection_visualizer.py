import logging
import numpy as np
from typing import Dict, Any, Optional, List, Tuple

from visualization.detection_visualizer import DetectionVisualizer 
from core.registry import visualizer_registry
from attacks.interfaces.attack_interface import AttackInterface
from defenses.interfaces.defense_interface import DefenseInterface 
from defenses.prada_defense import PradaDefense 

logger = logging.getLogger(__name__)

@visualizer_registry.register('prada_detection_visualizer')
class PradaDetectionVisualizer(DetectionVisualizer):
    """
    Specialized visualizer for PRADA defense, particularly for
    plotting D_min distributions across different experiment phases.
    """

    def __init__(self, output_dir: str = './visualizations', **kwargs):
        super().__init__(output_dir=output_dir, **kwargs)
        logger.info("Initialized PradaDetectionVisualizer")

    def plot_prada_dmin_phase_distributions(
        self,
        experiment_results: Dict[str, Any],
        attack_instance: Optional[AttackInterface],
        defense_instance: DefenseInterface,
        num_groups_to_plot: int = 4,
        plot_title_override: Optional[str] = None,
        **kwargs
    ) -> Optional[str]:
        """
        Plots D_min distributions for PRADA across dynamically identified phases.

        Args:
            experiment_results: The full results dictionary from ExperimentRunner.
            attack_instance: The attack instance for naming.
            defense_instance: The PRADA defense instance.
            num_groups_to_plot: How many groups the plot_l2_distance_distributions expects.
            plot_title_override: Optional title for the plot.
            **kwargs: Additional arguments for plot_l2_distance_distributions.

        Returns:
            Path to the saved plot or None.
        """
        if not isinstance(defense_instance, PradaDefense):
            raise ValueError("Defense instance must be of type PradaDefense.")

        logger.info("Preparing PRADA D_min phase distribution plot dynamically...")
        plot_data_groups = []
        
        benign_phases_data = []
        attack_phase_data = None
        

        sorted_executed_phases = []
        if 'phases_execution_order' in experiment_results: 
            for phase_name in experiment_results['phases_execution_order']:
                if phase_name in experiment_results['phases']:
                    sorted_executed_phases.append((phase_name, experiment_results['phases'][phase_name]))
        else: 
            raise ValueError("Experiment results do not contain 'phases_execution_order'. Cannot determine phase order.")


        for phase_name, phase_data in sorted_executed_phases:
            phase_type = phase_data.get('type')
            d_values = phase_data.get('defense_metrics', {}).get('prada_d_values_at_phase_end', [])
            
            label_prefix = phase_name.replace("_", " ").title()

            if phase_type == 'benign_simulation':
                benign_phases_data.append(
                    (np.array(d_values) if d_values else np.array([]), 
                     f"{label_prefix} (Benign)")
                )
            elif phase_type == 'attack':
                attack_label = f"{label_prefix} ({attack_instance.get_attack_info().get('attack_name', 'Attack') if attack_instance else 'Attack'})"
                attack_phase_data = (np.array(d_values) if d_values else np.array([]), attack_label)


        if benign_phases_data:
            plot_data_groups.append(benign_phases_data[0])
        
        if attack_phase_data:
            plot_data_groups.append(attack_phase_data)
        
        if len(benign_phases_data) > 1:
            if attack_phase_data or len(benign_phases_data) >= 2 :
                 plot_data_groups.append(benign_phases_data[-1])


        defense_stats = defense_instance.get_stats()
        overall_d_values_from_defense = defense_stats.get('prada_collected_d_values_global_D', [])
        if overall_d_values_from_defense:
            plot_data_groups.append((np.array(overall_d_values_from_defense), "All Monitored Queries (Live)"))
        else:
            plot_data_groups.append((np.array([]), "All Monitored Queries (No Data)"))
            

        valid_plot_data_groups = [group for group in plot_data_groups if group[0].size > 0 or group[1].endswith("(No Data)")]
        
        if not any(group[0].size > 0 for group in valid_plot_data_groups) :
             raise ValueError("No valid data groups found for PRADA D_min distributions.")

        final_plot_groups = []
        if valid_plot_data_groups:
            if len(valid_plot_data_groups) > num_groups_to_plot:
                logger.warning(f"More than {num_groups_to_plot} data groups for D_min plot ({len(valid_plot_data_groups)} found). Using first {num_groups_to_plot}.")
                final_plot_groups = valid_plot_data_groups[:num_groups_to_plot]
            else:
                final_plot_groups = valid_plot_data_groups
                if final_plot_groups: 
                    while len(final_plot_groups) < num_groups_to_plot:
                        final_plot_groups.append((np.array([]), f"Empty Slot {len(final_plot_groups) + 1}"))
        

        if len(final_plot_groups) != num_groups_to_plot:
            if len(final_plot_groups) > 0:
                 logger.warning(f"Attempting to plot {len(final_plot_groups)} groups, but plot function expects {num_groups_to_plot}. Plot might be incomplete or fail.")
            else: 
                raise ValueError("No valid data groups found for PRADA D_min distributions.")


        try:
            default_title = f"{defense_instance.defense_name} D_min Distributions"
            plot_title_to_use = plot_title_override if plot_title_override else default_title
            
            filename = f'{defense_instance.defense_name.replace(" ", "_").lower()}_dmin_phase_distributions.png'

            return self.plot_l2_prada_distance_distributions(
                data_groups=final_plot_groups,
                plot_title=plot_title_to_use,
                filename=filename,
                **kwargs
            )
        except ValueError as ve: 
            raise ValueError(f"Error in plotting PRADA D_min distributions: {ve}")
        except Exception as e_dist_plot:
            raise RuntimeError(f"Unexpected error while plotting PRADA D_min distributions: {e_dist_plot}")