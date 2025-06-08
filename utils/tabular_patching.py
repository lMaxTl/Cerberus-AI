import torch
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Union

def apply_tabular_corrections(
    perturbed_x_batch: torch.Tensor,
    feature_metadata: Dict[str, Any],
    device: torch.device
) -> torch.Tensor:
    """
    Applies type-specific corrections to a batch of perturbed tabular data samples
    based on feature metadata, as suggested by Cartella et al. (2021).

    Args:
        perturbed_x_batch: Batch of perturbed samples (N, num_features).
        feature_metadata: Dictionary containing:
            - 'types': List of strings indicating feature type.
                       Supported: 'continuous', 'binary' (0/1), 'integer',
                                  'positive_integer', 'positive_float'.
            - 'ohe_groups': Optional list of lists of indices for OHE features.
                            e.g., [[2,3,4], [5,6]] if features 2,3,4 are one group.
                            Each inner list defines one OHE group.
        device: The torch device to perform operations on.

    Returns:
        Corrected batch of samples.
    """
    if not isinstance(perturbed_x_batch, torch.Tensor):
        raise TypeError("perturbed_x_batch must be a PyTorch Tensor.")
    if perturbed_x_batch.ndim != 2:
        raise ValueError("perturbed_x_batch must be 2D (batch_size, num_features).")

    corrected_x_batch = perturbed_x_batch.clone().to(device)
    types = feature_metadata.get('types')
    ohe_groups = feature_metadata.get('ohe_groups', [])

    if not types or len(types) != perturbed_x_batch.shape[1]:
        raise ValueError("Feature 'types' in metadata must match the number of features in data.")

    for i in range(corrected_x_batch.shape[1]): # Iterate over features
        feature_type = types[i]
        if feature_type == 'binary':
            corrected_x_batch[:, i] = (corrected_x_batch[:, i] >= 0.5).float()
        elif feature_type == 'integer':
            corrected_x_batch[:, i] = torch.round(corrected_x_batch[:, i])
        elif feature_type == 'positive_integer':
            corrected_x_batch[:, i] = torch.round(corrected_x_batch[:, i])
            corrected_x_batch[:, i] = torch.clamp(corrected_x_batch[:, i], min=0)
        elif feature_type == 'positive_float':
            corrected_x_batch[:, i] = torch.clamp(corrected_x_batch[:, i], min=0)
        elif feature_type == 'continuous':
            pass
        # else:
            # logger.warning(f"Unknown feature type '{feature_type}' for feature {i}. No correction applied.")


    # Handle OHE groups
    if ohe_groups:
        for group_indices in ohe_groups:
            if not group_indices: continue
            # Ensure indices are valid
            if any(idx < 0 or idx >= corrected_x_batch.shape[1] for idx in group_indices):
                # logger.error(f"Invalid OHE group indices: {group_indices}. Max index: {corrected_x_batch.shape[1]-1}")
                continue

            group_data = corrected_x_batch[:, group_indices] # (batch_size, num_features_in_group)
            
            # Find the index of the max value in each row for this group
            max_val_indices = torch.argmax(group_data, dim=1) # (batch_size,)
            
            # Create a new OHE tensor for this group
            # Corrected way to create new OHE tensor:
            new_ohe_group = F.one_hot(max_val_indices, num_classes=len(group_indices)).float().to(device)

            # Assign back to the original tensor
            corrected_x_batch[:, group_indices] = new_ohe_group
            
    return corrected_x_batch