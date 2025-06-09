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


def apply_ereno_specific_corrections(
    corrected_x_batch: torch.Tensor,
    feature_metadata: Dict[str, Any],
    device: torch.device
) -> torch.Tensor:
    """
    Applies ERENO/IEC 61850 specific corrections to a batch of data samples
    that have already undergone generic type corrections.

    Args:
        corrected_x_batch: Batch of samples, already type-corrected by
                           apply_tabular_corrections (N, num_features).
        feature_metadata: Dictionary containing at least:
            - 'processed_feature_names': List[str] of all feature names.
            - 'types': List[str] of generic types from apply_tabular_corrections.
        device: The torch device.

    Returns:
        Batch of samples with ERENO-specific corrections.
    """
    if 'processed_feature_names' not in feature_metadata:
        raise ValueError("Feature metadata must contain 'processed_feature_names'.")

    names = feature_metadata['processed_feature_names']
    final_corrected_batch = corrected_x_batch.clone()

    # Helper to find index, returns None if not found
    def get_idx(name: str) -> Optional[int]:
        try:
            return names.index(name)
        except ValueError:
            # logger.warning(f"ERENO-specific corrections: Feature '{name}' not found in processed_feature_names.")
            return None

    # Boolean flags (
    for flag_name in ['cbStatus', 'test', 'ndsCom']:
        idx = get_idx(flag_name)
        if idx is not None:
            final_corrected_batch[:, idx] = (final_corrected_batch[:, idx] >= 0.5).float() 

    # Counter and IDs (positive Integer)
    for counter_name in ['stNum', 'sqNum', 'confRev', 'numDatSetEntries']:
        idx = get_idx(counter_name)
        if idx is not None:
            final_corrected_batch[:, idx] = torch.round(final_corrected_batch[:, idx]) 
            final_corrected_batch[:, idx] = torch.clamp(final_corrected_batch[:, idx], min=0)
            if counter_name == 'numDatSetEntries':
                final_corrected_batch[:, idx] = torch.clamp(final_corrected_batch[:, idx], min=0, max=8) 
            elif counter_name == 'sqNum':
                 final_corrected_batch[:, idx] = torch.clamp(final_corrected_batch[:, idx], min=0, max=65535) 
            elif counter_name == 'stNum':
                 final_corrected_batch[:, idx] = torch.clamp(final_corrected_batch[:, idx], min=0, max=65535)

    # Time-related features
    tal_idx = get_idx('gooseTimeAllowedtoLive')
    if tal_idx is not None:
        final_corrected_batch[:, tal_idx] = torch.round(final_corrected_batch[:, tal_idx]) 
        final_corrected_batch[:, tal_idx] = torch.clamp(final_corrected_batch[:, tal_idx], min=4, max=60000)

    # Length-related features
    MIN_ETH_FRAME_LEN = 60
    MAX_ETH_FRAME_LEN = 1522 
    ETH_HEADER_FOOTER_LEN = 18 
    MIN_GOOSE_PDU_LEN = 30
    GOOSE_PDU_HEADER_LEN_NO_APDU = 26

    frameLen_idx = get_idx('frameLen')
    gooseLen_idx = get_idx('gooseLen')
    apduSize_idx = get_idx('APDUSize')

    if frameLen_idx is not None:
        final_corrected_batch[:, frameLen_idx] = torch.round(final_corrected_batch[:, frameLen_idx])
        final_corrected_batch[:, frameLen_idx] = torch.clamp(final_corrected_batch[:, frameLen_idx], min=MIN_ETH_FRAME_LEN, max=MAX_ETH_FRAME_LEN)

    if gooseLen_idx is not None:
        final_corrected_batch[:, gooseLen_idx] = torch.round(final_corrected_batch[:, gooseLen_idx])
        if frameLen_idx is not None:
            # gooseLen <= frameLen - Ethernet-Overhead 
            max_allowed_gooseLen = final_corrected_batch[:, frameLen_idx] - ETH_HEADER_FOOTER_LEN
            final_corrected_batch[:, gooseLen_idx] = torch.min(final_corrected_batch[:, gooseLen_idx], max_allowed_gooseLen)
        final_corrected_batch[:, gooseLen_idx] = torch.clamp(final_corrected_batch[:, gooseLen_idx], min=MIN_GOOSE_PDU_LEN, max=MAX_ETH_FRAME_LEN - ETH_HEADER_FOOTER_LEN)

    if apduSize_idx is not None:
        final_corrected_batch[:, apduSize_idx] = torch.round(final_corrected_batch[:, apduSize_idx])
        if gooseLen_idx is not None:
            # APDUSize <= gooseLen - GOOSE PDU Header Overhead 
            max_allowed_apduSize = final_corrected_batch[:, gooseLen_idx] - GOOSE_PDU_HEADER_LEN_NO_APDU
            final_corrected_batch[:, apduSize_idx] = torch.min(final_corrected_batch[:, apduSize_idx], max_allowed_apduSize)
        num_ds_entries_idx_temp = get_idx('numDatSetEntries')
        min_apdu = torch.ones_like(final_corrected_batch[:, 0])
        if num_ds_entries_idx_temp is not None:
            min_apdu = (final_corrected_batch[:, num_ds_entries_idx_temp] > 0).float() 

        final_corrected_batch[:, apduSize_idx] = torch.clamp(final_corrected_batch[:, apduSize_idx], min=0) 
        final_corrected_batch[:, apduSize_idx] = torch.max(final_corrected_batch[:, apduSize_idx], min_apdu)

        if gooseLen_idx is not None:
             final_corrected_batch[:, apduSize_idx] = torch.clamp(final_corrected_batch[:, apduSize_idx], max=MAX_ETH_FRAME_LEN - ETH_HEADER_FOOTER_LEN - GOOSE_PDU_HEADER_LEN_NO_APDU)

    # SqNum, StNum
    sqNum_idx = get_idx('SqNum')
    stNum_idx = get_idx('StNum')
    if sqNum_idx is not None: 
        final_corrected_batch[:, sqNum_idx] = torch.clamp(final_corrected_batch[:, sqNum_idx], min=0) 
    if stNum_idx is not None: 
        final_corrected_batch[:, stNum_idx] = torch.clamp(final_corrected_batch[:, stNum_idx], min=0) 

    return final_corrected_batch