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


    # frameLen
    frameLen_idx = get_idx('frameLen')
    if frameLen_idx is not None:
        final_corrected_batch[:, frameLen_idx] = torch.clamp(final_corrected_batch[:, frameLen_idx], min=60, max=1600)

    # gooseTimeAllowedtoLive
    tal_idx = get_idx('gooseTimeAllowedtoLive')
    if tal_idx is not None:
        final_corrected_batch[:, tal_idx] = torch.clamp(final_corrected_batch[:, tal_idx], min=10, max=120000) # 10ms to 120s

    # gooseLen
    gooseLen_idx = get_idx('gooseLen')
    if gooseLen_idx is not None and frameLen_idx is not None:
        # Has to be smaller than frameLen (without. Ethernet-Header)
        # Assumption: Ethernet header (without FCS) is about 14 (Dst/Src MAC, EtherType) + 4 (VLAN) = 18
        # Minimal realistic GOOSE PDU size (e.g. just header) ~ 30-40 bytes?
        max_allowed_gooseLen = final_corrected_batch[:, frameLen_idx] - 18 # Vectorized
        final_corrected_batch[:, gooseLen_idx] = torch.min(final_corrected_batch[:, gooseLen_idx], max_allowed_gooseLen)
        final_corrected_batch[:, gooseLen_idx] = torch.clamp(final_corrected_batch[:, gooseLen_idx], min=30, max=1500)

    # APDUSize
    apduSize_idx = get_idx('APDUSize')
    if apduSize_idx is not None and gooseLen_idx is not None:
        # Already positive_integer
        # Has to be smaller than gooseLen (without GOOSE PDU Header)
        # Assumption GOOSE PDU Header about 26 bytes (gocbRef, timeAllowedToLive, datSet, goID, t, stNum, sqNum, test, confRev, ndsCom, numDatSetEntries)
        # Minimal sensible APDU size is 1 byte for the data
        max_allowed_apduSize = final_corrected_batch[:, gooseLen_idx] - 26 # Vectorized
        final_corrected_batch[:, apduSize_idx] = torch.min(final_corrected_batch[:, apduSize_idx], max_allowed_apduSize)
        final_corrected_batch[:, apduSize_idx] = torch.clamp(final_corrected_batch[:, apduSize_idx], min=1, max=1400) # Absolute Grenzen

    # numDatSetEntries
    numDatSetEntries_idx = get_idx('numDatSetEntries')
    if numDatSetEntries_idx is not None:
        # Already positive_integer
        # Has to be realistic, e.g. not more than APDUSize / min_size_per_entry
        # For now: Clamp to a maximum value.
        final_corrected_batch[:, numDatSetEntries_idx] = torch.clamp(final_corrected_batch[:, numDatSetEntries_idx], min=0, max=64) # Max 64 Einträge (willkürlich)
  

    # cbStatus
    cbStatus_idx = get_idx('cbStatus')
    if cbStatus_idx is not None:
        # Allready integer. IEC 61850-7-2: table 26 – Values for CtlBlk.stVal
        # 0: normal, 1: blocked, 2: test, 3: test/blocked, 4: not-supported
        # Others may exist, but these are common.
        # Simple correction: Round to next valid value or clamp.
        # Here: Clamp to [0, 4] after rounding
        final_corrected_batch[:, cbStatus_idx] = torch.clamp(final_corrected_batch[:, cbStatus_idx], min=0, max=4)

    # confRev
    confRev_idx = get_idx('confRev')
    if confRev_idx is not None:
            # Bereits integer. Sollte >= 0 sein.
        final_corrected_batch[:, confRev_idx] = torch.clamp(final_corrected_batch[:, confRev_idx], min=0)

    # SqNum, StNum
    sqNum_idx = get_idx('SqNum')
    stNum_idx = get_idx('StNum')
    if sqNum_idx is not None: 
        final_corrected_batch[:, sqNum_idx] = torch.clamp(final_corrected_batch[:, sqNum_idx], min=0) 
    if stNum_idx is not None: 
        final_corrected_batch[:, stNum_idx] = torch.clamp(final_corrected_batch[:, stNum_idx], min=0) 

    return final_corrected_batch