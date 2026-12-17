"""Lesion-wise sensitivity (10 pts) and False-Positive physical volume control (10 pts)."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.ndimage import generate_binary_structure, label as cc_label


def _connectivity_structure_3d(connectivity: int = 26) -> np.ndarray:
    """Map standard 3D voxel connectivity (6, 18, or 26) to ``scipy.ndimage`` structuring element."""
    if connectivity == 6:
        return generate_binary_structure(rank=3, connectivity=1)
    if connectivity == 18:
        return generate_binary_structure(rank=3, connectivity=2)
    if connectivity == 26:
        return generate_binary_structure(rank=3, connectivity=3)
    raise ValueError(f"Unsupported 3D connectivity={connectivity}. Choose 6, 18, or 26.")


def compute_lesion_wise_sensitivity(
    pred_wt: np.ndarray,
    gt_wt: np.ndarray,
    connectivity: int = 26,
) -> Tuple[float, Dict[str, int]]:
    """Compute Lesion-Wise Sensitivity on the Whole Tumour (WT) mask.

    Definition (Part VI, Section 27):
    - Each separate connected component in the ground-truth WT mask counts as one lesion.
    - Calculate the proportion of ground-truth lesions overlapped (at least 1 shared voxel) by predictions.
    - Edge case: if ground-truth WT has 0 lesions, sensitivity is 1.0 if prediction is also empty, else 0.0
      (note: false positives are additionally penalized by False-Positive Volume; if GT has 0 lesions, there
      are 0 GT lesions to miss so convention treats vacuous sensitivity as 1.0).
    """
    if pred_wt.shape != gt_wt.shape:
        raise ValueError(f"Shape mismatch: pred_wt={pred_wt.shape} vs gt_wt={gt_wt.shape}")

    p = np.asarray(pred_wt, dtype=bool)
    g = np.asarray(gt_wt, dtype=bool)
    struct = _connectivity_structure_3d(connectivity)

    gt_labeled, n_gt_lesions = cc_label(g, structure=struct)
    if n_gt_lesions == 0:
        return 1.0, {"gt_lesions": 0, "detected_lesions": 0}

    # Fast vectorized overlap lookup: unique non-zero GT component labels covered by predicted WT mask
    overlapped_ids = np.unique(gt_labeled[p])
    overlapped_ids = overlapped_ids[overlapped_ids > 0]
    detected = int(len(overlapped_ids))

    sensitivity = float(detected / n_gt_lesions)
    return sensitivity, {"gt_lesions": int(n_gt_lesions), "detected_lesions": detected}


def compute_false_positive_volume_cm3(
    pred_wt: np.ndarray,
    gt_wt: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    connectivity: int = 26,
) -> Tuple[float, float, Dict[str, int]]:
    """Compute physical volume (in cm³) of predicted WT components that do NOT overlap any GT lesion,
    and its 10-point competition score:
    ``FP_points = 10 * max(0, 1 - FP_volume_cm3 / 10.0)`` (normalized score ``S_FP in [0, 1]``).

    Conversion: ``1 cm³ = 1000 mm³``.
    """
    if pred_wt.shape != gt_wt.shape:
        raise ValueError(f"Shape mismatch: pred_wt={pred_wt.shape} vs gt_wt={gt_wt.shape}")
    if len(spacing_mm) != 3 or any(float(s) <= 0.0 for s in spacing_mm):
        raise ValueError(f"Invalid physical spacing: {spacing_mm}")

    p = np.asarray(pred_wt, dtype=bool)
    g = np.asarray(gt_wt, dtype=bool)
    voxel_vol_mm3 = float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2])

    struct = _connectivity_structure_3d(connectivity)
    pred_labeled, n_pred_components = cc_label(p, structure=struct)

    if n_pred_components == 0:
        return 0.0, 10.0, {"pred_components": 0, "fp_components": 0, "fp_voxels": 0}

    # Predicted component IDs that touch at least one ground-truth WT voxel
    true_pos_comp_ids = set(np.unique(pred_labeled[g]).tolist())
    true_pos_comp_ids.discard(0)

    comp_counts = np.bincount(pred_labeled.ravel())  # index 0 is background
    fp_voxels = 0
    fp_components = 0
    for comp_id in range(1, n_pred_components + 1):
        if comp_id not in true_pos_comp_ids:
            fp_components += 1
            fp_voxels += int(comp_counts[comp_id])

    fp_volume_cm3 = float((fp_voxels * voxel_vol_mm3) / 1000.0)
    fp_points = float(10.0 * max(0.0, 1.0 - (fp_volume_cm3 / 10.0)))

    return fp_volume_cm3, fp_points, {
        "pred_components": int(n_pred_components),
        "fp_components": int(fp_components),
        "fp_voxels": int(fp_voxels),
    }
