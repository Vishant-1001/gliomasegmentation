"""Nested glioma region extraction, anatomical hierarchy verification, and binary Dice."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


ALLOWED_LABELS = (0, 1, 2, 3)


def validate_label_encoding(mask: np.ndarray, allowed_labels: Sequence[int] = ALLOWED_LABELS) -> None:
    """Verify that ``mask`` is a 3D integer/discrete array containing only ``{0, 1, 2, 3}``."""
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D segmentation mask, got shape={mask.shape}")
    if not np.all(np.isfinite(mask)):
        raise ValueError("Segmentation mask contains NaN or Inf values.")

    if np.issubdtype(mask.dtype, np.floating):
        rounded = np.rint(mask)
        if not np.allclose(mask, rounded, atol=1e-5):
            raise ValueError("Segmentation mask contains non-integer floating-point values.")
        uniq = set(np.unique(rounded.astype(np.int64)).tolist())
    else:
        uniq = set(np.unique(mask).tolist())

    allowed = set(int(x) for x in allowed_labels)
    invalid = uniq - allowed
    if invalid:
        raise ValueError(f"Invalid label encoding detected: {sorted(invalid)}. Allowed labels: {sorted(allowed)}")


def extract_nested_regions(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Derive WT (1+2+3), TC (1+3), and ET (3) boolean masks and assert ``ET <= TC <= WT``."""
    validate_label_encoding(mask)
    m = np.rint(mask).astype(np.int32, copy=False) if np.issubdtype(mask.dtype, np.floating) else mask

    et = m == 3
    tc = (m == 1) | et
    wt = (m == 2) | tc

    # Guaranteed by construction from mutually exclusive labels {0,1,2,3}, verified explicitly:
    assert np.all(et <= tc) and np.all(tc <= wt), "Anatomical hierarchy violation: ET subseteq TC subseteq WT failed!"
    return {"WT": wt, "TC": tc, "ET": et}


def compute_binary_dice(pred_region: np.ndarray, gt_region: np.ndarray) -> float:
    """Compute exact competition regional Dice with explicit empty-region rules:
    - Both empty -> 1.0
    - Exactly one empty -> 0.0
    - Both non-empty -> ``2 * |P & G| / (|P| + |G|)``
    """
    if pred_region.shape != gt_region.shape:
        raise ValueError(f"Shape mismatch in Dice: pred={pred_region.shape} vs gt={gt_region.shape}")

    p = np.asarray(pred_region, dtype=bool)
    g = np.asarray(gt_region, dtype=bool)
    p_sum = int(np.count_nonzero(p))
    g_sum = int(np.count_nonzero(g))

    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0

    inter = int(np.count_nonzero(p & g))
    return float((2.0 * inter) / (p_sum + g_sum))
