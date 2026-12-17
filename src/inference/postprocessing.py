"""Configurable, anatomy-preserving post-processing for 4-class glioma predictions."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy.ndimage import generate_binary_structure, label as cc_label

from src.metrics.regions import extract_nested_regions


def _get_struct(connectivity: int = 26) -> np.ndarray:
    if connectivity == 6:
        return generate_binary_structure(rank=3, connectivity=1)
    if connectivity == 18:
        return generate_binary_structure(rank=3, connectivity=2)
    if connectivity == 26:
        return generate_binary_structure(rank=3, connectivity=3)
    raise ValueError(f"Unsupported connectivity={connectivity}")


def probabilities_to_discrete_mask(
    probs_cdhw: np.ndarray,
    postproc_cfg: Optional[Dict[str, Any]] = None,
    spacing_dhw: Sequence[float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Convert ``(4, D, H, W)`` class probabilities into mutually exclusive ``{0, 1, 2, 3}`` uint8 mask.

    Guarantees:
    - Every operation is strictly controlled via ``postproc_cfg`` (disabled by default so small true
      lesions are never blindly deleted without validation evidence).
    - Output strictly satisfies ``ET subseteq TC subseteq WT`` by mutually exclusive integer construction.
    """
    if probs_cdhw.ndim != 4 or probs_cdhw.shape[0] != 4:
        raise ValueError(f"Expected (4, D, H, W) probability volume, got shape={probs_cdhw.shape}")

    cfg = postproc_cfg or {}
    mask = np.argmax(probs_cdhw, axis=0).astype(np.uint8)

    if not bool(cfg.get("enabled", False)):
        # Verify anatomical hierarchy invariant before returning
        _ = extract_nested_regions(mask)
        return mask

    voxel_vol_mm3 = float(spacing_dhw[0]) * float(spacing_dhw[1]) * float(spacing_dhw[2])

    # 1. Optional ET probability threshold refinement
    et_thresh = cfg.get("et_prob_threshold", None)
    if et_thresh is not None:
        thresh = float(et_thresh)
        et_prob = probs_cdhw[3]
        # Promote high-confidence ET voxels inside predicted tumour core/WT; demote weak ET voxels to NCR (1)
        demote = (mask == 3) & (et_prob < thresh)
        mask[demote] = 1
        promote = (mask > 0) & (et_prob >= thresh)
        mask[promote] = 3

    # 2. Optional tiny-ET -> NCR relabelling (protects 25-point ET score on empty-ET patients without losing TC/WT)
    if bool(cfg.get("replace_tiny_et_with_ncr", False)):
        min_et_mm3 = float(cfg.get("min_et_volume_mm3", 15.0))
        et_voxels = int(np.count_nonzero(mask == 3))
        if 0 < et_voxels and (et_voxels * voxel_vol_mm3) < min_et_mm3:
            mask[mask == 3] = 1

    # 3. Optional low-confidence small disconnected WT false-positive component suppression
    if bool(cfg.get("remove_small_wt_components", False)):
        min_wt_mm3 = float(cfg.get("min_wt_component_mm3", 50.0))
        min_wt_prob = float(cfg.get("min_wt_component_prob", 0.60))
        conn = int(cfg.get("connectivity", 26))

        wt_binary = mask > 0
        labeled, n_comp = cc_label(wt_binary, structure=_get_struct(conn))
        if n_comp > 0:
            wt_prob_map = 1.0 - probs_cdhw[0]
            counts = np.bincount(labeled.ravel())
            for comp_id in range(1, n_comp + 1):
                comp_vol_mm3 = float(counts[comp_id]) * voxel_vol_mm3
                if comp_vol_mm3 < min_wt_mm3:
                    comp_mask = labeled == comp_id
                    mean_conf = float(wt_prob_map[comp_mask].mean())
                    if mean_conf < min_wt_prob:
                        mask[comp_mask] = 0

    _ = extract_nested_regions(mask)
    return mask
