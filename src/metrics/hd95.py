"""Exact physical-spacing 95th-percentile Hausdorff Distance (HD95) and normalized score."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure


def _extract_surface_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Extract 1-voxel boundary surface of a 3D binary object (6-connected erosion keeps full surface)."""
    struct = generate_binary_structure(rank=3, connectivity=1)
    eroded = binary_erosion(binary_mask, structure=struct, iterations=1, border_value=0)
    surface = binary_mask & (~eroded)
    # Fallback if single-voxel or thin structure completely erodes (binary_mask & ~0 == binary_mask)
    return surface if np.any(surface) else binary_mask


def compute_hd95_and_score(
    pred_region: np.ndarray,
    gt_region: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> Tuple[float, float]:
    """Compute physical 95th-percentile Hausdorff Distance (mm) and normalized competition score ``S_HD``.

    Official Competition Empty-Region & Normalization Rules
    -------------------------------------------------------
    - Absent from BOTH ground truth and prediction: ``HD95 = 0.0 mm``, ``S_HD = 1.0``
    - Absent from EITHER ONE (false positive on empty GT, or missed non-empty GT): ``HD95 = inf``, ``S_HD = 0.0``
    - Both non-empty:
      Bidirectional surface distances ``d(S_P -> S_G)`` and ``d(S_G -> S_P)`` are evaluated in physical
      millimetres using ``scipy.ndimage.distance_transform_edt(..., sampling=spacing_mm)``, concatenated
      into the symmetric surface-distance distribution (standard MedPy / BraTS HD95 convention), and the
      95th percentile is taken:
      ``S_HD = 1.0 - min(HD95, 100.0) / 100.0``.
    """
    if pred_region.shape != gt_region.shape:
        raise ValueError(f"Shape mismatch in HD95: pred={pred_region.shape} vs gt={gt_region.shape}")
    if len(spacing_mm) != 3 or any(float(s) <= 0.0 for s in spacing_mm):
        raise ValueError(f"Invalid 3D physical voxel spacing: {spacing_mm}")

    p = np.asarray(pred_region, dtype=bool)
    g = np.asarray(gt_region, dtype=bool)

    p_any = bool(np.any(p))
    g_any = bool(np.any(g))

    if not p_any and not g_any:
        return 0.0, 1.0
    if not p_any or not g_any:
        return float("inf"), 0.0

    spacing = tuple(float(s) for s in spacing_mm)
    p_surface = _extract_surface_mask(p)
    g_surface = _extract_surface_mask(g)

    # Crop tight bounding box (+2 voxel margin) around union of P and G to accelerate 3D EDT dramatically
    union_coords = np.argwhere(p | g)
    mins = np.maximum(union_coords.min(axis=0) - 2, 0)
    maxs = np.minimum(union_coords.max(axis=0) + 3, np.array(p.shape))
    sl = tuple(slice(int(lo), int(hi)) for lo, hi in zip(mins, maxs))

    p_surf_crop = p_surface[sl]
    g_surf_crop = g_surface[sl]

    dt_to_g = distance_transform_edt(~g_surf_crop, sampling=spacing)
    dt_to_p = distance_transform_edt(~p_surf_crop, sampling=spacing)

    dists_p_to_g = dt_to_g[p_surf_crop]
    dists_g_to_p = dt_to_p[g_surf_crop]

    all_surface_dists = np.concatenate([dists_p_to_g, dists_g_to_p])
    hd95 = float(np.percentile(all_surface_dists, 95.0))
    s_hd = float(1.0 - min(hd95, 100.0) / 100.0)
    return hd95, s_hd


def compute_hd95_mm(
    pred_region: np.ndarray,
    gt_region: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> float:
    """Return physical HD95 in millimetres (``0.0`` if both empty, ``inf`` if one empty)."""
    hd95, _ = compute_hd95_and_score(pred_region, gt_region, spacing_mm=spacing_mm)
    return hd95


def compute_normalized_hd95_score(
    pred_region: np.ndarray,
    gt_region: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
) -> float:
    """Return normalized HD95 score ``S_HD in [0, 1]``."""
    _, s_hd = compute_hd95_and_score(pred_region, gt_region, spacing_mm=spacing_mm)
    return s_hd
