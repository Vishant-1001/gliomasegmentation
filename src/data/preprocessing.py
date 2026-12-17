"""Identical train/inference modality-specific MRI intensity preprocessing."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


def preprocess_modality_volume(
    volume: np.ndarray,
    nonzero_mask: bool = True,
    percentile_clip: Optional[Sequence[float]] = (0.5, 99.5),
    normalize_mode: str = "zscore",
    keep_background_zero: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    """Normalize a single 3D MRI modality volume without background zero-inflation bias.

    Why foreground-only z-score?
    Skull-stripped brain MRIs typically have >75% zero background voxels. Computing mean and std
    over the full cube severely skews mean downward and couples normalized contrast to brain-to-FOV
    ratio. Computing statistics strictly over ``volume != 0`` stabilizes tissue intensities across scanners.
    """
    arr = np.asarray(volume, dtype=np.float32).copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("MRI volume contains NaN or Inf values.")

    if nonzero_mask:
        fg_mask = np.abs(arr) > 0.0
    else:
        fg_mask = np.ones_like(arr, dtype=bool)

    if not np.any(fg_mask):
        # Edge case: completely blank volume (flagged by integrity audit, handled safely without division by zero)
        return np.zeros_like(arr, dtype=np.float32)

    fg_values = arr[fg_mask]

    if percentile_clip is not None and len(percentile_clip) == 2:
        low_p, high_p = float(percentile_clip[0]), float(percentile_clip[1])
        lo, hi = np.percentile(fg_values, [low_p, high_p])
        if hi > lo:
            fg_values = np.clip(fg_values, lo, hi)
            arr[fg_mask] = fg_values

    if normalize_mode == "zscore":
        mean = float(fg_values.mean())
        std = float(fg_values.std())
        denom = std if std > eps else 1.0
        arr[fg_mask] = (fg_values - mean) / denom
    elif normalize_mode == "minmax":
        vmin = float(fg_values.min())
        vmax = float(fg_values.max())
        denom = (vmax - vmin) if (vmax - vmin) > eps else 1.0
        arr[fg_mask] = (fg_values - vmin) / denom
    elif normalize_mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported normalize_mode='{normalize_mode}'. Expected 'zscore', 'minmax', or 'none'.")

    if nonzero_mask and keep_background_zero:
        arr[~fg_mask] = 0.0

    return arr.astype(np.float32, copy=False)


def preprocess_multimodal_volume(
    modalities_cdhw: np.ndarray,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess a 4-channel ``(4, D, H, W)`` MRI stack identically for training and inference.

    Returns
    -------
    normalized : np.ndarray
        ``float32`` array of shape ``(4, D, H, W)``.
    brain_foreground_mask : np.ndarray
        ``bool`` union mask ``(D, H, W)`` indicating voxels non-zero in at least one modality.
    """
    if modalities_cdhw.ndim != 4:
        raise ValueError(f"Expected 4D multimodal array (C, D, H, W), got shape={modalities_cdhw.shape}")

    cfg = config or {}
    nonzero_mask = bool(cfg.get("nonzero_mask", True))
    percentile_clip = cfg.get("percentile_clip", [0.5, 99.5])
    normalize_mode = str(cfg.get("normalize_mode", "zscore"))
    keep_background_zero = bool(cfg.get("keep_background_zero", True))
    eps = float(cfg.get("eps", 1e-6))

    brain_mask = np.any(np.abs(modalities_cdhw) > 0.0, axis=0)
    out = np.empty_like(modalities_cdhw, dtype=np.float32)

    for ch in range(modalities_cdhw.shape[0]):
        out[ch] = preprocess_modality_volume(
            modalities_cdhw[ch],
            nonzero_mask=nonzero_mask,
            percentile_clip=percentile_clip,
            normalize_mode=normalize_mode,
            keep_background_zero=keep_background_zero,
            eps=eps,
        )

    return out, brain_mask
