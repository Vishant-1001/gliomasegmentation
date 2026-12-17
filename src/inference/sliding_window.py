"""Memory-efficient 3D sliding-window inference with overlapping Gaussian importance blending."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@lru_cache(maxsize=8)
def build_gaussian_importance_map(
    patch_size: Tuple[int, int, int],
    sigma_scale: float = 0.125,
) -> np.ndarray:
    """Construct a smooth 3D Gaussian importance window peaking at patch center and decaying toward edges.

    Eliminates visible grid stitching artifacts where overlapping 3D CNN patch predictions meet.
    """
    coords = []
    for length in patch_size:
        center = (length - 1) / 2.0
        sigma = max(1.0, length * sigma_scale)
        axis_grid = np.arange(length, dtype=np.float32) - center
        g1d = np.exp(-0.5 * (axis_grid / sigma) ** 2)
        coords.append(g1d)

    g3d = coords[0][:, None, None] * coords[1][None, :, None] * coords[2][None, None, :]
    g3d = g3d / max(float(g3d.max()), 1e-8)
    # Clamp tiny boundary weights above 1e-4 so division by accumulated weight sum is strictly stable
    return np.clip(g3d, a_min=1e-4, a_max=1.0).astype(np.float32)


def compute_scan_intervals(
    volume_shape: Tuple[int, int, int],
    patch_size: Tuple[int, int, int],
    overlap: float = 0.5,
) -> List[Tuple[int, int, int]]:
    """Generate deterministic 3D patch start coordinates covering every voxel of ``volume_shape``."""
    starts_per_dim: List[List[int]] = []
    for v_len, p_len in zip(volume_shape, patch_size):
        if v_len <= p_len:
            starts_per_dim.append([0])
            continue
        step = max(1, int(round(p_len * (1.0 - overlap))))
        positions = list(range(0, v_len - p_len, step))
        if not positions or positions[-1] != (v_len - p_len):
            positions.append(v_len - p_len)
        starts_per_dim.append(positions)

    coords: List[Tuple[int, int, int]] = []
    for z in starts_per_dim[0]:
        for y in starts_per_dim[1]:
            for x in starts_per_dim[2]:
                coords.append((z, y, x))
    return coords


@torch.no_grad()
def sliding_window_inference_3d(
    model: nn.Module,
    volume_cdhw: torch.Tensor,
    patch_size: Sequence[int] = (128, 128, 128),
    num_classes: int = 4,
    overlap: float = 0.5,
    sw_batch_size: int = 2,
    blend_mode: str = "gaussian",
    sigma_scale: float = 0.125,
    use_amp: bool = True,
    device: Optional[torch.device | str] = None,
    tta_flips: Optional[Sequence[Sequence[int]]] = None,
) -> torch.Tensor:
    """Reconstruct full-volume class probabilities ``(num_classes, D, H, W)`` on CPU cleanly without GPU OOM.

    Memory Design:
    - Full input ``volume_cdhw`` ``(C, D, H, W)`` and full output accumulator ``(num_classes, D, H, W)``
      reside in CPU FP32 memory (~140 MB), while only ``sw_batch_size`` patches ``(B_sw, C, pD, pH, pW)``
      are transferred to GPU at a time.
    """
    if volume_cdhw.ndim == 5:
        if volume_cdhw.shape[0] != 1:
            raise ValueError("sliding_window_inference_3d processes one 3D patient volume at a time.")
        vol = volume_cdhw.squeeze(0)
    elif volume_cdhw.ndim == 4:
        vol = volume_cdhw
    else:
        raise ValueError(f"Expected 4D (C, D, H, W) or 5D (1, C, D, H, W), got {tuple(volume_cdhw.shape)}")

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    else:
        device = torch.device(device)

    was_training = model.training
    model.eval()

    c, orig_d, orig_h, orig_w = vol.shape
    p_d, p_h, p_w = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])

    pad_d = max(0, p_d - orig_d)
    pad_h = max(0, p_h - orig_h)
    pad_w = max(0, p_w - orig_w)
    d0, d1 = pad_d // 2, pad_d - pad_d // 2
    h0, h1 = pad_h // 2, pad_h - pad_h // 2
    w0, w1 = pad_w // 2, pad_w - pad_w // 2

    vol_cpu = vol.detach().cpu().float()
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol_cpu = F.pad(vol_cpu, (w0, w1, h0, h1, d0, d1), mode="constant", value=0.0)

    _, pad_D, pad_H, pad_W = vol_cpu.shape
    coords = compute_scan_intervals((pad_D, pad_H, pad_W), (p_d, p_h, p_w), overlap=overlap)

    if blend_mode == "gaussian":
        w_np = build_gaussian_importance_map((p_d, p_h, p_w), sigma_scale=sigma_scale)
        importance_cpu = torch.from_numpy(w_np)
    elif blend_mode == "constant":
        importance_cpu = torch.ones((p_d, p_h, p_w), dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported blend_mode='{blend_mode}'. Choose 'gaussian' or 'constant'.")

    prob_accum = torch.zeros((num_classes, pad_D, pad_H, pad_W), dtype=torch.float32)
    weight_accum = torch.zeros((1, pad_D, pad_H, pad_W), dtype=torch.float32)

    amp_enabled = bool(use_amp and device.type == "cuda")
    flips = list(tta_flips) if tta_flips else []

    for start_idx in range(0, len(coords), max(1, int(sw_batch_size))):
        batch_coords = coords[start_idx : start_idx + max(1, int(sw_batch_size))]
        patches = torch.stack(
            [vol_cpu[:, z : z + p_d, y : y + p_h, x : x + p_w] for (z, y, x) in batch_coords],
            dim=0,
        ).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            raw_out = model(patches)
            logits = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
        probs = F.softmax(logits.float(), dim=1)

        if flips:
            for flip_axes in flips:
                # Spatial axes in 5D (B, C, D, H, W) are offset by +2 from (0, 1, 2)
                dims_5d = [int(a) + 2 for a in flip_axes]
                flipped_in = torch.flip(patches, dims=dims_5d)
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    f_out = model(flipped_in)
                    f_logits = f_out[0] if isinstance(f_out, (tuple, list)) else f_out
                f_probs = torch.flip(F.softmax(f_logits.float(), dim=1), dims=dims_5d)
                probs = probs + f_probs
            probs = probs / float(1 + len(flips))

        probs_cpu = probs.cpu()
        for b_i, (z, y, x) in enumerate(batch_coords):
            prob_accum[:, z : z + p_d, y : y + p_h, x : x + p_w] += probs_cpu[b_i] * importance_cpu.unsqueeze(0)
            weight_accum[:, z : z + p_d, y : y + p_h, x : x + p_w] += importance_cpu.unsqueeze(0)

    full_probs = prob_accum / weight_accum.clamp_min(1e-8)
    cropped_probs = full_probs[:, d0 : d0 + orig_d, h0 : h0 + orig_h, w0 : w0 + orig_w].contiguous()

    model.train(was_training)
    return cropped_probs
