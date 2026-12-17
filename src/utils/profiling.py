"""Model parameter, memory, shape, and synthetic throughput profiling utilities."""

from __future__ import annotations

import time
from typing import Any, Dict, Sequence, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_params, trainable_params)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_tensor_and_param_memory_mb(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int, int],
    use_amp: bool = True,
) -> Dict[str, float]:
    """Analytically estimate model parameter, gradient, optimizer, and rough activation memory in MB."""
    total_params, trainable_params = count_parameters(model)
    bytes_per_param = 4.0  # Master weights in FP32
    param_mb = (total_params * bytes_per_param) / (1024**2)
    grad_mb = (trainable_params * bytes_per_param) / (1024**2)
    adamw_state_mb = (trainable_params * 8.0) / (1024**2)  # 2 FP32 moments (m, v)

    b, c, d, h, w = input_shape
    voxel_count = b * d * h * w
    act_bytes = 2.0 if use_amp else 4.0
    input_mb = (voxel_count * c * 4.0) / (1024**2)

    # Heuristic activation estimate across multi-scale 3D feature maps (forward + backward saved tensors)
    # Sum over scales 1, 1/8, 1/64, 1/512 with residual blocks + skip connections (~14x base channels equivalent)
    conv_channels_first = 24
    for module in model.modules():
        if isinstance(module, nn.Conv3d):
            conv_channels_first = module.out_channels
            break
    approx_activation_mb = (voxel_count * conv_channels_first * 18.0 * act_bytes) / (1024**2)

    total_est_mb = param_mb + grad_mb + adamw_state_mb + input_mb + approx_activation_mb
    return {
        "parameters_mb": round(param_mb, 2),
        "gradients_mb": round(grad_mb, 2),
        "optimizer_state_mb": round(adamw_state_mb, 2),
        "input_batch_mb": round(input_mb, 2),
        "estimated_activations_mb": round(approx_activation_mb, 2),
        "estimated_total_training_mb": round(total_est_mb, 2),
    }


def profile_model(
    model: nn.Module,
    patch_size: Sequence[int] = (128, 128, 128),
    batch_size: int = 1,
    in_channels: int = 4,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    run_backward: bool = False,
) -> Dict[str, Any]:
    """Run a single synthetic smoke/profiling pass (never full training) and report shapes, memory, and latency."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    total_params, trainable_params = count_parameters(model)
    input_shape = (int(batch_size), int(in_channels), int(patch_size[0]), int(patch_size[1]), int(patch_size[2]))
    analytic_mem = estimate_tensor_and_param_memory_mb(model, input_shape, use_amp=use_amp)

    model = model.to(device)
    was_training = model.training
    model.train(run_backward)

    x = torch.randn(input_shape, dtype=torch.float32, device=device)
    amp_enabled = bool(use_amp and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    if run_backward:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(x)
            primary_logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            loss = primary_logits.mean()
        loss.backward()
        model.zero_grad(set_to_none=True)
    else:
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(x)
                primary_logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    measured_peak_cuda_mb = None
    if device.type == "cuda":
        measured_peak_cuda_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)

    output_shape = tuple(int(s) for s in primary_logits.shape)
    aux_shapes = (
        [tuple(int(s) for s in t.shape) for t in outputs[1:]]
        if isinstance(outputs, (tuple, list)) and len(outputs) > 1
        else []
    )

    model.train(was_training)

    return {
        "device": str(device),
        "amp_enabled": amp_enabled,
        "run_backward": run_backward,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "input_shape": input_shape,
        "output_shape": output_shape,
        "auxiliary_output_shapes": aux_shapes,
        "forward_duration_ms": round(elapsed_ms, 2),
        "measured_peak_cuda_mb": measured_peak_cuda_mb,
        "analytic_memory_estimates_mb": analytic_mem,
    }
