"""AdamW optimizer builder with clean weight-decay parameter grouping (excluding norms and biases)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, opt_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Instantiate AdamW without applying weight decay to 1D normalization scales or biases."""
    name = str(opt_cfg.get("name", "adamw")).lower()
    lr = float(opt_cfg.get("lr", 3e-4))
    wd = float(opt_cfg.get("weight_decay", 1e-4))
    betas_raw = opt_cfg.get("betas", [0.9, 0.999])
    betas = (float(betas_raw[0]), float(betas_raw[1]))
    eps = float(opt_cfg.get("eps", 1e-8))

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []

    for param_name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or param_name.endswith(".bias") or "norm" in param_name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": wd},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.99))
        return torch.optim.SGD(groups, lr=lr, momentum=momentum, nesterov=True)
    raise ValueError(f"Unsupported optimizer='{name}'. Choose 'adamw' or 'sgd'.")
