"""Linear warm-up + cosine decay learning-rate scheduler."""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
from torch.optim.lr_scheduler import LambdaLR, LRScheduler


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: Dict[str, Any],
    total_epochs: int,
    base_lr: float,
) -> LRScheduler:
    """Create epoch-level LR scheduler supporting warm-up + cosine annealing."""
    name = str(sched_cfg.get("name", "warmup_cosine")).lower()
    warmup_epochs = max(0, int(sched_cfg.get("warmup_epochs", 5)))
    min_lr = float(sched_cfg.get("min_lr", 1e-6))
    min_ratio = min(1.0, max(0.0, min_lr / max(base_lr, 1e-12)))

    if name == "none":
        return LambdaLR(optimizer, lr_lambda=lambda _epoch: 1.0)

    if name in ("warmup_cosine", "cosine"):
        eff_warmup = warmup_epochs if name == "warmup_cosine" else 0

        def _lr_lambda(epoch: int) -> float:
            if eff_warmup > 0 and epoch < eff_warmup:
                return float(epoch + 1) / float(eff_warmup)
            denom = max(1, total_epochs - eff_warmup)
            progress = min(1.0, max(0.0, float(epoch - eff_warmup) / float(denom)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        return LambdaLR(optimizer, lr_lambda=_lr_lambda)

    raise ValueError(f"Unsupported scheduler='{name}'. Choose 'warmup_cosine', 'cosine', or 'none'.")
