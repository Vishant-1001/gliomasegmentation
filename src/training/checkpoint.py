"""Atomic checkpoint saving, best-score protection, EMA tracking, and full state recovery."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn

from src.utils.seed import capture_rng_state, restore_rng_state


class ModelEMA:
    """Lightweight Exponential Moving Average of model parameters (stored on CPU or same device)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.module = copy.deepcopy(model)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for ema_p, src_p in zip(self.module.parameters(), model.parameters()):
            ema_p.data.mul_(d).add_(src_p.detach().data.to(ema_p.device), alpha=1.0 - d)
        for ema_b, src_b in zip(self.module.buffers(), model.buffers()):
            ema_b.data.copy_(src_b.detach().data.to(ema_b.device))

    def state_dict(self) -> Dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.module.load_state_dict(state)


class CheckpointManager:
    """Manages ``latest.pt`` (for interrupted Kaggle session recovery) and ``best.pt`` (never overwritten
    unless the new validation score strictly exceeds ``best_score``).

    Uses atomic write-then-replace so an unexpected Kaggle kernel kill mid-write never corrupts an existing
    checkpoint file.
    """

    def __init__(self, checkpoint_dir: Union[str, Path] = "outputs/checkpoints") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.latest_path = self.checkpoint_dir / "latest.pt"
        self.best_path = self.checkpoint_dir / "best.pt"
        self.best_score: float = float("-inf")
        self.best_epoch: int = -1

    @staticmethod
    def _atomic_save(payload: Dict[str, Any], target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)

    def save(
        self,
        epoch: int,
        global_step: int,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        scaler: Optional[torch.amp.GradScaler],
        ema: Optional[ModelEMA],
        config_bundle: Dict[str, Any],
        val_score: Optional[float] = None,
        val_summary: Optional[Dict[str, Any]] = None,
        save_latest: bool = True,
    ) -> Dict[str, Any]:
        is_new_best = False
        if val_score is not None and float(val_score) > self.best_score:
            self.best_score = float(val_score)
            self.best_epoch = int(epoch)
            is_new_best = True

        payload: Dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_score": float(self.best_score),
            "best_epoch": int(self.best_epoch),
            "val_score": float(val_score) if val_score is not None else None,
            "val_summary": val_summary,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": capture_rng_state(),
            "config_bundle": copy.deepcopy(config_bundle),
        }

        if save_latest:
            self._atomic_save(payload, self.latest_path)

        if is_new_best:
            self._atomic_save(payload, self.best_path)

        return {
            "saved_latest": save_latest,
            "is_new_best": is_new_best,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "latest_path": str(self.latest_path),
            "best_path": str(self.best_path),
        }

    def load(
        self,
        checkpoint_path: Union[str, Path],
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[torch.amp.GradScaler] = None,
        ema: Optional[ModelEMA] = None,
        restore_rng: bool = True,
        prefer_ema_for_eval: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, Any]:
        """Restore training or inference state from ``checkpoint_path``."""
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")

        map_loc = torch.device(device) if device is not None else "cpu"
        ckpt = torch.load(path, map_location=map_loc, weights_only=False)

        if prefer_ema_for_eval and ckpt.get("ema_state_dict") is not None:
            model.load_state_dict(ckpt["ema_state_dict"])
        else:
            model.load_state_dict(ckpt["model_state_dict"])

        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.load_state_dict(ckpt["ema_state_dict"])

        if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        if scaler is not None and ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])

        if restore_rng and ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])

        self.best_score = float(ckpt.get("best_score", float("-inf")))
        self.best_epoch = int(ckpt.get("best_epoch", -1))

        return {
            "epoch": int(ckpt.get("epoch", 0)),
            "global_step": int(ckpt.get("global_step", 0)),
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "val_score": ckpt.get("val_score"),
            "config_bundle": ckpt.get("config_bundle", {}),
        }
