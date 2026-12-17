"""Complete 3D segmentation training engine with AMP, gradient accumulation, EMA, checkpoint recovery,
and strict 9.0 T4 GPU-hour budget protection.

IMPORTANT: Importing or instantiating ``GliomaTrainer`` NEVER starts training.
Full training begins only when ``trainer.fit()`` is explicitly invoked by the user.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from src.data.dataset import CaseRecord, GliomaVolumeDataset, build_dataloader
from src.losses.loss_factory import build_loss
from src.models.model_factory import build_model
from src.training.checkpoint import CheckpointManager, ModelEMA
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.validation import ValidationEngine
from src.utils.logging import GPUBudgetTracker, detect_gpu_environment, setup_logger
from src.utils.seed import seed_everything


class GliomaTrainer:
    """Orchestrates reproducible training from random initialization under competition constraints."""

    def __init__(
        self,
        config_bundle: Dict[str, Any],
        train_records: Sequence[CaseRecord],
        val_records: Optional[Sequence[CaseRecord]] = None,
        device: Optional[torch.device | str] = None,
        output_dir: Union[str, Path] = "outputs",
    ) -> None:
        self.config_bundle = config_bundle
        self.model_cfg = config_bundle["model"]
        self.data_cfg = config_bundle["data"]
        self.train_cfg = config_bundle["training"]
        self.inf_cfg = config_bundle["inference"]

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("glioma_trainer", log_file=self.output_dir / "logs" / "training.log")

        seed = int(self.train_cfg.get("seed", 42))
        deterministic = bool(self.train_cfg.get("deterministic", False))
        seed_everything(seed=seed, deterministic=deterministic)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = build_model(self.model_cfg).to(self.device)
        self.criterion = build_loss(
            self.train_cfg.get("loss", {}),
            num_classes=int(self.model_cfg.get("num_classes", 4)),
            deep_supervision=bool(self.model_cfg.get("deep_supervision", True)),
        ).to(self.device)

        self.optimizer = build_optimizer(self.model, self.train_cfg.get("optimizer", {}))
        loop_cfg = self.train_cfg.get("training", {})
        self.total_epochs = int(loop_cfg.get("epochs", 80))
        base_lr = float(self.train_cfg.get("optimizer", {}).get("lr", 3e-4))
        self.scheduler = build_scheduler(
            self.optimizer,
            self.train_cfg.get("scheduler", {}),
            total_epochs=self.total_epochs,
            base_lr=base_lr,
        )

        self.amp_enabled = bool(loop_cfg.get("use_amp", True) and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.use_ema = bool(loop_cfg.get("use_ema", True))
        self.ema = ModelEMA(self.model, decay=float(loop_cfg.get("ema_decay", 0.995))) if self.use_ema else None

        self.grad_accum_steps = max(1, int(loop_cfg.get("grad_accum_steps", 2)))
        self.grad_clip_norm = float(loop_cfg.get("grad_clip_norm", 1.0))
        self.val_interval = max(1, int(loop_cfg.get("val_interval_epochs", 5)))
        patience_raw = loop_cfg.get("early_stopping_patience", 25)
        self.early_stopping_patience = int(patience_raw) if patience_raw is not None else 0

        ckpt_dir = self.train_cfg.get("checkpoint", {}).get("dir", str(self.output_dir / "checkpoints"))
        self.checkpoint_mgr = CheckpointManager(checkpoint_dir=ckpt_dir)

        budget_cfg = self.train_cfg.get("budget", {})
        self.budget_tracker = GPUBudgetTracker(
            ledger_path=budget_cfg.get("ledger_path", str(self.output_dir / "logs" / "experiment_ledger.jsonl")),
            max_gpu_hours=float(budget_cfg.get("max_t4_gpu_hours", 9.0)),
            soft_warning_hours=float(budget_cfg.get("soft_warning_hours", 7.5)),
            auto_stop_hours=float(budget_cfg.get("auto_stop_hours", 8.5)),
            count_all_allocated_gpus=bool(budget_cfg.get("count_all_allocated_gpus", True)),
        )

        self.train_dataset = GliomaVolumeDataset(records=train_records, data_cfg=self.data_cfg, mode="train_patch", seed=seed)
        self.train_loader = build_dataloader(self.train_dataset, data_cfg=self.data_cfg, is_train=True)
        self.val_records = list(val_records) if val_records is not None else []
        self.val_engine = ValidationEngine(data_cfg=self.data_cfg, inference_cfg=self.inf_cfg, device=self.device)

        self.start_epoch = 0
        self.global_step = 0

    def resume_from_checkpoint(self, checkpoint_path: Union[str, Path]) -> Dict[str, Any]:
        """Restore complete experiment state so an interrupted Kaggle session continues seamlessly."""
        info = self.checkpoint_mgr.load(
            checkpoint_path=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            ema=self.ema,
            restore_rng=True,
            device=self.device,
        )
        self.start_epoch = int(info["epoch"]) + 1
        self.global_step = int(info["global_step"])
        self.logger.info(
            "Resumed from %s at epoch %d (best_score=%.4f at epoch %d)",
            checkpoint_path,
            self.start_epoch,
            info["best_score"],
            info["best_epoch"],
        )
        return info

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """Run a single epoch of patch-based training."""
        self.model.train()
        self.train_dataset.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        num_batches = len(self.train_loader)
        t0 = time.perf_counter()

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                outputs = self.model(images)
                raw_loss = self.criterion(outputs, masks)
                scaled_loss = raw_loss / float(self.grad_accum_steps)

            if not torch.isfinite(raw_loss):
                raise FloatingPointError(
                    f"Non-finite training loss ({raw_loss.item()}) at epoch={epoch}, batch={batch_idx}."
                )

            self.scaler.scale(scaled_loss).backward()
            running_loss += float(raw_loss.detach().item())

            is_update_step = ((batch_idx + 1) % self.grad_accum_steps == 0) or ((batch_idx + 1) == num_batches)
            if is_update_step:
                if self.grad_clip_norm > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip_norm)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1

                if self.ema is not None:
                    self.ema.update(self.model)

        mean_loss = running_loss / max(1, num_batches)
        elapsed_sec = time.perf_counter() - t0
        current_lr = float(self.optimizer.param_groups[0]["lr"])
        return {
            "train_loss": round(mean_loss, 5),
            "lr": current_lr,
            "epoch_duration_sec": round(elapsed_sec, 2),
        }

    def _append_epoch_csv(self, row: Dict[str, Any], scorecard: Optional[Dict[str, Any]]) -> None:
        """Append one row per epoch to logs/training_log.csv (flushed immediately; survives disconnects)."""
        import csv

        mm = (scorecard or {}).get("mean_metrics", {})
        pts = (scorecard or {}).get("points_breakdown", {})
        out = {
            "epoch": row["epoch"] + 1,
            "train_loss": row["train_loss"],
            "val_loss": "",  # validation is sliding-window metric evaluation; a validation loss is not computed
            "wt_dice": mm.get("wt_dice", ""),
            "tc_dice": mm.get("tc_dice", ""),
            "et_dice": mm.get("et_dice", ""),
            "wt_hd95_mm": mm.get("wt_hd95_mm_finite_mean", ""),
            "tc_hd95_mm": mm.get("tc_hd95_mm_finite_mean", ""),
            "et_hd95_mm": mm.get("et_hd95_mm_finite_mean", ""),
            "lesion_sensitivity": mm.get("lesion_sensitivity", ""),
            "fp_volume_cm3": mm.get("fp_volume_cm3", ""),
            "et_points_25": pts.get("et_points_25", ""),
            "composite_score_85": row["val_competition_score_85"] if row["val_competition_score_85"] is not None else "",
            "is_new_best": row["is_new_best"],
            "lr": row["lr"],
            "seed": int(self.train_cfg.get("seed", 42)),
            "epoch_duration_sec": row["epoch_duration_sec"],
            "cumulative_gpu_hours": row["cumulative_gpu_hours"],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        path = self.output_dir / "logs" / "training_log.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out.keys()))
            if new:
                writer.writeheader()
            writer.writerow(out)

    def fit(self, max_epochs_override: Optional[int] = None) -> Dict[str, Any]:
        """Execute the full training loop (only called when manually launched on Kaggle)."""
        env = detect_gpu_environment()
        if env["device_count"] > 1:
            self.logger.warning(
                "WARNING: %d GPUs detected! Multi-GPU sessions burn %dx T4 GPU-hours per wall-clock hour. "
                "Prefer single T4 allocation unless DataParallel/DDP is intentionally desired.",
                env["device_count"],
                env["device_count"],
            )

        pre_status = self.budget_tracker.check_status()
        if pre_status["should_auto_stop"]:
            raise RuntimeError(
                f"Training aborted before launch: cumulative GPU usage ({pre_status['total_gpu_hours']}h) "
                f"already reached auto_stop_hours ({self.budget_tracker.auto_stop_hours}h)."
            )

        target_epochs = int(max_epochs_override) if max_epochs_override is not None else self.total_epochs
        self.budget_tracker.start_session(
            phase="training",
            metadata={"start_epoch": self.start_epoch, "target_epochs": target_epochs, "gpu_env": env},
        )

        history: List[Dict[str, Any]] = []
        epochs_since_improvement = 0
        stopped_reason = "completed_all_epochs"

        try:
            for epoch in range(self.start_epoch, target_epochs):
                train_stats = self.train_one_epoch(epoch)
                self.scheduler.step()

                should_validate = (
                    len(self.val_records) > 0
                    and (((epoch + 1) % self.val_interval == 0) or (epoch + 1 == target_epochs))
                )

                val_score: Optional[float] = None
                val_scorecard: Optional[Dict[str, Any]] = None
                if should_validate:
                    eval_model = self.ema.module if self.ema is not None else self.model
                    val_out = self.val_engine.evaluate_records(
                        model=eval_model,
                        val_records=self.val_records,
                        output_dir=self.output_dir / "validation",
                        max_visualizations=3 if (epoch + 1 == target_epochs) else 0,
                    )
                    val_scorecard = val_out["scorecard"]
                    val_score = float(val_scorecard["competition_score_85"])

                ckpt_info = self.checkpoint_mgr.save(
                    epoch=epoch,
                    global_step=self.global_step,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    ema=self.ema,
                    config_bundle=self.config_bundle,
                    val_score=val_score,
                    val_summary=val_scorecard,
                    save_latest=bool(self.train_cfg.get("checkpoint", {}).get("save_every_epoch", True)),
                )

                if val_score is not None:
                    if ckpt_info["is_new_best"]:
                        epochs_since_improvement = 0
                    else:
                        epochs_since_improvement += self.val_interval

                budget_status = self.budget_tracker.check_status()
                row = {
                    "epoch": epoch,
                    **train_stats,
                    "val_competition_score_85": val_score,
                    "is_new_best": ckpt_info["is_new_best"],
                    "best_score_85": self.checkpoint_mgr.best_score,
                    "cumulative_gpu_hours": budget_status["total_gpu_hours"],
                }
                history.append(row)
                self._append_epoch_csv(row, val_scorecard)

                self.logger.info(
                    "Epoch [%03d/%03d] loss=%.4f lr=%.2e time=%.1fs val_score=%s best=%.2f gpu_hrs=%.3f/%.1f",
                    epoch + 1,
                    target_epochs,
                    train_stats["train_loss"],
                    train_stats["lr"],
                    train_stats["epoch_duration_sec"],
                    f"{val_score:.3f}" if val_score is not None else "skip",
                    self.checkpoint_mgr.best_score if self.checkpoint_mgr.best_epoch >= 0 else 0.0,
                    budget_status["total_gpu_hours"],
                    self.budget_tracker.max_gpu_hours,
                )

                if budget_status["soft_warning_triggered"]:
                    self.logger.warning(
                        "GPU BUDGET WARNING: %.3f / %.1f T4 GPU-hours consumed (%.3f h remaining).",
                        budget_status["total_gpu_hours"],
                        self.budget_tracker.max_gpu_hours,
                        budget_status["remaining_gpu_hours"],
                    )

                if budget_status["should_auto_stop"]:
                    self.logger.warning(
                        "Auto-stopping gracefully at %.3f GPU-hours to preserve reserve budget for final test inference.",
                        budget_status["total_gpu_hours"],
                    )
                    stopped_reason = "gpu_budget_auto_stop"
                    break

                if self.early_stopping_patience > 0 and epochs_since_improvement >= self.early_stopping_patience:
                    self.logger.info(
                        "Early stopping triggered after %d epochs without validation improvement.",
                        epochs_since_improvement,
                    )
                    stopped_reason = "early_stopping"
                    break
        finally:
            ledger_end = self.budget_tracker.end_session(
                phase="training",
                summary={
                    "stopped_reason": stopped_reason,
                    "best_score": self.checkpoint_mgr.best_score,
                    "best_epoch": self.checkpoint_mgr.best_epoch,
                },
            )

        hist_path = self.output_dir / "logs" / "training_history.json"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        with hist_path.open("w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)

        return {
            "stopped_reason": stopped_reason,
            "epochs_completed": len(history),
            "best_score_85": self.checkpoint_mgr.best_score,
            "best_epoch": self.checkpoint_mgr.best_epoch,
            "latest_checkpoint": str(self.checkpoint_mgr.latest_path),
            "best_checkpoint": str(self.checkpoint_mgr.best_path),
            "budget_summary": ledger_end,
            "history": history,
        }
