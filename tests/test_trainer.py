"""Unit tests for GliomaTrainer 1-epoch smoke step, interruption checkpoint resume, and GPU budget tracker."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.dataset import discover_cases
from src.training.trainer import GliomaTrainer
from src.utils.config import load_all_configs
from tests.conftest import create_synthetic_competition_dataset


def test_trainer_one_epoch_checkpoint_resume_and_budget_guard(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds_train"
    create_synthetic_competition_dataset(ds_root, num_train=4, num_test=2, shape_xyz=(32, 32, 24))

    bundle = load_all_configs("configs")
    bundle["model"]["base_channels"] = 8
    bundle["data"]["expected_shape"] = [32, 32, 24]
    bundle["data"]["patch_size"] = [16, 16, 16]
    bundle["data"]["patches_per_volume"] = 1
    bundle["data"]["dataloader"]["batch_size"] = 2
    bundle["data"]["dataloader"]["num_workers"] = 0
    bundle["inference"]["sliding_window"]["patch_size"] = [16, 16, 16]
    bundle["training"]["training"]["epochs"] = 2
    bundle["training"]["training"]["val_interval_epochs"] = 1
    bundle["training"]["training"]["grad_accum_steps"] = 1

    out_dir = tmp_path / "run_out"
    bundle["training"]["checkpoint"]["dir"] = str(out_dir / "checkpoints")
    bundle["training"]["budget"]["ledger_path"] = str(out_dir / "logs" / "ledger.jsonl")

    recs, errs = discover_cases(ds_root, bundle["data"], split="train")
    assert errs == []

    # Run 1 epoch only (simulating an interrupted Kaggle session)
    trainer1 = GliomaTrainer(
        config_bundle=bundle,
        train_records=recs[:2],
        val_records=recs[2:3],
        device="cpu",
        output_dir=out_dir,
    )
    summary1 = trainer1.fit(max_epochs_override=1)
    assert summary1["epochs_completed"] == 1
    assert Path(summary1["latest_checkpoint"]).is_file()
    assert Path(summary1["best_checkpoint"]).is_file()

    # Resume in a brand-new GliomaTrainer instance up to epoch 2
    trainer2 = GliomaTrainer(
        config_bundle=bundle,
        train_records=recs[:2],
        val_records=recs[2:3],
        device="cpu",
        output_dir=out_dir,
    )
    resume_meta = trainer2.resume_from_checkpoint(summary1["latest_checkpoint"])
    assert resume_meta["epoch"] == 0
    assert trainer2.start_epoch == 1

    summary2 = trainer2.fit(max_epochs_override=2)
    assert summary2["epochs_completed"] == 1  # Completed remaining epoch 1 -> target 2
    assert (out_dir / "logs" / "ledger.jsonl").is_file()
