"""Unit tests for dataset discovery, integrity audit, preprocessing, augmentation, and patient splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.augmentation import MultimodalAugmentor3D
from src.data.dataset import (
    GliomaVolumeDataset,
    discover_cases,
    discover_dataset_root,
    run_dataset_integrity_audit,
)
from src.data.preprocessing import preprocess_multimodal_volume
from src.data.sampling import create_patient_level_split
from src.utils.config import load_all_configs
from tests.conftest import create_synthetic_competition_dataset


def test_dataset_discovery_audit_and_dataloader_shapes(tmp_path: Path) -> None:
    ds_root = tmp_path / "kaggle_input" / "pixels-to-prognosis-r2"
    ids = create_synthetic_competition_dataset(ds_root, num_train=6, num_test=3, shape_xyz=(32, 32, 24))

    discovered = discover_dataset_root(search_roots=[tmp_path / "kaggle_input"])
    assert discovered == ds_root.resolve()

    bundle = load_all_configs("configs")
    data_cfg = bundle["data"]
    data_cfg["expected_train_cases"] = 6
    data_cfg["expected_test_cases"] = 3
    data_cfg["expected_shape"] = [32, 32, 24]
    data_cfg["patch_size"] = [16, 16, 16]

    audit_dir = tmp_path / "audit_out"
    audit = run_dataset_integrity_audit(discovered, data_cfg=data_cfg, output_dir=audit_dir)
    assert audit["audit_passed"] is True, f"Audit failed unexpectedly: {audit['exceptions']}"
    assert (audit_dir / "dataset_audit.json").is_file()
    assert (audit_dir / "dataset_integrity_report.md").is_file()
    assert (audit_dir / "patient_statistics.csv").is_file()
    assert (audit_dir / "class_distribution.csv").is_file()

    # Patient-level split verification (zero train/val leakage)
    stats_df = pd.read_csv(audit_dir / "patient_statistics.csv")
    train_stats = stats_df[stats_df["split"] == "train"]
    split = create_patient_level_split(ids["train_ids"], patient_stats_df=train_stats, val_fraction=0.33, seed=42)
    assert len(set(split["train_ids"]) & set(split["val_ids"])) == 0
    assert len(split["train_ids"]) + len(split["val_ids"]) == 6

    # Dataset patch loading & full-volume loading
    train_recs, errs = discover_cases(discovered, data_cfg, split="train")
    assert errs == []
    ds_patch = GliomaVolumeDataset(train_recs, data_cfg=data_cfg, mode="train_patch", seed=42)
    sample = ds_patch[0]
    assert sample["image"].shape == (4, 16, 16, 16)
    assert sample["mask"].shape == (16, 16, 16)
    assert set(np.unique(sample["mask"].numpy()).tolist()).issubset({0, 1, 2, 3})

    ds_full = GliomaVolumeDataset(train_recs, data_cfg=data_cfg, mode="full_volume")
    full_sample = ds_full[0]
    assert full_sample["image"].shape == (4, 24, 32, 32)  # DHW from XYZ (32, 32, 24)
    assert full_sample["mask"].shape == (24, 32, 32)


def test_foreground_preprocessing_keeps_zero_background_unbiased() -> None:
    vol = np.zeros((4, 16, 16, 16), dtype=np.float32)
    vol[:, 4:12, 4:12, 4:12] = np.linspace(50.0, 150.0, num=8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)

    norm, fg_mask = preprocess_multimodal_volume(vol)
    assert norm.shape == vol.shape
    # Exterior background remains exact zero
    assert np.all(norm[:, ~fg_mask] == 0.0)
    # Foreground has zero mean and unit variance per modality
    for c in range(4):
        fg_vals = norm[c][fg_mask]
        assert float(fg_vals.mean()) == pytest.approx(0.0, abs=1e-4)
        assert float(fg_vals.std()) == pytest.approx(1.0, abs=1e-2)


def test_augmentation_preserves_discrete_labels_and_can_be_disabled() -> None:
    rng = np.random.default_rng(99)
    img = rng.normal(size=(4, 16, 16, 16)).astype(np.float32)
    mask = np.zeros((16, 16, 16), dtype=np.uint8)
    mask[4:12, 4:12, 4:12] = 2
    mask[6:10, 6:10, 6:10] = 3

    aug_off = MultimodalAugmentor3D({"enabled": False})
    img_off, msk_off = aug_off(img, mask, rng=rng)
    assert np.array_equal(img_off, img)
    assert np.array_equal(msk_off, mask)

    aug_on = MultimodalAugmentor3D(
        {
            "enabled": True,
            "flip_prob": 1.0,
            "rotate90_prob": 1.0,
            "small_rotation_prob": 1.0,
            "scale_prob": 1.0,
            "intensity_scale_prob": 1.0,
            "intensity_shift_prob": 1.0,
            "gamma_prob": 1.0,
            "gaussian_noise_prob": 1.0,
        }
    )
    img_on, msk_on = aug_on(img, mask, rng=rng)
    assert img_on.shape == img.shape
    assert msk_on is not None and msk_on.shape == mask.shape
    assert set(np.unique(msk_on).tolist()).issubset({0, 1, 2, 3})
