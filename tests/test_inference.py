"""Unit tests for full-volume sliding-window inference, post-processing, and standalone validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import discover_cases
from src.inference.postprocessing import probabilities_to_discrete_mask
from src.inference.sliding_window import sliding_window_inference_3d
from src.metrics.regions import extract_nested_regions
from src.models.model_factory import build_model
from src.training.validation import ValidationEngine
from src.utils.config import load_all_configs
from tests.conftest import create_synthetic_competition_dataset


def test_sliding_window_reconstructs_arbitrary_volume_dimensions() -> None:
    bundle = load_all_configs("configs")
    model = build_model({**bundle["model"], "base_channels": 8})
    # Non-multiple volume dimensions (e.g., D=21, H=35, W=29) with patch_size=(16, 16, 16)
    vol = torch.randn(4, 21, 35, 29)
    probs = sliding_window_inference_3d(
        model=model,
        volume_cdhw=vol,
        patch_size=(16, 16, 16),
        overlap=0.5,
        sw_batch_size=2,
        blend_mode="gaussian",
        device="cpu",
        use_amp=False,
    )
    assert probs.shape == (4, 21, 35, 29)
    # Probabilities at every single voxel sum to 1.0
    sums = probs.sum(dim=0).numpy()
    assert np.allclose(sums, 1.0, atol=1e-4)


def test_postprocessing_is_configurable_and_preserves_hierarchy() -> None:
    probs = np.zeros((4, 20, 20, 20), dtype=np.float32)
    probs[0] = 0.85
    probs[:, :, :, :] /= probs.sum(axis=0, keepdims=True)

    # Main tumour core + tiny 4-voxel ET speck + tiny 6-voxel low-confidence disconnected WT speck
    probs[:, 5:14, 5:14, 5:14] = np.array([0.05, 0.20, 0.65, 0.10])[:, None, None, None]
    probs[:, 8:10, 8:10, 8:9] = np.array([0.05, 0.15, 0.10, 0.70])[:, None, None, None]  # 4 voxels ET (4 mm3)
    probs[:, 1:3, 1:3, 1:2] = np.array([0.45, 0.05, 0.48, 0.02])[:, None, None, None]  # 4 voxels weak WT (conf 0.55)

    # Disabled by default -> preserves both tiny ET and tiny disconnected WT speck
    raw_mask = probabilities_to_discrete_mask(probs, postproc_cfg={"enabled": False})
    assert np.count_nonzero(raw_mask == 3) == 4
    assert raw_mask[1, 1, 1] == 2

    # Enabled -> reclassifies 4 mm3 ET speck to NCR (1) and removes weak 4 mm3 WT FP speck
    clean_mask = probabilities_to_discrete_mask(
        probs,
        postproc_cfg={
            "enabled": True,
            "replace_tiny_et_with_ncr": True,
            "min_et_volume_mm3": 10.0,
            "remove_small_wt_components": True,
            "min_wt_component_mm3": 20.0,
            "min_wt_component_prob": 0.65,
        },
        spacing_dhw=(1.0, 1.0, 1.0),
    )
    assert np.count_nonzero(clean_mask == 3) == 0
    assert clean_mask[8, 8, 8] == 1  # Preserved inside TC!
    assert clean_mask[1, 1, 1] == 0  # Disconnected low-prob FP suppressed
    _ = extract_nested_regions(clean_mask)


def test_standalone_validation_engine_and_error_visualization(tmp_path: Path) -> None:
    ds_root = tmp_path / "ds"
    create_synthetic_competition_dataset(ds_root, num_train=4, num_test=2, shape_xyz=(32, 32, 24))
    bundle = load_all_configs("configs")
    bundle["data"]["expected_shape"] = [32, 32, 24]
    bundle["inference"]["sliding_window"]["patch_size"] = [16, 16, 16]
    bundle["model"]["base_channels"] = 8

    val_recs, _ = discover_cases(ds_root, bundle["data"], split="train")
    model = build_model(bundle["model"])
    val_out_dir = tmp_path / "val_out"

    engine = ValidationEngine(data_cfg=bundle["data"], inference_cfg=bundle["inference"], device="cpu")
    res = engine.evaluate_records(model, val_records=val_recs[:2], output_dir=val_out_dir, max_visualizations=1)

    assert "competition_score_85" in res["scorecard"]
    assert (val_out_dir / "validation_results.csv").is_file()
    assert (val_out_dir / "validation_scorecard.json").is_file()
    assert (val_out_dir / "validation_report.md").is_file()
    pngs = list((val_out_dir / "error_visualizations").glob("*.png"))
    assert len(pngs) == 1
