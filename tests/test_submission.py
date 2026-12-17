"""Unit tests for end-to-end test prediction export, flat ZIP packaging, and submission integrity verification."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.inference.predictor import generate_test_predictions_and_package, verify_submission_zip
from src.models.model_factory import build_model
from src.utils.config import load_all_configs
from tests.conftest import create_synthetic_competition_dataset


def test_end_to_end_test_prediction_export_and_zip_verification(tmp_path: Path) -> None:
    ds_root = tmp_path / "comp_ds"
    ids = create_synthetic_competition_dataset(ds_root, num_train=4, num_test=3, shape_xyz=(32, 32, 24))

    bundle = load_all_configs("configs")
    bundle["model"]["base_channels"] = 8
    bundle["data"]["expected_test_cases"] = 3
    bundle["data"]["expected_shape"] = [32, 32, 24]
    bundle["inference"]["sliding_window"]["patch_size"] = [16, 16, 16]
    bundle["inference"]["submission"]["expected_test_count"] = 3
    bundle["inference"]["submission"]["expected_shape"] = [32, 32, 24]
    bundle["inference"]["submission"]["predictions_dir"] = str(tmp_path / "preds")
    bundle["inference"]["submission"]["zip_path"] = str(tmp_path / "submission.zip")

    model = build_model(bundle["model"])
    report = generate_test_predictions_and_package(
        model=model,
        dataset_root=ds_root,
        data_cfg=bundle["data"],
        inference_cfg=bundle["inference"],
        device="cpu",
        expected_test_count=3,
    )
    assert report["valid"] is True
    assert report["file_count"] == 3

    # Verify negatively: nested directory inside ZIP is immediately caught and rejected
    bad_zip = tmp_path / "bad_nested.zip"
    pred_files = sorted((tmp_path / "preds").glob("*.nii.gz"))
    with zipfile.ZipFile(bad_zip, "w") as zf:
        for f in pred_files:
            zf.write(f, arcname=f"subdir/{f.name}")

    bad_check = verify_submission_zip(bad_zip, expected_case_ids=ids["test_ids"], expected_shape_xyz=(32, 32, 24))
    assert bad_check["valid"] is False
    assert any("Subdirectory" in err for err in bad_check["errors"])
