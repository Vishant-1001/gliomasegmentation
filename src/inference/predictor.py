"""End-to-end test-set volumetric predictor, NIfTI exporter, ZIP packager, and submission auditor."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

from src.data.dataset import CaseRecord, GliomaVolumeDataset, discover_cases
from src.data.geometry import inspect_nifti_geometry, restore_original_geometry, save_prediction_nifti
from src.inference.postprocessing import probabilities_to_discrete_mask
from src.inference.sliding_window import sliding_window_inference_3d
from src.metrics.regions import extract_nested_regions, validate_label_encoding


def predict_single_case(
    model: nn.Module,
    sample: Dict[str, Any],
    inference_cfg: Dict[str, Any],
    device: torch.device | str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run sliding-window inference + post-processing for a single patient sample from ``GliomaVolumeDataset``.

    Returns ``(mask_dhw, probs_cdhw)`` reconstructed to the patient's exact original spatial dimensions.
    """
    sw_cfg = inference_cfg.get("sliding_window", {})
    pp_cfg = inference_cfg.get("postprocessing", {})

    image_cdhw: torch.Tensor = sample["image"]
    spacing_dhw = tuple(float(x) for x in sample["spacing_dhw"].tolist())

    probs_tensor = sliding_window_inference_3d(
        model=model,
        volume_cdhw=image_cdhw,
        patch_size=tuple(int(x) for x in sw_cfg.get("patch_size", [128, 128, 128])),
        num_classes=4,
        overlap=float(sw_cfg.get("overlap", 0.5)),
        sw_batch_size=int(sw_cfg.get("sw_batch_size", 2)),
        blend_mode=str(sw_cfg.get("blend_mode", "gaussian")),
        sigma_scale=float(sw_cfg.get("sigma_scale", 0.125)),
        use_amp=bool(sw_cfg.get("use_amp", True)),
        device=device,
        tta_flips=sw_cfg.get("tta_flips", []),
    )
    probs_np = probs_tensor.numpy()

    if bool(sample.get("resampled", False)):
        orig_dhw = tuple(int(x) for x in sample["original_shape_dhw"].tolist())
        meta = {"resampled": True, "original_shape": orig_dhw}
        probs_np = restore_original_geometry(probs_np, resample_meta=meta, is_mask=False)
        # Re-normalize across classes after interpolation
        denom = np.clip(probs_np.sum(axis=0, keepdims=True), 1e-8, None)
        probs_np = probs_np / denom

    mask_dhw = probabilities_to_discrete_mask(probs_np, postproc_cfg=pp_cfg, spacing_dhw=spacing_dhw)
    return mask_dhw, probs_np


def generate_test_predictions_and_package(
    model: nn.Module,
    dataset_root: Union[str, Path],
    data_cfg: Dict[str, Any],
    inference_cfg: Dict[str, Any],
    device: Optional[torch.device | str] = None,
    expected_test_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Run inference over all test cases from ``test_case_ids.csv``, export ``<case_id>.nii.gz``,
    build flat root ``submission.zip``, and verify every competition packaging rule.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = model.to(device)
    model.eval()

    test_records, disc_errors = discover_cases(dataset_root, data_cfg, split="test")
    if disc_errors:
        raise RuntimeError(f"Test dataset discovery reported errors: {disc_errors}")

    sub_cfg = inference_cfg.get("submission", {})
    exp_count = (
        int(expected_test_count)
        if expected_test_count is not None
        else int(sub_cfg.get("expected_test_count", data_cfg.get("expected_test_cases", 115)))
    )
    if len(test_records) != exp_count:
        raise ValueError(f"Expected exactly {exp_count} test cases, discovered {len(test_records)}.")

    # Double-check zero mask leakage in test records
    for rec in test_records:
        if rec.mask_path is not None:
            raise RuntimeError(f"Test case {rec.case_id} unexpectedly contains a mask_path!")

    test_ds = GliomaVolumeDataset(records=test_records, data_cfg=data_cfg, mode="full_volume")
    pred_dir = Path(sub_cfg.get("predictions_dir", "outputs/predictions"))
    pred_dir.mkdir(parents=True, exist_ok=True)
    zip_path = Path(sub_cfg.get("zip_path", "outputs/submission.zip"))
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    exported_files: List[Path] = []
    expected_ids: List[str] = [r.case_id for r in test_records]
    ref_map: Dict[str, str] = {r.case_id: r.modality_paths[data_cfg.get("modalities", ["t1"])[0]] for r in test_records}

    for idx in range(len(test_ds)):
        sample = test_ds[idx]
        case_id = str(sample["case_id"])
        mask_dhw, _ = predict_single_case(model, sample, inference_cfg=inference_cfg, device=device)

        out_file = pred_dir / f"{case_id}.nii.gz"
        save_prediction_nifti(
            mask_dhw=mask_dhw,
            reference_nifti_path=sample["reference_nifti_path"],
            output_path=out_file,
            expected_labels=(0, 1, 2, 3),
        )
        exported_files.append(out_file)

    package_flat_submission_zip(exported_files, zip_path=zip_path)

    expected_shape_xyz = tuple(int(x) for x in sub_cfg.get("expected_shape", data_cfg.get("expected_shape", [240, 240, 155])))
    verification = verify_submission_zip(
        zip_path=zip_path,
        expected_case_ids=expected_ids,
        reference_nifti_map=ref_map,
        expected_shape_xyz=expected_shape_xyz,
    )
    if not verification["valid"]:
        raise RuntimeError(f"Submission integrity check FAILED: {verification['errors']}")

    return verification


def package_flat_submission_zip(nifti_files: Sequence[Union[str, Path]], zip_path: Union[str, Path]) -> Path:
    """Package ``<case_id>.nii.gz`` files at the root of ``zip_path`` with NO subdirectories."""
    dest = Path(zip_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    seen_names: set[str] = set()
    with zipfile.ZipFile(dest, mode="w", compression=zipfile.ZIP_STORED) as zf:
        # Note: .nii.gz files are already gzip-compressed, so ZIP_STORED writes cleanly without double-compression overhead
        for fpath in sorted(Path(p) for p in nifti_files):
            arcname = fpath.name
            if "/" in arcname or "\\" in arcname:
                raise ValueError(f"Invalid archive member name containing directory separator: {arcname}")
            if arcname in seen_names:
                raise ValueError(f"Duplicate filename while packaging submission ZIP: {arcname}")
            seen_names.add(arcname)
            zf.write(fpath, arcname=arcname)
    return dest


def verify_submission_zip(
    zip_path: Union[str, Path],
    expected_case_ids: Sequence[str],
    reference_nifti_map: Optional[Dict[str, str]] = None,
    expected_shape_xyz: Optional[Sequence[int]] = (240, 240, 155),
) -> Dict[str, Any]:
    """Exhaustively audit a generated ``submission.zip`` against all Section 37 competition rules:
    1. Exact expected file count (115 in official test set).
    2. Flat ZIP root structure (zero subdirectories, zero extra files).
    3. Exact ``<case_id>.nii.gz`` filename match for every ID in ``test_case_ids.csv``.
    4. Valid NIfTI structure, exact ``240 x 240 x 155`` dimensions, exact reference affine & orientation.
    5. Integer labels strictly in ``{0, 1, 2, 3}`` and valid ``ET <= TC <= WT`` hierarchy.
    """
    zpath = Path(zip_path)
    errors: List[str] = []
    if not zpath.is_file():
        return {"valid": False, "zip_path": str(zpath), "file_count": 0, "errors": [f"ZIP file not found: {zpath}"]}

    expected_filenames = {f"{cid}.nii.gz" for cid in expected_case_ids}
    checked_count = 0

    import tempfile

    with zipfile.ZipFile(zpath, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            errors.append(f"Corrupted ZIP member CRC: {bad_member}")

        infos = zf.infolist()
        names = [info.filename for info in infos]

        for name in names:
            if "/" in name or "\\" in name or name.endswith("/"):
                errors.append(f"Subdirectory or nested path prohibited in submission ZIP: '{name}'")

        actual_set = set(names)
        if len(names) != len(actual_set):
            errors.append("Duplicate entries detected inside ZIP archive.")

        if len(names) != len(expected_case_ids):
            errors.append(f"File count mismatch: ZIP has {len(names)} files, expected {len(expected_case_ids)}.")

        missing = sorted(expected_filenames - actual_set)
        extra = sorted(actual_set - expected_filenames)
        if missing:
            errors.append(f"Missing expected prediction files ({len(missing)}): {missing[:10]}")
        if extra:
            errors.append(f"Unexpected extra files in ZIP ({len(extra)}): {extra[:10]}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            for cid in expected_case_ids:
                fname = f"{cid}.nii.gz"
                if fname not in actual_set:
                    continue
                extracted = Path(zf.extract(fname, path=tmp_root))
                try:
                    pred_geom = inspect_nifti_geometry(extracted)
                    if expected_shape_xyz is not None and pred_geom.shape_xyz != tuple(int(x) for x in expected_shape_xyz):
                        errors.append(f"[{fname}] Shape {pred_geom.shape_xyz} != expected {tuple(expected_shape_xyz)}")

                    if reference_nifti_map and cid in reference_nifti_map:
                        ref_geom = inspect_nifti_geometry(reference_nifti_map[cid])
                        if pred_geom.shape_xyz != ref_geom.shape_xyz:
                            errors.append(f"[{fname}] Shape {pred_geom.shape_xyz} != reference {ref_geom.shape_xyz}")
                        if pred_geom.orientation != ref_geom.orientation:
                            errors.append(
                                f"[{fname}] Orientation {pred_geom.orientation} != reference {ref_geom.orientation}"
                            )
                        if not np.allclose(pred_geom.affine_matrix, ref_geom.affine_matrix, atol=1e-3):
                            errors.append(f"[{fname}] Spatial affine does not match reference input NIfTI.")

                    arr = np.asarray(nib.load(str(extracted)).dataobj)
                    validate_label_encoding(arr, allowed_labels=(0, 1, 2, 3))
                    _ = extract_nested_regions(arr)
                    checked_count += 1
                except Exception as exc:
                    errors.append(f"[{fname}] Invalid NIfTI or label structure: {exc}")

    return {
        "valid": len(errors) == 0,
        "zip_path": str(zpath.resolve()),
        "file_count": checked_count,
        "expected_count": len(expected_case_ids),
        "errors": errors,
    }
