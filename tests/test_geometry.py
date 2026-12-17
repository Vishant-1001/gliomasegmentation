"""Unit tests for spatial geometry inspection, axis bijections, alignment checks, and NIfTI export."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from src.data.geometry import (
    dhw_to_xyz,
    inspect_nifti_geometry,
    resample_volume_reversible,
    restore_original_geometry,
    save_prediction_nifti,
    verify_case_alignment,
    xyz_to_dhw,
)


def test_xyz_dhw_axis_bijection_is_exact_and_lossless() -> None:
    rng = np.random.default_rng(7)
    xyz_3d = rng.normal(size=(24, 20, 15)).astype(np.float32)
    dhw_3d = xyz_to_dhw(xyz_3d)
    assert dhw_3d.shape == (15, 24, 20)
    restored_3d = dhw_to_xyz(dhw_3d)
    assert restored_3d.shape == (24, 20, 15)
    assert np.array_equal(xyz_3d, restored_3d)

    cxyz_4d = rng.normal(size=(4, 24, 20, 15)).astype(np.float32)
    cdhw_4d = xyz_to_dhw(cxyz_4d)
    assert cdhw_4d.shape == (4, 15, 24, 20)
    assert np.array_equal(cxyz_4d, dhw_to_xyz(cdhw_4d))


def test_nifti_geometry_inspection_and_misalignment_detection(tmp_path: Path) -> None:
    aff1 = np.diag([1.0, 1.0, 1.0, 1.0])
    aff2 = np.diag([1.0, 1.0, 2.0, 1.0])  # Mismatched Z spacing & affine

    p1 = tmp_path / "t1.nii.gz"
    p2 = tmp_path / "t2.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((20, 20, 16), dtype=np.float32), aff1), str(p1))
    nib.save(nib.Nifti1Image(np.zeros((20, 20, 16), dtype=np.float32), aff2), str(p2))

    g1 = inspect_nifti_geometry(p1)
    g2 = inspect_nifti_geometry(p2)

    ok_issues = verify_case_alignment({"t1": g1, "t1ce": g1}, expected_shape_xyz=(20, 20, 16))
    assert ok_issues == []

    bad_issues = verify_case_alignment({"t1": g1, "t2": g2}, expected_shape_xyz=(20, 20, 16))
    assert any("Spacing mismatch" in msg or "Affine mismatch" in msg for msg in bad_issues)


def test_reversible_resampling_preserves_discrete_mask_labels() -> None:
    mask = np.zeros((16, 24, 24), dtype=np.uint8)
    mask[4:12, 6:18, 6:18] = 2
    mask[6:10, 9:15, 9:15] = 3

    resampled, meta = resample_volume_reversible(mask, target_shape=(20, 32, 32), is_mask=True)
    assert meta["resampled"] is True
    assert resampled.shape == (20, 32, 32)
    assert set(np.unique(resampled).tolist()).issubset({0, 1, 2, 3})

    restored = restore_original_geometry(resampled, meta, is_mask=True)
    assert restored.shape == mask.shape
    assert set(np.unique(restored).tolist()).issubset({0, 1, 2, 3})


def test_save_prediction_nifti_preserves_reference_affine_and_shape(tmp_path: Path) -> None:
    affine = np.array(
        [
            [-1.0, 0.0, 0.0, 120.0],
            [0.0, 1.0, 0.0, -120.0],
            [0.0, 0.0, 1.0, -77.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    ref_xyz = np.ones((24, 20, 16), dtype=np.float32)
    ref_path = tmp_path / "ref_t1.nii.gz"
    ref_img = nib.Nifti1Image(ref_xyz, affine)
    ref_img.set_qform(affine, code=1)
    ref_img.set_sform(affine, code=1)
    nib.save(ref_img, str(ref_path))

    # Mask in DHW = (16, 24, 20)
    mask_dhw = np.zeros((16, 24, 20), dtype=np.uint8)
    mask_dhw[4:8, 5:10, 6:12] = 3

    out_path = tmp_path / "pred.nii.gz"
    out_geom = save_prediction_nifti(mask_dhw, reference_nifti_path=ref_path, output_path=out_path)
    ref_geom = inspect_nifti_geometry(ref_path)

    assert out_geom.shape_xyz == (24, 20, 16)
    assert out_geom.orientation == ref_geom.orientation
    assert np.allclose(out_geom.affine_matrix, ref_geom.affine_matrix)

    reloaded_xyz = np.asarray(nib.load(str(out_path)).dataobj)
    assert np.array_equal(xyz_to_dhw(reloaded_xyz), mask_dhw)
