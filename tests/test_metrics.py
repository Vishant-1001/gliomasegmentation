"""Comprehensive unit tests for exact competition metrics (Part VI, Sections 22–29)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics import (
    aggregate_cohort_metrics,
    compute_binary_dice,
    compute_false_positive_volume_cm3,
    compute_hd95_mm,
    compute_lesion_wise_sensitivity,
    compute_normalized_hd95_score,
    evaluate_patient_predictions,
    extract_nested_regions,
    validate_label_encoding,
)


def test_perfect_segmentation_scores_full_85_points() -> None:
    gt = np.zeros((24, 24, 24), dtype=np.uint8)
    gt[6:18, 6:18, 6:18] = 2  # Edema
    gt[8:16, 8:16, 8:16] = 1  # NCR
    gt[10:14, 10:14, 10:14] = 3  # ET
    pred = gt.copy()

    res = evaluate_patient_predictions(pred, gt, spacing_mm=(1.0, 1.0, 1.0), case_id="perfect")
    assert res["wt_dice"] == pytest.approx(1.0)
    assert res["tc_dice"] == pytest.approx(1.0)
    assert res["et_dice"] == pytest.approx(1.0)
    assert res["wt_hd95_mm"] == pytest.approx(0.0)
    assert res["tc_hd95_mm"] == pytest.approx(0.0)
    assert res["et_hd95_mm"] == pytest.approx(0.0)
    assert res["lesion_sensitivity"] == pytest.approx(1.0)
    assert res["fp_volume_cm3"] == pytest.approx(0.0)
    assert res["fp_points"] == pytest.approx(10.0)
    assert res["composite_score_85"] == pytest.approx(85.0)


def test_completely_wrong_disjoint_segmentation() -> None:
    gt = np.zeros((30, 30, 30), dtype=np.uint8)
    gt[2:8, 2:8, 2:8] = 3  # 6x6x6 = 216 voxels

    pred = np.zeros((30, 30, 30), dtype=np.uint8)
    # Disjoint large false positive 22x22x22 = 10,648 voxels = 10.648 cm3 (> 10 cm3 -> 0 FP points)
    pred[8:30, 8:30, 8:30] = 3

    res = evaluate_patient_predictions(pred, gt, spacing_mm=(1.0, 1.0, 1.0), case_id="wrong")
    assert res["wt_dice"] == pytest.approx(0.0)
    assert res["tc_dice"] == pytest.approx(0.0)
    assert res["et_dice"] == pytest.approx(0.0)
    assert res["lesion_sensitivity"] == pytest.approx(0.0)
    assert res["fp_volume_cm3"] == pytest.approx(10.648)
    assert res["fp_points"] == pytest.approx(0.0)


def test_empty_region_handling_both_empty_and_single_empty() -> None:
    # Patient has NCR (1) and Edema (2), so WT > 0 and TC > 0, but NO Enhancing Tumour (label 3 absent)
    gt = np.zeros((20, 20, 20), dtype=np.uint8)
    gt[5:12, 5:12, 5:12] = 2
    gt[7:10, 7:10, 7:10] = 1

    # Case A: Prediction also has NO ET -> ET Dice = 1.0, ET S_HD = 1.0 -> full 25 ET points
    pred_no_et = gt.copy()
    res_a = evaluate_patient_predictions(pred_no_et, gt, spacing_mm=(1.0, 1.0, 1.0))
    assert res_a["et_dice"] == pytest.approx(1.0)
    assert res_a["et_hd95_score"] == pytest.approx(1.0)
    assert res_a["et_points"] == pytest.approx(25.0)

    # Case B: Prediction hallucinates 1 voxel of ET -> ET Dice = 0.0, ET HD95 = inf, ET S_HD = 0.0 -> 0 ET points
    pred_fp_et = gt.copy()
    pred_fp_et[8, 8, 8] = 3
    res_b = evaluate_patient_predictions(pred_fp_et, gt, spacing_mm=(1.0, 1.0, 1.0))
    assert res_b["et_dice"] == pytest.approx(0.0)
    assert math.isinf(res_b["et_hd95_mm"])
    assert res_b["et_hd95_score"] == pytest.approx(0.0)
    assert res_b["et_points"] == pytest.approx(0.0)

    # Case C: GT has ET, prediction misses ET completely -> ET Dice = 0.0, ET S_HD = 0.0
    res_c = evaluate_patient_predictions(gt, pred_fp_et, spacing_mm=(1.0, 1.0, 1.0))
    assert res_c["et_dice"] == pytest.approx(0.0)
    assert res_c["et_hd95_score"] == pytest.approx(0.0)


def test_multiple_disconnected_lesions_and_missing_lesions() -> None:
    gt = np.zeros((32, 32, 32), dtype=np.uint8)
    # 3 distinct disconnected WT lesions
    gt[2:6, 2:6, 2:6] = 2
    gt[12:16, 12:16, 12:16] = 1
    gt[24:28, 24:28, 24:28] = 3

    pred = np.zeros((32, 32, 32), dtype=np.uint8)
    # Overlaps lesion 1 and lesion 3, completely misses lesion 2
    pred[3:5, 3:5, 3:5] = 2
    pred[24:28, 24:28, 24:28] = 3

    regions_p = extract_nested_regions(pred)
    regions_g = extract_nested_regions(gt)
    sens, info = compute_lesion_wise_sensitivity(regions_p["WT"], regions_g["WT"])
    assert info["gt_lesions"] == 3
    assert info["detected_lesions"] == 2
    assert sens == pytest.approx(2.0 / 3.0)


def test_false_positive_lesions_physical_volume_and_points() -> None:
    gt = np.zeros((30, 30, 30), dtype=np.uint8)
    gt[2:8, 2:8, 2:8] = 2  # True lesion

    pred = gt.copy()
    # Add two disconnected FP components:
    # FP1: 10x10x10 = 1000 voxels; FP2: 10x10x5 = 500 voxels -> total 1500 voxels
    pred[15:25, 15:25, 15:25] = 2
    pred[15:25, 2:12, 15:20] = 1

    # With anisotropic physical spacing (2.0, 1.0, 1.0) mm -> voxel volume = 2.0 mm3
    # Total FP volume = 1500 * 2.0 mm3 = 3000 mm3 = 3.0 cm3
    # Expected FP points = 10 * (1 - 3.0 / 10.0) = 7.0
    fp_vol, fp_pts, details = compute_false_positive_volume_cm3(
        pred > 0, gt > 0, spacing_mm=(2.0, 1.0, 1.0)
    )
    assert details["fp_components"] == 2
    assert details["fp_voxels"] == 1500
    assert fp_vol == pytest.approx(3.0)
    assert fp_pts == pytest.approx(7.0)


def test_boundary_shift_physical_distance_hd95() -> None:
    gt = np.zeros((30, 30, 30), dtype=bool)
    gt[10:20, 10:20, 10:20] = True

    # Shift cube by exactly 2 voxels along axis 0
    pred = np.zeros((30, 30, 30), dtype=bool)
    pred[12:22, 10:20, 10:20] = True

    # Under physical spacing (3.5, 1.0, 1.0) mm, a 2-voxel shift along axis 0 has max surface shift = 7.0 mm
    hd_aniso = compute_hd95_mm(pred, gt, spacing_mm=(3.5, 1.0, 1.0))
    hd_iso = compute_hd95_mm(pred, gt, spacing_mm=(1.0, 1.0, 1.0))
    assert hd_iso <= 2.0 + 1e-5
    assert hd_aniso > hd_iso
    assert hd_aniso == pytest.approx(7.0, abs=0.5)

    s_hd = compute_normalized_hd95_score(pred, gt, spacing_mm=(3.5, 1.0, 1.0))
    assert s_hd == pytest.approx(1.0 - min(hd_aniso, 100.0) / 100.0)


def test_incorrect_label_encoding_rejected_explicitly() -> None:
    # Raw BraTS label 4 must raise an explicit ValueError rather than being silently ignored or mis-scored
    bad_mask = np.zeros((10, 10, 10), dtype=np.uint8)
    bad_mask[2:5, 2:5, 2:5] = 4
    with pytest.raises(ValueError, match="Invalid label encoding"):
        validate_label_encoding(bad_mask)

    with pytest.raises(ValueError, match="Invalid label encoding"):
        extract_nested_regions(bad_mask)

    float_bad = np.zeros((10, 10, 10), dtype=np.float32)
    float_bad[1, 1, 1] = 1.5
    with pytest.raises(ValueError, match="non-integer"):
        validate_label_encoding(float_bad)


def test_cohort_aggregation_averages_patient_scores() -> None:
    gt = np.zeros((16, 16, 16), dtype=np.uint8)
    gt[4:12, 4:12, 4:12] = 3
    p1 = evaluate_patient_predictions(gt, gt, case_id="c1")  # 85.0
    p2 = evaluate_patient_predictions(np.zeros_like(gt), gt, case_id="c2")  # 0 regional + 0 sens + 10 FP = 10.0

    agg = aggregate_cohort_metrics([p1, p2])
    assert agg["num_patients"] == 2
    assert agg["competition_score_85"] == pytest.approx((85.0 + 10.0) / 2.0, abs=1e-3)
