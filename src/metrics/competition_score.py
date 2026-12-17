"""Composite 85-point competition scoring engine (patient-level and cohort-level)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from src.metrics.hd95 import compute_hd95_and_score
from src.metrics.lesions import compute_false_positive_volume_cm3, compute_lesion_wise_sensitivity
from src.metrics.regions import compute_binary_dice, extract_nested_regions


REGION_MAX_POINTS = {
    "WT": 20.0,
    "TC": 20.0,
    "ET": 25.0,
}
LESION_SENS_MAX_POINTS = 10.0
FP_CONTROL_MAX_POINTS = 10.0
TOTAL_SEGMENTATION_POINTS = 85.0


def evaluate_patient_predictions(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_mm: Sequence[float] = (1.0, 1.0, 1.0),
    case_id: str = "unknown",
    connectivity: int = 26,
) -> Dict[str, Any]:
    """Evaluate a single patient's 3D predicted mask against ground truth across all competition criteria.

    Point Breakdown (85 total segmentation points):
    - WT Regional Score: ``20 * (0.7 * Dice_WT + 0.3 * S_HD_WT)``
    - TC Regional Score: ``20 * (0.7 * Dice_TC + 0.3 * S_HD_TC)``
    - ET Regional Score: ``25 * (0.7 * Dice_ET + 0.3 * S_HD_ET)``
    - Lesion-Wise Sensitivity: ``10 * Sensitivity_WT``
    - False-Positive Control: ``10 * max(0, 1 - FP_volume_cm3 / 10)``
    """
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"[{case_id}] Prediction shape {pred_mask.shape} != GT shape {gt_mask.shape}")

    pred_regions = extract_nested_regions(pred_mask)
    gt_regions = extract_nested_regions(gt_mask)

    voxel_vol_cm3 = (float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2])) / 1000.0

    metrics: Dict[str, Any] = {"case_id": str(case_id)}
    regional_points_sum = 0.0

    for reg in ("WT", "TC", "ET"):
        p_reg = pred_regions[reg]
        g_reg = gt_regions[reg]

        dice = compute_binary_dice(p_reg, g_reg)
        hd95_mm, s_hd = compute_hd95_and_score(p_reg, g_reg, spacing_mm=spacing_mm)
        s_region = 0.7 * dice + 0.3 * s_hd
        reg_pts = REGION_MAX_POINTS[reg] * s_region
        regional_points_sum += reg_pts

        reg_low = reg.lower()
        metrics[f"{reg_low}_dice"] = float(dice)
        metrics[f"{reg_low}_hd95_mm"] = float(hd95_mm)
        metrics[f"{reg_low}_hd95_score"] = float(s_hd)
        metrics[f"{reg_low}_regional_score"] = float(s_region)
        metrics[f"{reg_low}_points"] = float(reg_pts)
        metrics[f"gt_{reg_low}_volume_cm3"] = float(np.count_nonzero(g_reg) * voxel_vol_cm3)
        metrics[f"pred_{reg_low}_volume_cm3"] = float(np.count_nonzero(p_reg) * voxel_vol_cm3)

    lesion_sens, lesion_details = compute_lesion_wise_sensitivity(
        pred_regions["WT"], gt_regions["WT"], connectivity=connectivity
    )
    lesion_points = LESION_SENS_MAX_POINTS * lesion_sens

    fp_vol_cm3, fp_points, fp_details = compute_false_positive_volume_cm3(
        pred_regions["WT"], gt_regions["WT"], spacing_mm=spacing_mm, connectivity=connectivity
    )

    composite_points = regional_points_sum + lesion_points + fp_points

    metrics.update(
        {
            "lesion_sensitivity": float(lesion_sens),
            "lesion_points": float(lesion_points),
            "gt_lesion_count": lesion_details["gt_lesions"],
            "detected_lesion_count": lesion_details["detected_lesions"],
            "fp_volume_cm3": float(fp_vol_cm3),
            "fp_points": float(fp_points),
            "pred_component_count": fp_details["pred_components"],
            "fp_component_count": fp_details["fp_components"],
            "composite_score_85": float(composite_points),
            "composite_percentage_of_85": float((composite_points / TOTAL_SEGMENTATION_POINTS) * 100.0),
        }
    )
    return metrics


def aggregate_cohort_metrics(patient_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Average patient-level competition scores across a validation cohort."""
    if not patient_results:
        raise ValueError("Cannot aggregate empty patient_results list.")

    n = len(patient_results)

    def _mean_finite(key: str) -> float:
        vals = [float(r[key]) for r in patient_results if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    def _mean_all(key: str) -> float:
        return float(np.mean([float(r[key]) for r in patient_results]))

    wt_reg = _mean_all("wt_regional_score")
    tc_reg = _mean_all("tc_regional_score")
    et_reg = _mean_all("et_regional_score")
    lesion_sens = _mean_all("lesion_sensitivity")
    fp_pts = _mean_all("fp_points")

    wt_pts = REGION_MAX_POINTS["WT"] * wt_reg
    tc_pts = REGION_MAX_POINTS["TC"] * tc_reg
    et_pts = REGION_MAX_POINTS["ET"] * et_reg
    lesion_pts = LESION_SENS_MAX_POINTS * lesion_sens
    total_85 = wt_pts + tc_pts + et_pts + lesion_pts + fp_pts

    summary: Dict[str, Any] = {
        "num_patients": n,
        "competition_score_85": round(total_85, 4),
        "max_possible_segmentation_points": TOTAL_SEGMENTATION_POINTS,
        "normalized_percentage": round((total_85 / TOTAL_SEGMENTATION_POINTS) * 100.0, 3),
        "points_breakdown": {
            "wt_points_20": round(wt_pts, 4),
            "tc_points_20": round(tc_pts, 4),
            "et_points_25": round(et_pts, 4),
            "lesion_sensitivity_points_10": round(lesion_pts, 4),
            "fp_control_points_10": round(fp_pts, 4),
        },
        "mean_metrics": {
            "wt_dice": round(_mean_all("wt_dice"), 5),
            "tc_dice": round(_mean_all("tc_dice"), 5),
            "et_dice": round(_mean_all("et_dice"), 5),
            "mean_dice": round((_mean_all("wt_dice") + _mean_all("tc_dice") + _mean_all("et_dice")) / 3.0, 5),
            "wt_hd95_mm_finite_mean": round(_mean_finite("wt_hd95_mm"), 4),
            "tc_hd95_mm_finite_mean": round(_mean_finite("tc_hd95_mm"), 4),
            "et_hd95_mm_finite_mean": round(_mean_finite("et_hd95_mm"), 4),
            "wt_hd95_score": round(_mean_all("wt_hd95_score"), 5),
            "tc_hd95_score": round(_mean_all("tc_hd95_score"), 5),
            "et_hd95_score": round(_mean_all("et_hd95_score"), 5),
            "lesion_sensitivity": round(lesion_sens, 5),
            "fp_volume_cm3": round(_mean_all("fp_volume_cm3"), 5),
        },
    }
    return summary
