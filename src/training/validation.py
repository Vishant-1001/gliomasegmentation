"""Standalone 3D validation engine and internal orthogonal-plane visual error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.data.dataset import CaseRecord, GliomaVolumeDataset
from src.inference.predictor import predict_single_case
from src.metrics.competition_score import aggregate_cohort_metrics, evaluate_patient_predictions
from src.metrics.regions import extract_nested_regions


def diagnose_patient_failure_modes(patient_metric: Dict[str, Any]) -> List[str]:
    """Tag clinically and competitively relevant segmentation failure modes on an actual evaluated case."""
    tags: List[str] = []
    if patient_metric["gt_et_volume_cm3"] > 0.05 and patient_metric["et_dice"] < 0.50:
        tags.append("missed_or_undersegmented_ET")
    if patient_metric["gt_et_volume_cm3"] == 0.0 and patient_metric["pred_et_volume_cm3"] > 0.0:
        tags.append("false_positive_ET_on_empty_GT")
    if patient_metric["gt_wt_volume_cm3"] > 0.1 and (
        patient_metric["pred_wt_volume_cm3"] > 1.35 * patient_metric["gt_wt_volume_cm3"]
    ):
        tags.append("over_segmented_edema_or_WT")
    if patient_metric["wt_dice"] > 0.75 and patient_metric["tc_dice"] < 0.55:
        tags.append("necrotic_core_vs_edema_confusion")
    if patient_metric["lesion_sensitivity"] < 1.0:
        tags.append("missed_independent_lesion")
    if patient_metric["fp_volume_cm3"] > 0.5:
        tags.append("false_positive_disconnected_components")
    for reg in ("wt", "tc", "et"):
        hd = patient_metric[f"{reg}_hd95_mm"]
        if np.isfinite(hd) and hd > 15.0:
            tags.append(f"poor_{reg.upper()}_boundary_hd95")
    return tags


class ValidationEngine:
    """Standalone validation runner producing exact competition scorecards and per-patient diagnostics.

    Works both inside periodic training evaluation and independently on any saved checkpoint
    without restarting training.
    """

    def __init__(
        self,
        data_cfg: Dict[str, Any],
        inference_cfg: Dict[str, Any],
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.inference_cfg = inference_cfg
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

    @torch.no_grad()
    def evaluate_records(
        self,
        model: nn.Module,
        val_records: Sequence[CaseRecord],
        output_dir: Optional[Union[str, Path]] = "outputs/validation",
        max_visualizations: int = 0,
    ) -> Dict[str, Any]:
        """Evaluate ``model`` across all ``val_records`` and write CSV, JSON, and Markdown reports."""
        val_ds = GliomaVolumeDataset(records=val_records, data_cfg=self.data_cfg, mode="full_volume")
        model = model.to(self.device)
        was_training = model.training
        model.eval()

        patient_results: List[Dict[str, Any]] = []
        worst_cases_cache: List[Tuple[float, Dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []

        for idx in range(len(val_ds)):
            sample = val_ds[idx]
            case_id = str(sample["case_id"])
            if "mask" not in sample:
                raise ValueError(f"Validation case '{case_id}' has no ground-truth mask.")

            gt_dhw = sample["mask"].numpy().astype(np.uint8)
            spacing_dhw = tuple(float(s) for s in sample["spacing_dhw"].tolist())
            pred_dhw, _ = predict_single_case(model, sample, inference_cfg=self.inference_cfg, device=self.device)

            m = evaluate_patient_predictions(
                pred_mask=pred_dhw,
                gt_mask=gt_dhw,
                spacing_mm=spacing_dhw,
                case_id=case_id,
                connectivity=int(self.inference_cfg.get("postprocessing", {}).get("connectivity", 26)),
            )
            failure_tags = diagnose_patient_failure_modes(m)
            m["failure_modes"] = ";".join(failure_tags)
            patient_results.append(m)

            if max_visualizations > 0:
                score = float(m["composite_score_85"])
                worst_cases_cache.append((score, m, sample["image"].numpy(), gt_dhw, pred_dhw))
                worst_cases_cache.sort(key=lambda item: item[0])
                if len(worst_cases_cache) > max_visualizations:
                    worst_cases_cache.pop()

        cohort_summary = aggregate_cohort_metrics(patient_results)

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            self._write_validation_artifacts(out_path, patient_results, cohort_summary)

            if max_visualizations > 0 and worst_cases_cache:
                vis_dir = out_path / "error_visualizations"
                vis_dir.mkdir(parents=True, exist_ok=True)
                for _score, m_info, img_np, gt_np, pred_np in worst_cases_cache:
                    render_patient_orthogonal_error_figure(
                        image_cdhw=img_np,
                        gt_dhw=gt_np,
                        pred_dhw=pred_np,
                        case_id=m_info["case_id"],
                        modality_names=self.data_cfg.get("modalities", ["T1", "T1ce", "T2", "FLAIR"]),
                        patient_metrics=m_info,
                        save_path=vis_dir / f"{m_info['case_id']}_error_analysis.png",
                    )

        model.train(was_training)
        return {
            "scorecard": cohort_summary,
            "patient_results": patient_results,
        }

    @staticmethod
    def _write_validation_artifacts(
        out_dir: Path,
        patient_results: List[Dict[str, Any]],
        scorecard: Dict[str, Any],
    ) -> None:
        df = pd.DataFrame(patient_results)
        df.to_csv(out_dir / "validation_results.csv", index=False)

        with (out_dir / "validation_scorecard.json").open("w", encoding="utf-8") as handle:
            json.dump(scorecard, handle, indent=2)

        pts = scorecard["points_breakdown"]
        mm = scorecard["mean_metrics"]
        lines = [
            "# Patient-Level Validation Report",
            "",
            f"- **Evaluated Patients**: {scorecard['num_patients']}",
            f"- **Composite Competition Score**: **{scorecard['competition_score_85']:.4f} / 85.00** "
            f"({scorecard['normalized_percentage']:.2f}%)",
            "",
            "## Competition Point Breakdown (85 Segmentation Points)",
            "",
            "| Criterion | Max Points | Achieved Points | Mean Underlying Metric |",
            "|---|---:|---:|---|",
            f"| WT Regional Score | 20.0 | {pts['wt_points_20']:.4f} | Dice={mm['wt_dice']:.4f}, S_HD={mm['wt_hd95_score']:.4f} |",
            f"| TC Regional Score | 20.0 | {pts['tc_points_20']:.4f} | Dice={mm['tc_dice']:.4f}, S_HD={mm['tc_hd95_score']:.4f} |",
            f"| ET Regional Score | 25.0 | {pts['et_points_25']:.4f} | Dice={mm['et_dice']:.4f}, S_HD={mm['et_hd95_score']:.4f} |",
            f"| Lesion-Wise Sensitivity | 10.0 | {pts['lesion_sensitivity_points_10']:.4f} | Sens={mm['lesion_sensitivity']:.4f} |",
            f"| False-Positive Control | 10.0 | {pts['fp_control_points_10']:.4f} | Mean FP Vol={mm['fp_volume_cm3']:.4f} cm³ |",
            "",
            "## Lowest-Scoring Validation Patients (Error Triage)",
            "",
            "| Case ID | Composite / 85 | WT Dice | TC Dice | ET Dice | Lesion Sens | FP cm³ | Diagnosed Failure Modes |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]

        sorted_rows = sorted(patient_results, key=lambda r: float(r["composite_score_85"]))
        for r in sorted_rows[:10]:
            lines.append(
                f"| {r['case_id']} | {r['composite_score_85']:.2f} | {r['wt_dice']:.3f} | "
                f"{r['tc_dice']:.3f} | {r['et_dice']:.3f} | {r['lesion_sensitivity']:.2f} | "
                f"{r['fp_volume_cm3']:.3f} | {r.get('failure_modes') or 'none'} |"
            )

        (out_dir / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_patient_orthogonal_error_figure(
    image_cdhw: np.ndarray,
    gt_dhw: np.ndarray,
    pred_dhw: np.ndarray,
    case_id: str,
    modality_names: Sequence[str] = ("T1", "T1ce", "T2", "FLAIR"),
    slice_dhw: Optional[Tuple[int, int, int]] = None,
    patient_metrics: Optional[Dict[str, Any]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Render Axial, Coronal, and Sagittal views showing all 4 MRI modalities, Ground-Truth mask,
    Predicted mask, and Disagreement/Error overlay (False Negative vs False Positive vs Subregion Confusion).

    Note: Only generates visualizations from actual arrays passed to it; never fabricates performance curves.
    """
    if slice_dhw is None:
        # Center orthogonal crosshairs on tumour centroid (if present) else volume center
        tumour_coords = np.argwhere((gt_dhw > 0) | (pred_dhw > 0))
        if len(tumour_coords) > 0:
            med = np.median(tumour_coords, axis=0).astype(int)
            z_idx, y_idx, x_idx = int(med[0]), int(med[1]), int(med[2])
        else:
            d, h, w = gt_dhw.shape
            z_idx, y_idx, x_idx = d // 2, h // 2, w // 2
    else:
        z_idx, y_idx, x_idx = int(slice_dhw[0]), int(slice_dhw[1]), int(slice_dhw[2])

    seg_cmap = ListedColormap(["#000000", "#e63946", "#2a9d8f", "#ffb703"])  # 0:BG, 1:NCR, 2:ED, 3:ET
    # Error map codes: 0=True BG, 1=Exact Match FG, 2=Subregion Confusion, 3=False Negative WT, 4=False Positive WT
    err_cmap = ListedColormap(["#000000", "#2ecc71", "#f39c12", "#3498db", "#e74c3c"])

    def _compute_err_map(gt_2d: np.ndarray, pr_2d: np.ndarray) -> np.ndarray:
        err = np.zeros_like(gt_2d, dtype=np.uint8)
        err[(gt_2d > 0) & (pr_2d == gt_2d)] = 1
        err[(gt_2d > 0) & (pr_2d > 0) & (pr_2d != gt_2d)] = 2
        err[(gt_2d > 0) & (pr_2d == 0)] = 3
        err[(gt_2d == 0) & (pr_2d > 0)] = 4
        return err

    planes = [
        ("Axial (D=Z)", [image_cdhw[c, z_idx, :, :] for c in range(4)], gt_dhw[z_idx, :, :], pred_dhw[z_idx, :, :]),
        ("Coronal (H=X)", [image_cdhw[c, :, y_idx, :] for c in range(4)], gt_dhw[:, y_idx, :], pred_dhw[:, y_idx, :]),
        ("Sagittal (W=Y)", [image_cdhw[c, :, :, x_idx] for c in range(4)], gt_dhw[:, :, x_idx], pred_dhw[:, :, x_idx]),
    ]

    fig, axes = plt.subplots(3, 7, figsize=(21, 9), constrained_layout=True)
    col_titles = [*[m.upper() for m in modality_names[:4]], "Ground Truth", "Prediction", "Error Overlay"]

    for row_i, (plane_name, mod_slices, gt_sl, pr_sl) in enumerate(planes):
        bg_ref = mod_slices[1]  # T1ce anatomical backdrop
        for c_i in range(4):
            ax = axes[row_i, c_i]
            ax.imshow(mod_slices[c_i], cmap="gray", origin="lower")
            if row_i == 0:
                ax.set_title(col_titles[c_i], fontsize=10, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(plane_name, fontsize=10, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

        # Ground truth overlay
        ax_gt = axes[row_i, 4]
        ax_gt.imshow(bg_ref, cmap="gray", origin="lower")
        ax_gt.imshow(np.ma.masked_where(gt_sl == 0, gt_sl), cmap=seg_cmap, vmin=0, vmax=3, alpha=0.72, origin="lower")
        if row_i == 0:
            ax_gt.set_title(col_titles[4], fontsize=10, fontweight="bold")
        ax_gt.axis("off")

        # Prediction overlay
        ax_pr = axes[row_i, 5]
        ax_pr.imshow(bg_ref, cmap="gray", origin="lower")
        ax_pr.imshow(np.ma.masked_where(pr_sl == 0, pr_sl), cmap=seg_cmap, vmin=0, vmax=3, alpha=0.72, origin="lower")
        if row_i == 0:
            ax_pr.set_title(col_titles[5], fontsize=10, fontweight="bold")
        ax_pr.axis("off")

        # Error map overlay
        err_sl = _compute_err_map(gt_sl, pr_sl)
        ax_er = axes[row_i, 6]
        ax_er.imshow(bg_ref, cmap="gray", origin="lower")
        ax_er.imshow(np.ma.masked_where(err_sl == 0, err_sl), cmap=err_cmap, vmin=0, vmax=4, alpha=0.78, origin="lower")
        if row_i == 0:
            ax_er.set_title(col_titles[6], fontsize=10, fontweight="bold")
        ax_er.axis("off")

    header = f"Case: {case_id} | Crosshair (D={z_idx}, H={y_idx}, W={x_idx})"
    if patient_metrics is not None:
        header += (
            f" | Score: {patient_metrics.get('composite_score_85', 0.0):.2f}/85 "
            f"(WT={patient_metrics.get('wt_dice', 0.0):.3f}, TC={patient_metrics.get('tc_dice', 0.0):.3f}, "
            f"ET={patient_metrics.get('et_dice', 0.0):.3f}, FP={patient_metrics.get('fp_volume_cm3', 0.0):.2f}cm³)"
        )
    fig.suptitle(header, fontsize=12, fontweight="bold")

    if save_path is not None:
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=140)
        plt.close(fig)

    return fig
