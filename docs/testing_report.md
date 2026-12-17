# Software Verification & Testing Report

**Execution Environment**: Windows 11 (`Python 3.12.10`, `PyTorch 2.16.0+cpu`, `NiBabel 5.5.0`, `SciPy 1.18.1`, `NumPy 2.5.5`, `pytest 9.2.0`)  
**Scope**: Local software correctness on synthetic 3D multimodal NIfTI fixtures. Zero full training launched; zero T4 GPU-hours consumed; zero fabricated competition performance metrics.

---

## 1. Subsystem Verification Summary (Section 50 Deliverables)

| Subsystem / Verification Area | Test Suite / Script | Status | Verified Invariants |
|---|---|---|---|
| **Model Forward Pass (Primary 3D & 2.5D)** | `tests/test_model.py`, `scripts/test_model.py` | **PASS** | Input `(B, 4, D, H, W)` -> Primary logits `(B, 4, D, H, W)` + Deep Supervision aux logits `(1/2, 1/4)` in train mode; random initialization from scratch (10,601,244 trainable params). |
| **Model Backward Pass & Optimizer Update** | `tests/test_model.py`, `scripts/test_model.py` | **PASS** | Finite loss, 94 finite gradient tensors, verified parameter delta after `AdamW.step()`, cosine LR warmup step, and `ModelEMA` weight update. |
| **Loss Functions (Empty Subregions & FP16 Safety)** | `tests/test_losses.py` | **PASS** | `combined_ce_dice`, `focal_dice`, `dice`, `generalized_dice`, and `tversky_ce` all produce finite FP32-stabilized losses & gradients even when ET/NCR classes are completely absent in target patches and inputs originate from FP16 tensors. |
| **Competition Metric Unit Tests (85-Pt Breakdown)** | `tests/test_metrics.py` | **PASS** | Exact 85.00 score on perfect masks; 0.0 regional score on disjoint masks; empty-region rules (both empty -> Dice=1, S_HD=1; single empty -> Dice=0, HD95=inf, S_HD=0); 3D 26-connected multi-lesion sensitivity; physical `cm³` FP volume & `10 * max(0, 1 - V_FP/10)` points; anisotropic physical `mm` HD95; explicit rejection of unmapped raw label `4` or float masks. |
| **Data Loading Fixtures, Audit & Preprocessing** | `tests/test_dataset.py` | **PASS** | Dynamic `/kaggle/input` discovery without hardcoded slugs; generation of `dataset_audit.json`, `dataset_integrity_report.md`, `patient_statistics.csv`, `class_distribution.csv`; zero-leakage stratified patient split; unbiased foreground-only `z-score` normalization; switchable 3D spatial/intensity augmentations preserving `{0, 1, 2, 3}`. |
| **Spatial Axis Bijection & Reversible Resampling** | `tests/test_geometry.py` | **PASS** | Exact lossless bijection `(X, Y, Z) <-> (D, H, W)`; inter-modality & mask affine/spacing/orientation mismatch detection; cubic-spline MRI + nearest-neighbour mask reversible resampling. |
| **NIfTI Prediction Export** | `tests/test_geometry.py`, `tests/test_submission.py` | **PASS** | Restores exact `(X, Y, Z)` shape, copies reference input `affine`, `qform`, `sform`, and `orientation`, enforces `uint8` discrete labels `{0, 1, 2, 3}`. |
| **Checkpoint Saving, Best Protection & Recovery** | `tests/test_model.py`, `tests/test_trainer.py` | **PASS** | Atomic `.tmp` write-replace; `best.pt` strictly protected against overwrite by lower validation scores; `latest.pt` restores model, EMA, optimizer, scheduler, RNG states, and resumes training seamlessly at `epoch + 1` with `experiment_ledger.jsonl` GPU tracking. |
| **Full-Volume Sliding-Window Inference & Validation** | `tests/test_inference.py` | **PASS** | 3D Gaussian-blended overlapping patch reconstruction on arbitrary non-multiple volume dimensions with per-voxel probability sum `1.0`; switchable anatomy-preserving post-processing (`ET ⊆ TC ⊆ WT`); standalone `ValidationEngine` producing `validation_results.csv`, `validation_scorecard.json`, `validation_report.md`, and 3-plane orthogonal error overlay PNGs. |
| **Flat Root ZIP Packaging & Submission Integrity** | `tests/test_submission.py` | **PASS** | Packages `<case_id>.nii.gz` at flat root of `submission.zip`; `verify_submission_zip` validates CRC, exact case count, ID bijectivity, reference affine match, label set `{0, 1, 2, 3}`, and explicitly rejects archives containing subdirectories. |
| **Self-Contained Offline Kaggle Notebook Execution** | `notebooks/pixels_to_prognosis_round2.ipynb` | **PASS** | All 17 code cells executed top-to-bottom in an isolated temporary directory without Internet or external repo files; materialized all 39 embedded modules/configs, passed metric self-tests and synthetic smoke/profiling checks, and confirmed `LAUNCH_FULL_TRAINING = False` lock consumed zero training steps. |

---

## 2. Granular `pytest` Ledger (30 / 30 Passed)

1. `tests/test_dataset.py::test_dataset_discovery_audit_and_dataloader_shapes` — **PASS**
2. `tests/test_dataset.py::test_foreground_preprocessing_keeps_zero_background_unbiased` — **PASS**
3. `tests/test_dataset.py::test_augmentation_preserves_discrete_labels_and_can_be_disabled` — **PASS**
4. `tests/test_geometry.py::test_xyz_dhw_axis_bijection_is_exact_and_lossless` — **PASS**
5. `tests/test_geometry.py::test_nifti_geometry_inspection_and_misalignment_detection` — **PASS**
6. `tests/test_geometry.py::test_reversible_resampling_preserves_discrete_mask_labels` — **PASS**
7. `tests/test_geometry.py::test_save_prediction_nifti_preserves_reference_affine_and_shape` — **PASS**
8. `tests/test_inference.py::test_sliding_window_reconstructs_arbitrary_volume_dimensions` — **PASS**
9. `tests/test_inference.py::test_postprocessing_is_configurable_and_preserves_hierarchy` — **PASS**
10. `tests/test_inference.py::test_standalone_validation_engine_and_error_visualization` — **PASS**
11. `tests/test_losses.py::test_all_configured_losses_handle_empty_subregions_and_fp16_logits[combined_ce_dice]` — **PASS**
12. `tests/test_losses.py::test_all_configured_losses_handle_empty_subregions_and_fp16_logits[focal_dice]` — **PASS**
13. `tests/test_losses.py::test_all_configured_losses_handle_empty_subregions_and_fp16_logits[dice]` — **PASS**
14. `tests/test_losses.py::test_all_configured_losses_handle_empty_subregions_and_fp16_logits[generalized_dice]` — **PASS**
15. `tests/test_losses.py::test_all_configured_losses_handle_empty_subregions_and_fp16_logits[tversky_ce]` — **PASS**
16. `tests/test_losses.py::test_loss_decreases_strongly_when_logits_match_ground_truth` — **PASS**
17. `tests/test_metrics.py::test_perfect_segmentation_scores_full_85_points` — **PASS**
18. `tests/test_metrics.py::test_completely_wrong_disjoint_segmentation` — **PASS**
19. `tests/test_metrics.py::test_empty_region_handling_both_empty_and_single_empty` — **PASS**
20. `tests/test_metrics.py::test_multiple_disconnected_lesions_and_missing_lesions` — **PASS**
21. `tests/test_metrics.py::test_false_positive_lesions_physical_volume_and_points` — **PASS**
22. `tests/test_metrics.py::test_boundary_shift_physical_distance_hd95` — **PASS**
23. `tests/test_metrics.py::test_incorrect_label_encoding_rejected_explicitly` — **PASS**
24. `tests/test_metrics.py::test_cohort_aggregation_averages_patient_scores` — **PASS**
25. `tests/test_model.py::test_segresnet3d_forward_backward_and_deep_supervision` — **PASS**
26. `tests/test_model.py::test_25d_alternative_architecture_matches_volumetric_io_contract` — **PASS**
27. `tests/test_model.py::test_checkpoint_best_score_protection_and_exact_state_recovery` — **PASS**
28. `tests/test_model.py::test_model_profiler_reports_parameters_and_memory` — **PASS**
29. `tests/test_submission.py::test_end_to_end_test_prediction_export_and_zip_verification` — **PASS**
30. `tests/test_trainer.py::test_trainer_one_epoch_checkpoint_resume_and_budget_guard` — **PASS**

---

## 3. Remaining Kaggle-Side Verification (Requires Official 57 GB Dataset Attachment)

Because the 57 GB dataset resides solely on Kaggle, run **Notebook Sections 3–5** on CPU before launching GPU training to verify:
1. **Exact modality & mask filename convention** against `modality_aliases` and `mask_aliases` (`Audit Passed: True`).
2. **Actual raw mask integer values** (`{0, 1, 2, 3}` vs legacy BraTS `{0, 1, 2, 4}`).
3. **Uniform `240 × 240 × 155` geometry & `1 mm³` physical spacing** across all 457 train and 115 test patients.
4. **Measured T4 CUDA peak VRAM (`measured_peak_cuda_mb`)** in **Section 10** on an attached single NVIDIA T4 GPU.
