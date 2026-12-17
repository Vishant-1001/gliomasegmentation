# Kaggle Handoff, Manual Training & Recovery Guide

This guide gives step-by-step instructions to take this verified build onto Kaggle, audit the genuine 57 GB dataset, manually launch training within the **9.0 T4 GPU-hour** budget, recover from interruptions, validate, and package your final 115-case `submission.zip`.

---

## Step 1 — Upload the Self-Contained Notebook to Kaggle
1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and click **New Notebook**.
2. Go to **File → Import Notebook** and upload:
   `notebooks/pixels_to_prognosis_round2.ipynb`
3. Because the notebook embeds all 39 tested `src/` and `configs/` files in Cell 1, it works **completely offline** (`Settings → Internet → OFF`) without needing `git clone` or `pip install`.

## Step 2 — Attach the Official Competition Dataset
1. In the Kaggle right-hand sidebar under **Input**, click **+ Add Input**.
2. Filter by **Competition Datasets** and attach the official **Pixels to Prognosis Round 2** dataset.
3. Do **not** hardcode any path—Section 3 (`discover_dataset_root`) automatically locates the mounted directory under `/kaggle/input/...`.

## Step 3 — Select the Permitted GPU Safely (Avoid Dual-T4 Quota Burn!)
1. Initially, keep **Accelerator: None (CPU)** while you run Sections 1–5 (Environment, Input Discovery, `README.md` inspection, and Dataset Integrity Audit) so dataset inspection consumes **0.0 GPU-hours**.
2. When ready for GPU smoke testing and training, open **Session Options → Accelerator** and select **single `GPU T4`** (if Kaggle defaults to `GPU T4 x2`, verify competition rules on multi-GPU accounting; our `GPUBudgetTracker` warns immediately if `device_count > 1` and tracks `device_count × wall_hours` conservatively).

## Step 4 — Verify Mounted Data Path & Inspect Official `README.md`
1. Run **Sections 1, 2, 3, and 4**.
2. Read the printed official `README.md` carefully:
   - Confirm modality naming (`t1`/`t1n`, `t1ce`/`t1c`, `t2`/`t2w`, `flair`/`t2f`) and mask naming (`seg`/`mask`).
   - Confirm label encoding (`0, 1, 2, 3`). *If* raw masks use legacy BraTS `{0, 1, 2, 4}`, update `RUNTIME_OVERRIDES["data"]["raw_label_map"] = {0: 0, 1: 1, 2: 2, 4: 3}` in **Section 6**.

## Step 5 — Run the Full Dataset Integrity Audit & Patient Split
1. Run **Section 5**.
2. Confirm `Audit Passed: True (exceptions: 0)`, `Train / Test Cases: 457 / 115`, and `Observed Shapes: [[240, 240, 155]]`.
3. Inspect generated files under `/kaggle/working/outputs/audit/`:
   - `dataset_audit.json`
   - `dataset_integrity_report.md`
   - `patient_statistics.csv`
   - `class_distribution.csv`
4. Confirm `/kaggle/working/outputs/splits/patient_split_seed42.json` saved **388 train / 69 val** patients.

## Step 6 — Run Unit Self-Tests, Smoke Test & Memory Profile
1. Switch Accelerator to **GPU T4** and run **Sections 1–3** and **Sections 6–10** (skip re-running the full voxel audit if already saved, or re-run once in ~1–2 min).
2. Confirm:
   - **Section 7**: `ALL COMPETITION METRIC SELF-TESTS PASSED`
   - **Section 9**: `SMOKE TEST PASSED on cuda | patch=(128, 128, 128) | batch=2`
   - **Section 10**: Inspect `measured_peak_cuda_mb` (expected well under `16,384 MB` on T4 with FP16 AMP).

## Step 7 — Review Active Training Configuration & Compute Budget
1. Run **Section 11** to display the active configuration and current `GPUBudgetTracker` status (`remaining_gpu_hours: 9.0`).
2. Default schedule (`80` epochs, `2` patches of `128³` per patient, `AMP=True`, validation every `5` epochs) is sized to complete comfortably inside `~5.5–7.5` T4 GPU-hours, with an automatic graceful cutoff at `8.5` GPU-hours.

## Step 8 — Manually Launch Full Training
1. Go to **Section 12** (`MANUAL FULL-TRAINING ENTRY POINT`).
2. Change:
   ```python
   LAUNCH_FULL_TRAINING = True
   ```
3. Execute **Section 12** (or use Kaggle's **Save Version → Save & Run All (Commit)** after setting `LAUNCH_FULL_TRAINING = True`, `RUN_STANDALONE_VALIDATION = True`, and `RUN_FINAL_TEST_INFERENCE = True` for an unattended end-to-end background run).

## Step 9 — Monitor Runtime & T4 GPU-Hours
- Every epoch logs:
  `Epoch [005/080] loss=... lr=... time=...s val_score=.../85 best=... gpu_hrs=0.420/9.0`
- Cumulative usage is persisted after every session in `/kaggle/working/outputs/logs/experiment_ledger.jsonl`.
- A high-visibility warning triggers at `7.5` GPU-hours, and training gracefully checkpoints and exits at `8.5` GPU-hours so `0.5` GPU-hours remain for final test inference.

## Step 10 — Recover Seamlessly From an Interrupted Kaggle Session
If a Kaggle interactive session disconnects mid-training:
1. Download or attach `/kaggle/working/outputs/checkpoints/latest.pt` (and `best.pt`, `patient_split_seed42.json`, `experiment_ledger.jsonl`) from the previous session's output into your resumed session's `/kaggle/working/outputs/...`.
2. In **Section 12**, set:
   ```python
   LAUNCH_FULL_TRAINING = True
   RESUME_FROM_LATEST   = True
   ```
3. Model weights, EMA weights, AdamW moments, cosine LR scheduler epoch, GradScaler state, RNG states, and `best_score` all resume from the exact next epoch without overwriting `best.pt` unless a higher validation score is achieved.

## Step 11 — Review Validation Scorecard & Orthogonal Error Overlays
1. Run **Section 13** (`RUN_STANDALONE_VALIDATION = True`) on `best.pt`.
2. Review `/kaggle/working/outputs/validation/`:
   - `validation_scorecard.json` (exact 85-point breakdown across WT/20, TC/20, ET/25, Lesion Sensitivity/10, FP Control/10).
   - `validation_results.csv` (per-patient metrics and failure tags such as `false_positive_ET_on_empty_GT` or `missed_independent_lesion`).
   - `validation_report.md` and `error_visualizations/*.png` (Axial/Coronal/Sagittal views of T1, T1ce, T2, FLAIR, GT, Prediction, and Error Overlay).
3. *Optional validated post-processing*: If `validation_results.csv` shows 0-point ET penalties on empty-ET patients from tiny 1–5 voxel speckles, test enabling `postprocessing.enabled = True` and `replace_tiny_et_with_ncr = True` in Section 6 and re-run **Section 13** (no retraining needed!) to confirm the 69-patient validation score strictly improves before applying it to test inference.

## Step 12 — Run Final 115-Patient Test Inference & Verify `submission.zip`
1. Confirm **Section 14** selects `best.pt`.
2. Set `RUN_FINAL_TEST_INFERENCE = True` in **Section 15** and run **Sections 15, 16, and 17**.
3. Section 17 (`verify_submission_zip`) automatically verifies:
   - Exactly **115** `<case_id>.nii.gz` files matching `test_case_ids.csv`.
   - Flat root of `/kaggle/working/submission.zip` (zero subdirectories).
   - Exact `240 × 240 × 155` dimensions, reference affine & orientation, `uint8` integer labels `{0, 1, 2, 3}`, and `ET ⊆ TC ⊆ WT`.
4. Download `submission.zip` and submit to the competition portal.
