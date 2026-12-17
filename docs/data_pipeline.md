# Data Pipeline, Spatial Geometry & Integrity Verification

## 1. Zero-Local-Download Design

The official ~57 GB MRI dataset remains exclusively on Kaggle:
- Dynamic discovery (`discover_dataset_root` in `src/data/dataset.py`) scans `/kaggle/input` up to depth 3 for any mounted directory containing `train/` and `test_inputs/` (or `train_manifest.csv` / `test_case_ids.csv`), or accepts `--dataset-root` / `GLIOMA_DATASET_ROOT`.
- On-demand volume streaming (`max_cached_volumes: 0` by default) loads individual NIfTI volumes directly via `nibabel` `dataobj` proxies as `float32`, never duplicating the 57 GB dataset into `/kaggle/working` or exhausting Kaggle's host RAM. If caching is enabled (`max_cached_volumes > 0`), `_calibrate_cache_limit` measures actual free host RAM at runtime and caps cached volumes to at most 35% of available memory.

## 2. Explicit NIfTI ↔ PyTorch Axis Bijection

NIfTI volumes on disk have array shape `(X, Y, Z) = (240, 240, 155)`. PyTorch `Conv3d` operates on `(B, C, D, H, W)`:

| Representation | Shape | Conversion Function |
|---|---|---|
| Raw NIfTI 3D volume | `(X, Y, Z) = (240, 240, 155)` | Loaded from `.nii` / `.nii.gz` |
| Internal 3D spatial array | `(D, H, W) = (Z, X, Y) = (155, 240, 240)` | `xyz_to_dhw`: `np.transpose(arr, (2, 0, 1))` |
| Multimodal 4D stack | `(C, D, H, W) = (4, 155, 240, 240)` | Explicit channel order `['t1', 't1ce', 't2', 'flair']` |
| Exported NIfTI prediction | `(X, Y, Z) = (240, 240, 155)` (`uint8`) | `dhw_to_xyz`: `np.transpose(mask, (1, 2, 0))` |

Physical voxel spacing is permuted identically (`spacing_dhw = (sz, sx, sy)`) so physical `HD95` (mm) and `FP_volume` (cm³) calculations remain invariant to axis permutation. On export, `save_prediction_nifti` copies the exact `affine`, `qform`, and `sform` from the patient's reference input NIfTI.

## 3. Automated Dataset Integrity Audit

Running `python scripts/audit_data.py` (or **Section 5** of the Kaggle Notebook) inspects every case before training and writes four artifacts:
1. `dataset_audit.json` — machine-readable summary, resolved filenames, observed shapes/spacings/orientations, README excerpt, and full exception list.
2. `dataset_integrity_report.md` — human-readable audit report and class voxel table.
3. `patient_statistics.csv` — per-patient dimensions, physical spacing, orientation, `qform`/`sform` codes, alignment status, subregion volumes (`cm³`), ET presence, and 3D WT lesion count.
4. `class_distribution.csv` — global voxel counts, voxel fractions, and case-level presence rates across labels `0, 1, 2, 3`.

### What the Audit Checks (Zero Silent Skipping)
- Exact case counts (`457` training cases, `115` test cases) and zero ID overlap between train and test.
- Bijective match between `train_manifest.csv` / `test_case_ids.csv` and case folders.
- Presence of all 4 distinct modalities (`T1`, `T1ce`, `T2`, `FLAIR`) in every case, one mask in every training case, and **zero** leaked mask files in `test_inputs/`.
- Identical 3D array dimensions, physical voxel spacings, orientation codes, and `4×4` affine matrices across all 4 modalities and the ground-truth mask within each patient.
- Strict integer label validation against `{0, 1, 2, 3}`. *(Note: If the official `README.md` or audit reveals legacy BraTS label `4` for Enhancing Tumour, `raw_label_map` in `configs/data.yaml` or `RUNTIME_OVERRIDES` in Notebook Section 6 allows explicit `{0:0, 1:1, 2:2, 4:3}` mapping—never silently guessed.)*

## 4. Foreground-Only Intensity Preprocessing

Identical preprocessing (`src/data/preprocessing.py`) runs in training, validation, and test inference:
1. Identify non-zero foreground voxels (`|v| > 0`) independently per modality.
2. Clip extreme scanner artifact outliers inside the foreground mask to the `[0.5, 99.5]` percentiles.
3. Compute foreground-only `mean` and `std` (`z-score` normalization), avoiding distortion from the ~75–85% zero background air surrounding skull-stripped brains.
4. Reset background voxels outside the brain mask to `0.0`.

## 5. Stratified Patient-Level Validation Split

`create_patient_level_split` (`src/data/sampling.py`) partitions the 457 training patients deterministically (`seed=42`) into **388 training patients** and **69 validation patients** (`~15.1%`), stratifying jointly across:
- **ET presence** (`has_et in {0, 1}`),
- **Whole Tumour (WT) volume quartile**, and
- **Multi-focal lesion count** (`lesion_count > 1` vs single lesion).

Patches and slices are **never** split across train and validation; every patient ID belongs exclusively to one split, and the 115 test patients remain completely isolated.
