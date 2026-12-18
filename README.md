# Pixels to Prognosis Round 2 — 3D Multimodal Glioma Segmentation System

Competition-grade, modular, reproducible 3D medical-image segmentation system engineered from scratch for **Pixels to Prognosis (Round 2 — Shaastra Biogen 2027, IIT Madras)**.

> **Disclaimer**: Research and competition software only. Not clinically validated and must never be used for medical diagnosis or patient treatment decisions.

---

## Key System Guarantees

- **Strict Rule Compliance**: Every parameter is initialized from scratch (`kaiming_normal`); zero pretrained weights, zero external training data, and explicit **9.0 T4 GPU-hour** budget tracking & auto-stop protection.
- **Zero-Local-Download Kaggle Architecture**: Never downloads or duplicates the ~57 GB dataset locally or into `/kaggle/working`; discovers the mounted Kaggle competition input dynamically and streams NIfTI volumes on demand.
- **Primary Model (`SegResUNet3D`)**: Compact 10.60M-parameter asymmetric 3D Residual U-Net with `GroupNorm(8)`, `LeakyReLU`, memory-efficient trilinear skip-fusion decoder, multi-scale Deep Supervision, mixed-precision (`AMP`), and Exponential Moving Average (`EMA`) weights — plus a justified 12-channel 2.5D alternative (`SliceStackUNet25D`).
- **Exact 85-Point Competition Evaluation Engine**: Implements exact regional Dice + physical-spacing `HD95` (`WT`: 20 pts, `TC`: 20 pts, `ET`: 25 pts) with official empty-region rules, 3D 26-connected **Lesion-Wise Sensitivity** (10 pts), and physical **False-Positive Volume Control** in `cm³` (10 pts).
- **Self-Contained Offline Kaggle Notebook**: [`notebooks/pixels_to_prognosis_round2.ipynb`](notebooks/pixels_to_prognosis_round2.ipynb) embeds all tested `src/` and `configs/` modules so it executes on Kaggle with **Internet OFF**, gated behind an explicit `LAUNCH_FULL_TRAINING = False` manual safety switch.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   ├── model.yaml            # SegResUNet3D / 2.5D topology, GroupNorm, Deep Supervision
│   ├── data.yaml             # Dynamic discovery, modality aliases, preprocessing, augmentation, split
│   ├── training.yaml         # Compound CE+Dice+RegionDice loss, AdamW, cosine LR, 9h T4 budget
│   └── inference.yaml        # 3D Gaussian sliding-window inference, switchable post-processing, ZIP rules
├── src/
│   ├── data/                 # dataset.py, geometry.py, preprocessing.py, augmentation.py, sampling.py
│   ├── models/               # blocks.py, unet3d.py, model_factory.py
│   ├── losses/               # dice.py, combined.py, loss_factory.py
│   ├── metrics/              # regions.py, hd95.py, lesions.py, competition_score.py
│   ├── training/             # trainer.py, validation.py, optimizer.py, scheduler.py, checkpoint.py
│   ├── inference/            # sliding_window.py, postprocessing.py, predictor.py
│   └── utils/                # config.py, seed.py, logging.py, profiling.py
├── scripts/
│   ├── audit_data.py         # Full dataset integrity audit & stratified patient split generator
│   ├── test_model.py         # Synthetic forward/backward/checkpoint smoke test
│   ├── profile_model.py      # Parameter count, analytic/CUDA memory, and pass duration profiler
│   ├── train.py              # CLI training launcher (gated by --confirm-train)
│   ├── validate.py           # Standalone checkpoint validator & orthogonal error visualizer
│   ├── predict.py            # 115-case NIfTI prediction exporter & flat submission.zip auditor
│   └── build_notebook.py     # Generates self-contained notebooks/pixels_to_prognosis_round2.ipynb
├── notebooks/
│   └── pixels_to_prognosis_round2.ipynb
├── tests/                    # 30 automated pytest tests across all subsystems
└── docs/
    ├── architecture.md       # Model rationale, Mermaid topology diagram, loss design & known limits
    ├── data_pipeline.md      # Axis conventions, integrity checks, foreground z-score & stratification
    ├── training_guide.md     # Exact 12-step Kaggle handoff, monitoring & crash-recovery manual
    └── testing_report.md     # Executed local verification results (PASS/FAIL ledger)
```

---

## Quick Local Verification (No Dataset Download Needed)

```powershell
# 1. Run the complete 30-test unit suite on synthetic 3D NIfTI fixtures
pytest -v

# 2. Run synthetic forward/backward/checkpoint smoke test
python scripts/test_model.py --patch-dim 64

# 3. Profile parameter counts, shapes, and training memory footprint
python scripts/profile_model.py --batch-size 2 --patch-size 128 128 128

# 4. Dry-run training CLI (prints validated config; refuses to train without --confirm-train)
python scripts/train.py
```

---

## Confidence Levels & Honesty Statement

1. **Software Correctness — VERIFIED (`PASS`)**: All 30 local unit tests, synthetic NIfTI roundtrips, metric edge cases, checkpoint recovery tests, and all 17 Kaggle Notebook code cells execute cleanly.
2. **Actual-Data Compatibility — READY FOR KAGGLE EXECUTION**: Must be confirmed on Kaggle by attaching the official 57 GB competition dataset and running **Notebook Sections 3–5** (`audit_data.py`) to verify exact modality filenames, affines, and raw mask label encoding against the official `README.md`.
3. **Model Generalization Performance — UNEXECUTED BY DESIGN**: Zero full training has been run and zero performance numbers have been fabricated; actual patient-level validation scores (`validation_scorecard.json`) will be established when you manually launch **Section 12** on Kaggle.

See [`docs/training_guide.md`](docs/training_guide.md) for the complete 12-step Kaggle execution checklist.

---

## Final Round 2 Result (actual run)

| | |
|---|---|
| Model | `SegResUNet3D`, 10.6M parameters, random init, no pretrained weights |
| Training | 36 epochs, seed 42, one Tesla T4 (Kaggle), 280.8 min (4.68 GPU-hours) |
| Validation (69 held-out patients) | **74.06 / 85** - WT 17.91/20, TC 17.48/20, ET 21.95/25, lesion sensitivity 7.51/10, FP control 9.20/10 |
| Weights, logs, test predictions | Kaggle Dataset `vishant1001/p2p-r2-model-outputs` (weights are not stored in git) |
| Notebook that produced them | Kaggle Notebook `vishant1001/p2p-r2-full` |

Validation numbers come from our own patient-level split, not the hidden test set.

### Environment

Python 3.11+ with `requirements.txt` (PyTorch, nibabel, numpy, scipy, pandas, pyyaml, scikit-image). A CUDA GPU is recommended (a 16 GB T4 is enough); CPU works but is very slow.

```bash
pip install -r requirements.txt
```

### Run inference on a folder of cases with the trained weights

Download `best_model.pth` from the Kaggle Dataset above. Arrange your cases like the competition data: `DATA/test_inputs/<case_id>/<case_id>_{t1n,t1c,t2w,t2f}.nii[.gz]` plus `DATA/test_case_ids.csv` (one `case_id` column) and an empty `DATA/train/` folder (needed for dataset-root discovery). Then:

```bash
python scripts/predict.py --config-dir configs --dataset-root DATA --checkpoint best_model.pth --zip-path predictions.zip
```

This writes one `<case_id>.nii.gz` per case (240x240x155, labels 0-3, input affine preserved), verifies them and packs `predictions.zip`. Set `submission.expected_test_count` in `configs/inference.yaml` to your number of cases if it is not 115.

### Reproduce the training run

Competition data must be laid out as `DATA/train/<case_id>/...`, `DATA/test_inputs/...`, `DATA/train_manifest.csv`, `DATA/test_case_ids.csv`. Files delivered as a folder named like a file (e.g. `R2-0564_t1c.nii/xxx.nii`) must first be flattened to `<case_id>_t1c.nii`; `scripts/kaggle_pipeline_template.py` shows how.

```bash
python scripts/audit_data.py --dataset-root DATA --output-dir outputs/audit      # audit + patient split (seed 42)
python scripts/train.py --dataset-root DATA --output-dir outputs --confirm-train  # 36 epochs: set training.epochs in configs/training.yaml
python scripts/validate.py --dataset-root DATA --checkpoint outputs/checkpoints/best.pt --output-dir outputs/final_validation
python scripts/predict.py --dataset-root DATA --checkpoint outputs/checkpoints/best.pt
```

The exact settings of the reported run: `training.epochs: 36`, `val_interval_epochs: 6`, `early_stopping_patience: 0`, `augmentation.small_rotation_prob: 0`, `augmentation.scale_prob: 0`, `dataloader.num_workers: 4`; `scripts/build_kaggle_kernel.py --mode full --epochs 36 --val-interval 6 --train-budget-hours 7.0` regenerates the Kaggle script with these overrides. Setting `GLIOMA_CACHE_DIR=/some/dir` enables the float16 preprocessed cache used in that run. Training took about 6.2 minutes per epoch on a T4.
