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
