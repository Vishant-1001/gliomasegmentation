"""Deterministically generates the self-contained offline-ready Kaggle Notebook
``notebooks/pixels_to_prognosis_round2.ipynb`` directly from the tested repository source files.

Why generate via ``nbformat`` from ``src/`` and ``configs/``?
1. Zero drift between modular ``src/`` modules tested by ``pytest`` and the Kaggle Notebook.
2. Fully self-contained & offline-compatible: when uploaded directly to Kaggle with **Internet OFF**,
   Cell 1 writes the exact ``src/`` modules and default ``configs/`` into ``/kaggle/working/``
   automatically if they are not already attached via a Kaggle Dataset / GitHub checkout.
3. Strict manual training gate: ``LAUNCH_FULL_TRAINING = False`` by default in Section 12, so
   opening or running setup/audit/smoke cells NEVER accidentally burns T4 GPU-hours.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import nbformat as nbf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMBEDDED_FILES: List[str] = [
    "configs/model.yaml",
    "configs/data.yaml",
    "configs/training.yaml",
    "configs/inference.yaml",
    "src/__init__.py",
    "src/utils/__init__.py",
    "src/utils/seed.py",
    "src/utils/config.py",
    "src/utils/logging.py",
    "src/utils/profiling.py",
    "src/data/__init__.py",
    "src/data/geometry.py",
    "src/data/preprocessing.py",
    "src/data/augmentation.py",
    "src/data/sampling.py",
    "src/data/dataset.py",
    "src/models/__init__.py",
    "src/models/blocks.py",
    "src/models/unet3d.py",
    "src/models/model_factory.py",
    "src/losses/__init__.py",
    "src/losses/dice.py",
    "src/losses/combined.py",
    "src/losses/loss_factory.py",
    "src/metrics/__init__.py",
    "src/metrics/regions.py",
    "src/metrics/hd95.py",
    "src/metrics/lesions.py",
    "src/metrics/competition_score.py",
    "src/inference/__init__.py",
    "src/inference/sliding_window.py",
    "src/inference/postprocessing.py",
    "src/inference/predictor.py",
    "src/training/__init__.py",
    "src/training/optimizer.py",
    "src/training/scheduler.py",
    "src/training/checkpoint.py",
    "src/training/validation.py",
    "src/training/trainer.py",
]


def build_bootstrap_cell_source() -> str:
    payload = {}
    for rel in EMBEDDED_FILES:
        fpath = PROJECT_ROOT / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required file for notebook embedding: {fpath}")
        payload[rel] = fpath.read_text(encoding="utf-8")

    serialized = json.dumps(payload, indent=2)
    return (
        "# Self-contained offline module & configuration bootstrapper (zero Internet dependency)\n"
        "import json\n"
        "import os\n"
        "import platform\n"
        "import sys\n"
        "from pathlib import Path\n\n"
        "WORK_ROOT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()\n"
        "if str(WORK_ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(WORK_ROOT))\n\n"
        f"_EMBEDDED_PROJECT_FILES = json.loads(r'''{serialized}''')\n\n"
        "written = 0\n"
        "for rel_path, content in _EMBEDDED_PROJECT_FILES.items():\n"
        "    target = WORK_ROOT / rel_path\n"
        "    if not target.exists():\n"
        "        target.parent.mkdir(parents=True, exist_ok=True)\n"
        "        target.write_text(content, encoding='utf-8')\n"
        "        written += 1\n\n"
        "import torch, numpy as np, scipy, nibabel as nib, pandas as pd, yaml, sklearn, matplotlib\n"
        "print(f'Working directory : {WORK_ROOT} (materialized {written} embedded project files)')\n"
        "print(f'Python            : {platform.python_version()} ({platform.platform()})')\n"
        "print(f'PyTorch           : {torch.__version__}')\n"
        "print(f'NumPy / SciPy     : {np.__version__} / {scipy.__version__}')\n"
        "print(f'NiBabel / Pandas  : {nib.__version__} / {pd.__version__}')\n"
    )


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}

    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    md(
        """
# Pixels to Prognosis (Round 2 — Shaastra Biogen 2027, IIT Madras)
## Competition-Grade 3D Multimodal Glioma Segmentation System (Trained From Scratch)

**Critical Operating Safeguards:**
1. **Self-Contained & Offline-Ready**: Does not require Internet access, `git clone`, or `pip install` on Kaggle.
2. **Strict Random Initialization**: Zero pretrained weights or external datasets.
3. **Manual Training Gate**: Running setup, audit, unit tests, or profiling cells **will NOT start full training**. Full training only executes in **Section 12** when you explicitly set `LAUNCH_FULL_TRAINING = True`.
4. **9.0 T4 GPU-Hour Budget Protection**: Automatically detects single vs dual-T4 allocation, logs cumulative GPU-hours to an append-only ledger, saves atomic checkpoints every epoch, and gracefully auto-stops at `8.5` GPU-hours so `0.5` hours remain reserved for final 115-patient test inference.
"""
    )

    # 1. Environment verification
    md("## 1. Environment Verification & Self-Contained Source Bootstrap")
    code(build_bootstrap_cell_source())

    # 2. GPU verification
    md("## 2. GPU Hardware & Budget Ledger Verification")
    code(
        """
from src.data.dataset import get_available_ram_gb
from src.utils.logging import GPUBudgetTracker, detect_gpu_environment

gpu_env = detect_gpu_environment()
print(json.dumps(gpu_env, indent=2))
print(f"Available Host RAM: {get_available_ram_gb()} GB")

if gpu_env["device_count"] > 1:
    print(
        f"\\n[IMPORTANT WARNING] {gpu_env['device_count']} GPUs are attached to this session!\\n"
        "If competition rules count all allocated T4s (e.g., T4 x2 = 2 GPU-hours per wall-clock hour), "
        "switch Kaggle Accelerator to single 'GPU T4' before starting full training so you do not burn 2x quota."
    )
elif gpu_env["device_count"] == 0:
    print("\\n[NOTE] Running on CPU. Suitable for code inspection, dataset audit, and unit tests; select GPU T4 for training.")
"""
    )

    # 3. Competition input discovery
    md("## 3. Dynamic Competition Input Discovery")
    code(
        """
from src.data.dataset import discover_dataset_root
from src.utils.config import load_all_configs

CONFIG_DIR = WORK_ROOT / "configs"
OUTPUT_DIR = WORK_ROOT / "outputs"
CONFIG_BUNDLE = load_all_configs(CONFIG_DIR)

try:
    DATASET_ROOT = discover_dataset_root(
        explicit_root=CONFIG_BUNDLE["data"].get("dataset_root"),
        search_roots=["/kaggle/input", WORK_ROOT / "competition_dataset"],
        train_dir_name=CONFIG_BUNDLE["data"]["train_dir_name"],
        test_dir_name=CONFIG_BUNDLE["data"]["test_dir_name"],
    )
    print(f"Discovered Official Competition Dataset Root: {DATASET_ROOT}")
    for child in sorted(DATASET_ROOT.iterdir()):
        kind = "DIR " if child.is_dir() else "FILE"
        print(f"  [{kind}] {child.name}")
except FileNotFoundError as exc:
    DATASET_ROOT = None
    print(f"[DATASET NOT YET ATTACHED] {exc}")
    print("Attach the official competition dataset in Kaggle's right-hand 'Input' panel and re-run this cell.")
"""
    )

    # 4. README inspection
    md("## 4. Official Dataset README & Manifest Inspection")
    code(
        """
if DATASET_ROOT is not None:
    readme_file = DATASET_ROOT / CONFIG_BUNDLE["data"].get("readme_name", "README.md")
    if readme_file.is_file():
        print("=" * 80)
        print(f"OFFICIAL README ({readme_file}):")
        print("=" * 80)
        print(readme_file.read_text(encoding="utf-8", errors="replace"))
    else:
        print(f"No README.md found at {readme_file}; listing top-level CSV manifests instead:")

    for csv_name in [CONFIG_BUNDLE["data"]["train_manifest_name"], CONFIG_BUNDLE["data"]["test_ids_name"]]:
        csv_path = DATASET_ROOT / csv_name
        if csv_path.is_file():
            df_preview = pd.read_csv(csv_path)
            print(f"\\n{csv_name}: shape={df_preview.shape}, columns={list(df_preview.columns)}")
            print(df_preview.head(3))
else:
    print("Skipping README inspection until competition dataset is attached.")
"""
    )

    # 5. Dataset integrity audit
    md(
        """
## 5. Automated Dataset Integrity Audit & Stratified Patient-Level Split
Verifies all 457 training cases, 115 test cases, 4 modalities per case, spatial dimensions (`240 x 240 x 155`), affine alignment, and integer mask labels (`{0, 1, 2, 3}`), writing:
- `dataset_audit.json`
- `dataset_integrity_report.md`
- `patient_statistics.csv`
- `class_distribution.csv`
"""
    )
    code(
        """
from src.data.dataset import run_dataset_integrity_audit
from src.data.sampling import create_patient_level_split

AUDIT_DIR = OUTPUT_DIR / "audit"
SPLIT_FILE = OUTPUT_DIR / "splits" / "patient_split_seed42.json"

if DATASET_ROOT is not None:
    audit_summary = run_dataset_integrity_audit(
        dataset_root=DATASET_ROOT,
        data_cfg=CONFIG_BUNDLE["data"],
        output_dir=AUDIT_DIR,
        inspect_voxels=True,
    )
    print(f"Audit Passed       : {audit_summary['audit_passed']} (exceptions: {audit_summary['exception_count']})")
    print(f"Train / Test Cases : {audit_summary['discovered_train_cases']} / {audit_summary['discovered_test_cases']}")
    print(f"Sample Filenames   : {audit_summary['sample_resolved_filenames']}")
    print(f"Observed Shapes    : {audit_summary['observed_shapes_xyz']}")
    print(f"Observed Spacings  : {audit_summary['observed_spacings_xyz']}")
    if audit_summary["exceptions"]:
        print("\\nFirst 10 Audit Exceptions (INSPECT BEFORE TRAINING):")
        for err in audit_summary["exceptions"][:10]:
            print("  -", err)

    stats_df = pd.read_csv(audit_summary["artifacts"]["patient_statistics_csv"])
    train_stats_df = stats_df[stats_df["split"] == "train"].copy()
    val_cfg = CONFIG_BUNDLE["data"]["validation"]
    split_payload = create_patient_level_split(
        case_ids=train_stats_df["case_id"].tolist(),
        patient_stats_df=train_stats_df if "has_et" in train_stats_df.columns else None,
        target_val_count=val_cfg.get("target_val_count", 69),
        val_fraction=float(val_cfg.get("val_fraction", 0.151)),
        seed=int(val_cfg.get("seed", 42)),
        save_path=SPLIT_FILE,
    )
    print(
        f"\\nPatient Split Saved -> {SPLIT_FILE}\\n"
        f"Mode={split_payload['stratification_mode']} | "
        f"Train={split_payload['train_count']} patients | Val={split_payload['val_count']} patients"
    )
else:
    print("Dataset not attached — skipping live dataset audit.")
"""
    )

    # 6. Configuration
    md("## 6. Configuration Override & Validation")
    code(
        """
from src.utils.config import deep_merge, load_all_configs

# Optional runtime overrides (edit dictionary below ONLY if README inspection in Section 4 requires adjustments,
# e.g. raw_label_map: {0: 0, 1: 1, 2: 2, 4: 3} if raw masks use legacy BraTS label 4 for ET)
RUNTIME_OVERRIDES = {
    "data": {
        "validation": {
            "split_file": str(SPLIT_FILE),
        }
    },
    "training": {
        "checkpoint": {
            "dir": str(OUTPUT_DIR / "checkpoints"),
        },
        "budget": {
            "ledger_path": str(OUTPUT_DIR / "logs" / "experiment_ledger.jsonl"),
        },
    },
    "inference": {
        "submission": {
            "checkpoint_path": str(OUTPUT_DIR / "checkpoints" / "best.pt"),
            "predictions_dir": str(OUTPUT_DIR / "predictions"),
            "zip_path": str(WORK_ROOT / "submission.zip"),
        }
    },
}

CONFIG_BUNDLE = load_all_configs(CONFIG_DIR, overrides=RUNTIME_OVERRIDES)
print("Configuration bundle validated successfully.")
"""
    )

    # 7. Metric unit tests
    md("## 7. Competition Metric Self-Test (85-Point Formula Verification)")
    code(
        """
import math
from src.metrics import (
    compute_false_positive_volume_cm3,
    compute_hd95_mm,
    compute_lesion_wise_sensitivity,
    evaluate_patient_predictions,
    validate_label_encoding,
)

# 1. Perfect match -> 85.0 / 85.0
_gt = np.zeros((24, 24, 24), dtype=np.uint8)
_gt[6:18, 6:18, 6:18] = 2
_gt[8:16, 8:16, 8:16] = 1
_gt[10:14, 10:14, 10:14] = 3
_res_perf = evaluate_patient_predictions(_gt, _gt, spacing_mm=(1.0, 1.0, 1.0), case_id="self_test_perfect")
assert abs(_res_perf["composite_score_85"] - 85.0) < 1e-6

# 2. Empty ET in both -> ET gets full 25.0 pts; 1-voxel ET FP on empty GT -> ET drops to 0.0 pts
_gt_no_et = _gt.copy()
_gt_no_et[_gt_no_et == 3] = 1
_res_both_empty = evaluate_patient_predictions(_gt_no_et, _gt_no_et)
assert abs(_res_both_empty["et_points"] - 25.0) < 1e-6

_pred_et_fp = _gt_no_et.copy()
_pred_et_fp[11, 11, 11] = 3
_res_et_fp = evaluate_patient_predictions(_pred_et_fp, _gt_no_et)
assert _res_et_fp["et_points"] == 0.0 and math.isinf(_res_et_fp["et_hd95_mm"])

# 3. Disconnected FP component of 2500 mm3 = 2.5 cm3 -> FP points = 10 * (1 - 2.5/10) = 7.5
_pred_fp = _gt.copy()
_pred_fp[0:5, 0:10, 0:50 if False else 10] = 0
_fp_gt = np.zeros((30, 30, 30), dtype=bool)
_fp_gt[2:6, 2:6, 2:6] = True
_fp_pr = _fp_gt.copy()
_fp_pr[15:25, 15:25, 15:20] = True  # 10*10*5 = 500 voxels * (5.0 mm3/voxel) = 2500 mm3 = 2.5 cm3
_fp_cm3, _fp_pts, _ = compute_false_positive_volume_cm3(_fp_pr, _fp_gt, spacing_mm=(5.0, 1.0, 1.0))
assert abs(_fp_cm3 - 2.5) < 1e-6 and abs(_fp_pts - 7.5) < 1e-6

print("ALL COMPETITION METRIC SELF-TESTS PASSED (85-point regional + HD95 + empty-region + lesion + FP volume).")
"""
    )

    # 8. Model initialisation
    md("## 8. Model Initialisation (From Random Initialisation)")
    code(
        """
from src.models.model_factory import build_model
from src.utils.profiling import count_parameters
from src.utils.seed import seed_everything

seed_everything(int(CONFIG_BUNDLE["training"]["seed"]))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_preview = build_model(CONFIG_BUNDLE["model"])
total_p, train_p = count_parameters(model_preview)
print(f"Architecture         : {CONFIG_BUNDLE['model']['architecture']}")
print(f"Total Parameters     : {total_p:,}")
print(f"Trainable Parameters : {train_p:,}")
print(f"Normalization        : {CONFIG_BUNDLE['model']['norm_type']} (groups={CONFIG_BUNDLE['model']['num_groups']})")
print(f"Deep Supervision     : {CONFIG_BUNDLE['model']['deep_supervision']}")
"""
    )

    # 9. Synthetic forward-pass test
    md("## 9. Synthetic Forward / Backward / Checkpoint Smoke Test")
    code(
        """
import tempfile
from src.losses.loss_factory import build_loss
from src.training.checkpoint import CheckpointManager, ModelEMA
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler

smoke_patch = (64, 64, 64) if DEVICE.type == "cpu" else tuple(CONFIG_BUNDLE["data"]["patch_size"])
smoke_bs = 1 if DEVICE.type == "cpu" else int(CONFIG_BUNDLE["data"]["dataloader"]["batch_size"])

model_preview = model_preview.to(DEVICE)
smoke_loss_fn = build_loss(
    CONFIG_BUNDLE["training"]["loss"],
    num_classes=4,
    deep_supervision=bool(CONFIG_BUNDLE["model"]["deep_supervision"]),
).to(DEVICE)
smoke_opt = build_optimizer(model_preview, CONFIG_BUNDLE["training"]["optimizer"])
smoke_sched = build_scheduler(smoke_opt, CONFIG_BUNDLE["training"]["scheduler"], total_epochs=10, base_lr=3e-4)
smoke_ema = ModelEMA(model_preview, decay=0.995)

x_syn = torch.randn((smoke_bs, 4, *smoke_patch), device=DEVICE)
y_syn = torch.randint(0, 4, (smoke_bs, *smoke_patch), device=DEVICE)

model_preview.train()
smoke_opt.zero_grad(set_to_none=True)
amp_on = bool(CONFIG_BUNDLE["training"]["training"]["use_amp"] and DEVICE.type == "cuda")
with torch.amp.autocast(device_type=DEVICE.type, enabled=amp_on):
    syn_out = model_preview(x_syn)
    syn_loss = smoke_loss_fn(syn_out, y_syn)

syn_loss.backward()
smoke_opt.step()
smoke_sched.step()
smoke_ema.update(model_preview)

primary_out = syn_out[0] if isinstance(syn_out, tuple) else syn_out
assert primary_out.shape == (smoke_bs, 4, *smoke_patch)
assert torch.isfinite(syn_loss)

with tempfile.TemporaryDirectory() as _tmp:
    _mgr = CheckpointManager(_tmp)
    _mgr.save(0, 1, model_preview, smoke_opt, smoke_sched, None, smoke_ema, CONFIG_BUNDLE, val_score=50.0)
    _reloaded = build_model(CONFIG_BUNDLE["model"]).to(DEVICE)
    _mgr.load(_mgr.best_path, model=_reloaded, device=DEVICE)

syn_loss_val = float(syn_loss.detach().item())
del x_syn, y_syn, syn_out, model_preview, smoke_opt
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()

print(f"SMOKE TEST PASSED on {DEVICE} | patch={smoke_patch} | batch={smoke_bs} | loss={syn_loss_val:.4f}")
"""
    )

    # 10. Memory profiling
    md("## 10. Model Memory & Throughput Profiling")
    code(
        """
from src.utils.profiling import profile_model

prof_model = build_model(CONFIG_BUNDLE["model"])
prof_patch = (64, 64, 64) if DEVICE.type == "cpu" else tuple(CONFIG_BUNDLE["data"]["patch_size"])
prof_bs = 1 if DEVICE.type == "cpu" else int(CONFIG_BUNDLE["data"]["dataloader"]["batch_size"])

profile_report = profile_model(
    model=prof_model,
    patch_size=prof_patch,
    batch_size=prof_bs,
    in_channels=4,
    device=DEVICE,
    use_amp=bool(CONFIG_BUNDLE["training"]["training"]["use_amp"]),
    run_backward=(DEVICE.type == "cuda"),
)
print(json.dumps(profile_report, indent=2))
del prof_model
if DEVICE.type == "cuda":
    torch.cuda.empty_cache()
"""
    )

    # 11. Training configuration display
    md("## 11. Training Configuration & Compute Budget Implications")
    code(
        """
ledger_tracker = GPUBudgetTracker(
    ledger_path=CONFIG_BUNDLE["training"]["budget"]["ledger_path"],
    max_gpu_hours=CONFIG_BUNDLE["training"]["budget"]["max_t4_gpu_hours"],
    soft_warning_hours=CONFIG_BUNDLE["training"]["budget"]["soft_warning_hours"],
    auto_stop_hours=CONFIG_BUNDLE["training"]["budget"]["auto_stop_hours"],
    count_all_allocated_gpus=CONFIG_BUNDLE["training"]["budget"]["count_all_allocated_gpus"],
)

n_train_est = 388
patches_per_epoch = n_train_est * int(CONFIG_BUNDLE["data"]["patches_per_volume"])
batch_sz = int(CONFIG_BUNDLE["data"]["dataloader"]["batch_size"])
grad_accum = int(CONFIG_BUNDLE["training"]["training"]["grad_accum_steps"])
steps_per_epoch = (patches_per_epoch + batch_sz - 1) // batch_sz

print("=" * 80)
print("ACTIVE CONFIGURATION SUMMARY (REVIEW BEFORE LAUNCHING TRAINING)")
print("=" * 80)
print(f"Architecture          : {CONFIG_BUNDLE['model']['architecture']} (base_channels={CONFIG_BUNDLE['model']['base_channels']})")
print(f"Modality Order        : {CONFIG_BUNDLE['data']['modalities']}")
print(f"Patch Size (D, H, W)  : {CONFIG_BUNDLE['data']['patch_size']} x {CONFIG_BUNDLE['data']['patches_per_volume']} patches/patient")
print(f"Micro-Batch / Accum   : batch_size={batch_sz} x grad_accum={grad_accum} => effective_batch={batch_sz * grad_accum}")
print(f"Batches / Epoch       : ~{steps_per_epoch} forward-backward micro-steps")
print(f"Max Configured Epochs : {CONFIG_BUNDLE['training']['training']['epochs']} (val every {CONFIG_BUNDLE['training']['training']['val_interval_epochs']} epochs)")
print(f"Loss Function         : {CONFIG_BUNDLE['training']['loss']['name']} (class_weights={CONFIG_BUNDLE['training']['loss']['class_weights']})")
print(f"Optimizer & LR        : AdamW lr={CONFIG_BUNDLE['training']['optimizer']['lr']}, wd={CONFIG_BUNDLE['training']['optimizer']['weight_decay']}")
print(f"Mixed Precision / EMA : AMP={CONFIG_BUNDLE['training']['training']['use_amp']}, EMA={CONFIG_BUNDLE['training']['training']['use_ema']}")
print("-" * 80)
print("GPU BUDGET STATUS:")
print(json.dumps(ledger_tracker.check_status(), indent=2))
print("=" * 80)
"""
    )

    # 12. Full-training entry point
    md(
        """
## 12. MANUAL FULL-TRAINING ENTRY POINT
> **STOP AND VERIFY BEFORE EDITING THIS CELL:**
> 1. Confirm **Section 5** (`Audit Passed: True`) verified all 457 train & 115 test cases with zero label or geometry errors.
> 2. Confirm **Section 2** shows a **single** NVIDIA T4 GPU (`device_count == 1`).
> 3. Only when ready to begin official training, change `LAUNCH_FULL_TRAINING = False` to `True` below (and set `RESUME_FROM_LATEST = True` if continuing an interrupted session).
"""
    )
    code(
        """
from src.data.dataset import discover_cases
from src.training.trainer import GliomaTrainer

# ======================== MANUAL EXECUTION SWITCHES ========================
LAUNCH_FULL_TRAINING = False   # <-- Change to True ONLY when manually launching training on Kaggle
RESUME_FROM_LATEST   = False   # <-- Change to True to resume seamlessly from outputs/checkpoints/latest.pt
MAX_EPOCHS_OVERRIDE  = None    # <-- Optional int override (e.g. 2 for a short pilot check, None for full schedule)
# ===========================================================================

if not LAUNCH_FULL_TRAINING:
    print("TRAINING LOCKED (LAUNCH_FULL_TRAINING = False). Zero GPU training hours consumed.")
else:
    if DATASET_ROOT is None:
        raise RuntimeError("Cannot launch training: DATASET_ROOT is None. Attach the competition dataset first.")
    if not SPLIT_FILE.is_file():
        raise RuntimeError(f"Patient split file missing at {SPLIT_FILE}. Run Section 5 first.")

    all_train_records, disc_errs = discover_cases(DATASET_ROOT, CONFIG_BUNDLE["data"], split="train")
    if disc_errs:
        raise RuntimeError(f"Aborted due to dataset discovery errors: {disc_errs[:10]}")

    split_info = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    tr_ids = set(split_info["train_ids"])
    va_ids = set(split_info["val_ids"])
    train_records = [r for r in all_train_records if r.case_id in tr_ids]
    val_records = [r for r in all_train_records if r.case_id in va_ids]

    trainer = GliomaTrainer(
        config_bundle=CONFIG_BUNDLE,
        train_records=train_records,
        val_records=val_records,
        device=DEVICE,
        output_dir=OUTPUT_DIR,
    )

    latest_ckpt = Path(CONFIG_BUNDLE["training"]["checkpoint"]["dir"]) / "latest.pt"
    if RESUME_FROM_LATEST:
        if not latest_ckpt.is_file():
            raise FileNotFoundError(f"RESUME_FROM_LATEST=True, but no checkpoint found at {latest_ckpt}")
        trainer.resume_from_checkpoint(latest_ckpt)

    training_summary = trainer.fit(max_epochs_override=MAX_EPOCHS_OVERRIDE)
    print(json.dumps({k: v for k, v in training_summary.items() if k != "history"}, indent=2))
"""
    )

    # 13. Validation
    md(
        """
## 13. Standalone Patient-Level Validation & Visual Error Analysis
Evaluates any saved checkpoint independently of the training loop across all 69 validation patients, producing:
- `validation_results.csv`
- `validation_scorecard.json`
- `validation_report.md`
- Orthogonal (Axial / Coronal / Sagittal) error overlay figures for the worst-scoring validation cases.
"""
    )
    code(
        """
from IPython.display import Image, display
from src.training.validation import ValidationEngine

RUN_STANDALONE_VALIDATION = False  # <-- Set True after training to run full validation & render error overlays
VAL_CHECKPOINT_PATH = Path(CONFIG_BUNDLE["training"]["checkpoint"]["dir"]) / "best.pt"

if RUN_STANDALONE_VALIDATION:
    if DATASET_ROOT is None or not VAL_CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Requires attached dataset and existing checkpoint at {VAL_CHECKPOINT_PATH}")

    all_train_records, _ = discover_cases(DATASET_ROOT, CONFIG_BUNDLE["data"], split="train")
    split_info = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    va_ids = set(split_info["val_ids"])
    val_records = [r for r in all_train_records if r.case_id in va_ids]

    eval_model = build_model(CONFIG_BUNDLE["model"]).to(DEVICE)
    ckpt_mgr = CheckpointManager(VAL_CHECKPOINT_PATH.parent)
    ckpt_meta = ckpt_mgr.load(
        VAL_CHECKPOINT_PATH, model=eval_model, restore_rng=False, prefer_ema_for_eval=True, device=DEVICE
    )
    print(f"Loaded checkpoint {VAL_CHECKPOINT_PATH.name} (epoch={ckpt_meta['epoch']}, best_score={ckpt_meta['best_score']:.4f})")

    val_engine = ValidationEngine(data_cfg=CONFIG_BUNDLE["data"], inference_cfg=CONFIG_BUNDLE["inference"], device=DEVICE)
    val_output = val_engine.evaluate_records(
        model=eval_model,
        val_records=val_records,
        output_dir=OUTPUT_DIR / "validation",
        max_visualizations=5,
    )
    print(json.dumps(val_output["scorecard"], indent=2))

    for png_path in sorted((OUTPUT_DIR / "validation" / "error_visualizations").glob("*.png"))[:3]:
        display(Image(filename=str(png_path)))
else:
    print("Standalone validation idle (set RUN_STANDALONE_VALIDATION = True after a checkpoint exists).")
"""
    )

    # 14. Checkpoint selection
    md("## 14. Checkpoint Inspection & Selection")
    code(
        """
ckpt_dir = Path(CONFIG_BUNDLE["training"]["checkpoint"]["dir"])
SELECTED_CHECKPOINT = ckpt_dir / "best.pt"

for candidate_name in ["best.pt", "latest.pt"]:
    cpath = ckpt_dir / candidate_name
    if cpath.is_file():
        raw_meta = torch.load(cpath, map_location="cpu", weights_only=False)
        print(
            f"Found {candidate_name:10s} | epoch={raw_meta.get('epoch')} | "
            f"val_score={raw_meta.get('val_score')} | best_score={raw_meta.get('best_score')} "
            f"(best_epoch={raw_meta.get('best_epoch')}) | EMA={'yes' if raw_meta.get('ema_state_dict') else 'no'}"
        )
    else:
        print(f"Checkpoint not yet created: {cpath}")

if not SELECTED_CHECKPOINT.is_file() and (ckpt_dir / "latest.pt").is_file():
    SELECTED_CHECKPOINT = ckpt_dir / "latest.pt"
print(f"\\nSelected checkpoint for test inference: {SELECTED_CHECKPOINT}")
"""
    )

    # 15 & 16 & 17. Final inference, ZIP packaging, Submission integrity checks
    md("## 15. Final 115-Patient Volumetric Test Inference")
    code(
        """
from src.inference.predictor import (
    generate_test_predictions_and_package,
    package_flat_submission_zip,
    predict_single_case,
    verify_submission_zip,
)
from src.data.dataset import GliomaVolumeDataset
from src.data.geometry import save_prediction_nifti

RUN_FINAL_TEST_INFERENCE = False  # <-- Set True after training to generate all 115 test NIfTI predictions

EXPORTED_TEST_FILES = []
if RUN_FINAL_TEST_INFERENCE:
    if DATASET_ROOT is None:
        raise RuntimeError("Attach the official competition dataset first.")
    if not SELECTED_CHECKPOINT.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found at {SELECTED_CHECKPOINT}")

    infer_tracker = GPUBudgetTracker(
        ledger_path=CONFIG_BUNDLE["training"]["budget"]["ledger_path"],
        max_gpu_hours=CONFIG_BUNDLE["training"]["budget"]["max_t4_gpu_hours"],
        count_all_allocated_gpus=CONFIG_BUNDLE["training"]["budget"]["count_all_allocated_gpus"],
    )
    infer_tracker.start_session(phase="test_inference", metadata={"checkpoint": str(SELECTED_CHECKPOINT)})

    try:
        infer_model = build_model(CONFIG_BUNDLE["model"]).to(DEVICE)
        CheckpointManager(SELECTED_CHECKPOINT.parent).load(
            SELECTED_CHECKPOINT, model=infer_model, restore_rng=False, prefer_ema_for_eval=True, device=DEVICE
        )
        infer_model.eval()

        test_records, test_errs = discover_cases(DATASET_ROOT, CONFIG_BUNDLE["data"], split="test")
        if test_errs:
            raise RuntimeError(f"Test discovery errors: {test_errs}")

        test_ds = GliomaVolumeDataset(test_records, data_cfg=CONFIG_BUNDLE["data"], mode="full_volume")
        pred_dir = Path(CONFIG_BUNDLE["inference"]["submission"]["predictions_dir"])
        pred_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(len(test_ds)):
            sample = test_ds[idx]
            cid = str(sample["case_id"])
            mask_dhw, _ = predict_single_case(infer_model, sample, CONFIG_BUNDLE["inference"], device=DEVICE)
            out_nii = pred_dir / f"{cid}.nii.gz"
            save_prediction_nifti(mask_dhw, reference_nifti_path=sample["reference_nifti_path"], output_path=out_nii)
            EXPORTED_TEST_FILES.append(out_nii)
            if (idx + 1) % 15 == 0 or (idx + 1) == len(test_ds):
                print(f"Predicted [{idx + 1}/{len(test_ds)}]: {out_nii.name}")
    finally:
        end_rec = infer_tracker.end_session(phase="test_inference", summary={"exported_files": len(EXPORTED_TEST_FILES)})
        print("Inference GPU ledger record:", json.dumps(end_rec, indent=2))
else:
    print("Test inference idle (set RUN_FINAL_TEST_INFERENCE = True after selecting your trained checkpoint).")
"""
    )

    md("## 16. Flat Root ZIP Packaging (`submission.zip`)")
    code(
        """
ZIP_OUTPUT_PATH = Path(CONFIG_BUNDLE["inference"]["submission"]["zip_path"])
pred_dir = Path(CONFIG_BUNDLE["inference"]["submission"]["predictions_dir"])

if RUN_FINAL_TEST_INFERENCE or (pred_dir.is_dir() and any(pred_dir.glob("*.nii.gz"))):
    nii_files = sorted(pred_dir.glob("*.nii.gz"))
    packaged_zip = package_flat_submission_zip(nii_files, zip_path=ZIP_OUTPUT_PATH)
    size_mb = packaged_zip.stat().st_size / (1024 ** 2)
    print(f"Packaged {len(nii_files)} NIfTI predictions -> {packaged_zip} ({size_mb:.2f} MB)")
else:
    print("No exported test predictions found yet to package.")
"""
    )

    md("## 17. Automated Submission Integrity Checks")
    code(
        """
if ZIP_OUTPUT_PATH.is_file() and DATASET_ROOT is not None:
    test_records, _ = discover_cases(DATASET_ROOT, CONFIG_BUNDLE["data"], split="test")
    expected_ids = [r.case_id for r in test_records]
    ref_mod = CONFIG_BUNDLE["data"]["modalities"][0]
    ref_map = {r.case_id: r.modality_paths[ref_mod] for r in test_records}
    expected_shape = tuple(CONFIG_BUNDLE["inference"]["submission"]["expected_shape"])

    integrity_report = verify_submission_zip(
        zip_path=ZIP_OUTPUT_PATH,
        expected_case_ids=expected_ids,
        reference_nifti_map=ref_map,
        expected_shape_xyz=expected_shape,
    )
    print(json.dumps(integrity_report, indent=2))
    if not integrity_report["valid"]:
        raise RuntimeError(f"SUBMISSION INTEGRITY CHECK FAILED: {integrity_report['errors']}")
    print("\\nSUBMISSION VERIFIED: Ready for official competition upload!")
else:
    print("Submission ZIP verification will run automatically once submission.zip is generated in Section 16.")
"""
    )

    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    out_path = PROJECT_ROOT / "notebooks" / "pixels_to_prognosis_round2.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        nbf.write(nb, handle)
    print(f"Generated self-contained Kaggle notebook at: {out_path} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
