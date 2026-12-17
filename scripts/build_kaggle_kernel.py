"""Build a self-contained Kaggle kernel folder (script + kernel-metadata.json) embedding this project's code.

Usage: python scripts/build_kaggle_kernel.py --mode smoke|full [--epochs N] [--train-budget-hours H] [--val-interval K]
"""
import argparse, base64, io, json, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["smoke", "full"], required=True)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--train-budget-hours", type=float, default=0.5)
ap.add_argument("--val-interval", type=int, default=1)
ap.add_argument("--slug", default=None)
ap.add_argument("--username", required=True)
a = ap.parse_args()

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for sub in ("src", "configs", "scripts"):
        for p in sorted((ROOT / sub).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("kaggle_pipeline"):
                tar.add(p, arcname=str(p.relative_to(ROOT)).replace("\\", "/"))
code_b64 = base64.b64encode(buf.getvalue()).decode()

tpl = (ROOT / "scripts" / "kaggle_pipeline_template.py").read_text(encoding="utf-8")
script = (tpl.replace("__MODE__", a.mode).replace("__EPOCHS__", str(a.epochs))
          .replace("__TRAIN_BUDGET_HOURS__", str(a.train_budget_hours))
          .replace("__VAL_INTERVAL__", str(a.val_interval)).replace("__CODE_B64__", code_b64))

slug = a.slug or f"p2p-r2-{a.mode}"
out = ROOT / "kaggle_kernel" / a.mode
out.mkdir(parents=True, exist_ok=True)
(out / "pipeline.py").write_text(script, encoding="utf-8", newline="\n")
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": f"{a.username}/{slug}",
    "title": slug,
    "code_file": "pipeline.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": False,
    "machine_shape": "NvidiaTeslaT4",
    "competition_sources": ["pixels-to-prognosis"],
    "dataset_sources": [],
    "kernel_sources": [],
}, indent=2), encoding="utf-8")
print(f"built {out} ({len(code_b64)//1024} KB embedded code)")
