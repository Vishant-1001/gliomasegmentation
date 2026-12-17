"""Standalone checkpoint validation & visual error-analysis CLI script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.data.dataset import discover_cases, discover_dataset_root
from src.models.model_factory import build_model
from src.training.checkpoint import CheckpointManager
from src.training.validation import ValidationEngine
from src.utils.config import load_all_configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on the patient-level validation split.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt or latest.pt.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--split-file", type=str, default="outputs/splits/patient_split_seed42.json")
    parser.add_argument("--output-dir", type=str, default="outputs/validation")
    parser.add_argument("--visualize-worst", type=int, default=5, help="Render error figures for N worst cases.")
    args = parser.parse_args()

    bundle = load_all_configs(args.config_dir)
    data_cfg = bundle["data"]
    root = discover_dataset_root(
        explicit_root=args.dataset_root or data_cfg.get("dataset_root"),
        train_dir_name=data_cfg.get("train_dir_name", "train"),
        test_dir_name=data_cfg.get("test_dir_name", "test_inputs"),
    )

    all_train, errs = discover_cases(root, data_cfg, split="train")
    if errs:
        raise RuntimeError(f"Dataset discovery errors: {errs[:10]}")

    split_data = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    val_ids = set(split_data["val_ids"])
    val_records = [r for r in all_train if r.case_id in val_ids]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(bundle["model"]).to(device)
    ckpt_mgr = CheckpointManager(Path(args.checkpoint).parent)
    ckpt_mgr.load(args.checkpoint, model=model, restore_rng=False, prefer_ema_for_eval=True, device=device)

    engine = ValidationEngine(data_cfg=data_cfg, inference_cfg=bundle["inference"], device=device)
    result = engine.evaluate_records(
        model=model,
        val_records=val_records,
        output_dir=args.output_dir,
        max_visualizations=args.visualize_worst,
    )
    print(json.dumps(result["scorecard"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
