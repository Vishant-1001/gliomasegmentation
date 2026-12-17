"""Standalone test-set volumetric inference, NIfTI prediction export, and ZIP verification script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.data.dataset import discover_dataset_root
from src.inference.predictor import generate_test_predictions_and_package
from src.models.model_factory import build_model
from src.training.checkpoint import CheckpointManager
from src.utils.config import load_all_configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate all 115 test NIfTI predictions and package submission.zip.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained checkpoint (default from inference.yaml).")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--zip-path", type=str, default=None)
    args = parser.parse_args()

    bundle = load_all_configs(args.config_dir)
    data_cfg = bundle["data"]
    inf_cfg = bundle["inference"]

    if args.zip_path:
        inf_cfg["submission"]["zip_path"] = args.zip_path

    ckpt_path = Path(args.checkpoint or inf_cfg["submission"]["checkpoint_path"])
    root = discover_dataset_root(
        explicit_root=args.dataset_root or data_cfg.get("dataset_root"),
        train_dir_name=data_cfg.get("train_dir_name", "train"),
        test_dir_name=data_cfg.get("test_dir_name", "test_inputs"),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(bundle["model"]).to(device)
    ckpt_mgr = CheckpointManager(ckpt_path.parent)
    ckpt_mgr.load(ckpt_path, model=model, restore_rng=False, prefer_ema_for_eval=True, device=device)

    verification = generate_test_predictions_and_package(
        model=model,
        dataset_root=root,
        data_cfg=data_cfg,
        inference_cfg=inf_cfg,
        device=device,
    )
    print(json.dumps(verification, indent=2))
    return 0 if verification["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
