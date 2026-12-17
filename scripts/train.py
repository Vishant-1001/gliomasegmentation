"""Manual CLI entry point for training on Kaggle (requires explicit --confirm-train flag)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.dataset import discover_cases, discover_dataset_root
from src.data.sampling import create_patient_level_split
from src.training.trainer import GliomaTrainer
from src.utils.config import load_all_configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Train glioma segmentation model from scratch.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--resume", type=str, default=None, help="Path to latest.pt checkpoint to resume.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    parser.add_argument(
        "--confirm-train",
        action="store_true",
        help="Mandatory safety gate confirming intentional manual launch of full training.",
    )
    args = parser.parse_args()

    bundle = load_all_configs(args.config_dir)
    if not args.confirm_train:
        print("DRY-RUN ONLY: Full training was NOT started because --confirm-train was not passed.")
        print("Configured training summary:")
        print(json.dumps({"model": bundle["model"], "training": bundle["training"]}, indent=2))
        return 0

    data_cfg = bundle["data"]
    root = discover_dataset_root(
        explicit_root=args.dataset_root or data_cfg.get("dataset_root"),
        train_dir_name=data_cfg.get("train_dir_name", "train"),
        test_dir_name=data_cfg.get("test_dir_name", "test_inputs"),
    )

    all_train_records, errors = discover_cases(root, data_cfg, split="train")
    if errors:
        raise RuntimeError(f"Cannot start training with dataset discovery errors: {errors[:10]}")

    val_cfg = data_cfg.get("validation", {})
    split_file = Path(val_cfg.get("split_file", Path(args.output_dir) / "splits" / "patient_split_seed42.json"))
    if split_file.is_file():
        split_data = json.loads(split_file.read_text(encoding="utf-8"))
    else:
        stats_csv = Path(args.output_dir) / "audit" / "patient_statistics.csv"
        stats_df = pd.read_csv(stats_csv) if stats_csv.is_file() else None
        if stats_df is not None and "split" in stats_df.columns:
            stats_df = stats_df[stats_df["split"] == "train"].copy()
        split_data = create_patient_level_split(
            case_ids=[r.case_id for r in all_train_records],
            patient_stats_df=stats_df,
            target_val_count=val_cfg.get("target_val_count", 69),
            val_fraction=float(val_cfg.get("val_fraction", 0.151)),
            seed=int(val_cfg.get("seed", 42)),
            save_path=split_file,
        )

    train_id_set = set(split_data["train_ids"])
    val_id_set = set(split_data["val_ids"])
    train_records = [r for r in all_train_records if r.case_id in train_id_set]
    val_records = [r for r in all_train_records if r.case_id in val_id_set]

    trainer = GliomaTrainer(
        config_bundle=bundle,
        train_records=train_records,
        val_records=val_records,
        output_dir=args.output_dir,
    )
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)

    summary = trainer.fit(max_epochs_override=args.epochs)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
