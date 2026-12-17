"""CLI entry point to discover and audit the competition dataset without starting training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.data.dataset import discover_dataset_root, run_dataset_integrity_audit
from src.data.sampling import create_patient_level_split
from src.utils.config import load_all_configs


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Pixels to Prognosis Round 2 dataset & build patient split.")
    parser.add_argument("--config-dir", type=str, default="configs", help="Directory containing YAML configs.")
    parser.add_argument("--dataset-root", type=str, default=None, help="Explicit dataset root (auto-discovered if omitted).")
    parser.add_argument("--output-dir", type=str, default="outputs/audit", help="Output directory for audit reports.")
    parser.add_argument("--skip-voxel-scan", action="store_true", help="Inspect NIfTI headers only without reading mask voxels.")
    args = parser.parse_args()

    bundle = load_all_configs(args.config_dir)
    data_cfg = bundle["data"]

    root = discover_dataset_root(
        explicit_root=args.dataset_root or data_cfg.get("dataset_root"),
        train_dir_name=data_cfg.get("train_dir_name", "train"),
        test_dir_name=data_cfg.get("test_dir_name", "test_inputs"),
    )

    summary = run_dataset_integrity_audit(
        dataset_root=root,
        data_cfg=data_cfg,
        output_dir=args.output_dir,
        inspect_voxels=not args.skip_voxel_scan,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "exceptions"}, indent=2))

    if summary["discovered_train_cases"] >= 4:
        stats_df = pd.read_csv(summary["artifacts"]["patient_statistics_csv"])
        train_df = stats_df[stats_df["split"] == "train"].copy()
        val_cfg = data_cfg.get("validation", {})
        split_info = create_patient_level_split(
            case_ids=train_df["case_id"].tolist(),
            patient_stats_df=train_df if "has_et" in train_df.columns else None,
            target_val_count=val_cfg.get("target_val_count", 69),
            val_fraction=float(val_cfg.get("val_fraction", 0.151)),
            seed=int(val_cfg.get("seed", 42)),
            save_path=val_cfg.get("split_file", "outputs/splits/patient_split_seed42.json"),
        )
        print(
            f"Created patient-level split ({split_info['stratification_mode']}): "
            f"{split_info['train_count']} train / {split_info['val_count']} val patients."
        )

    return 0 if summary["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
