"""Profile model parameter counts, memory footprint, tensor shapes, and single-pass latency."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_factory import build_model
from src.utils.config import load_all_configs
from src.utils.logging import detect_gpu_environment
from src.utils.profiling import profile_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile SegResUNet3D parameters, memory, and single-step duration.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--patch-size", type=int, nargs=3, default=None)
    parser.add_argument("--backward", action="store_true", help="Include backward pass in profiling measurement.")
    args = parser.parse_args()

    bundle = load_all_configs(args.config_dir)
    model = build_model(bundle["model"])

    patch_size = args.patch_size or bundle["data"].get("patch_size", [128, 128, 128])
    batch_size = args.batch_size or int(bundle["data"].get("dataloader", {}).get("batch_size", 2))
    use_amp = bool(bundle["training"].get("training", {}).get("use_amp", True))

    report = {
        "hardware": detect_gpu_environment(),
        "profile": profile_model(
            model=model,
            patch_size=patch_size,
            batch_size=batch_size,
            in_channels=int(bundle["model"]["in_channels"]),
            use_amp=use_amp,
            run_backward=args.backward,
        ),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
