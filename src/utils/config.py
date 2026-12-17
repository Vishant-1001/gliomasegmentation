"""YAML configuration loader, deep-merge helper, and schema validation."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml


class ConfigError(ValueError):
    """Raised when configuration values violate competition or architectural rules."""


def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML configuration file safely."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def deep_merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overrides`` into a deep copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_all_configs(
    config_dir: Union[str, Path] = "configs",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load and validate ``model.yaml``, ``data.yaml``, ``training.yaml``, and ``inference.yaml``."""
    cfg_root = Path(config_dir)
    bundle = {
        "model": load_yaml(cfg_root / "model.yaml"),
        "data": load_yaml(cfg_root / "data.yaml"),
        "training": load_yaml(cfg_root / "training.yaml"),
        "inference": load_yaml(cfg_root / "inference.yaml"),
    }
    if overrides:
        bundle = deep_merge(bundle, overrides)
    validate_config_bundle(bundle)
    return bundle


def validate_config_bundle(bundle: Dict[str, Any]) -> None:
    """Validate critical configuration invariants before running audit, training, or inference."""
    model_cfg = bundle.get("model", {})
    data_cfg = bundle.get("data", {})
    train_cfg = bundle.get("training", {})
    inf_cfg = bundle.get("inference", {})

    if model_cfg.get("pretrained", False) or model_cfg.get("pretrained_weights"):
        raise ConfigError("Pretrained weights are strictly prohibited by competition rules.")

    modalities = data_cfg.get("modalities", [])
    if len(modalities) != 4 or len(set(modalities)) != 4:
        raise ConfigError(f"Exactly 4 distinct MRI modalities are required, got: {modalities}")

    if model_cfg.get("in_channels") != 4:
        raise ConfigError(f"Primary model in_channels must equal 4, got {model_cfg.get('in_channels')}.")

    if model_cfg.get("num_classes") != 4:
        raise ConfigError(f"Model num_classes must equal 4 (0, 1, 2, 3), got {model_cfg.get('num_classes')}.")

    base_ch = int(model_cfg.get("base_channels", 24))
    norm_type = model_cfg.get("norm_type", "group")
    if norm_type == "group":
        num_groups = int(model_cfg.get("num_groups", 8))
        if base_ch % num_groups != 0:
            raise ConfigError(
                f"base_channels ({base_ch}) must be divisible by num_groups ({num_groups}) for GroupNorm."
            )

    num_stages = len(model_cfg.get("channel_multipliers", [1, 2, 4, 8]))
    divisor = 2 ** (num_stages - 1)
    for section_name, patch_size in [
        ("data.patch_size", data_cfg.get("patch_size", [128, 128, 128])),
        ("inference.sliding_window.patch_size", inf_cfg.get("sliding_window", {}).get("patch_size", [128, 128, 128])),
    ]:
        if len(patch_size) != 3 or any(int(dim) <= 0 or int(dim) % divisor != 0 for dim in patch_size):
            raise ConfigError(
                f"{section_name}={patch_size} must have 3 positive integers divisible by {divisor} "
                f"for a {num_stages}-stage encoder-decoder."
            )

    budget_cfg = train_cfg.get("budget", {})
    max_hours = float(budget_cfg.get("max_t4_gpu_hours", 9.0))
    if max_hours > 9.0:
        raise ConfigError(f"Competition T4 GPU budget cannot exceed 9.0 hours (configured: {max_hours}).")

    overlap = float(inf_cfg.get("sliding_window", {}).get("overlap", 0.5))
    if not (0.0 <= overlap < 0.9):
        raise ConfigError(f"Sliding-window overlap must be in [0.0, 0.9), got {overlap}.")
