"""Model factory enforcing random initialization and clean configuration wiring."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from src.models.unet3d import SegResUNet3D, SliceStackUNet25D


def build_model(model_cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate the configured segmentation architecture from scratch (random initialization only)."""
    if model_cfg.get("pretrained", False) or model_cfg.get("pretrained_weights"):
        raise ValueError("Pretrained weights are strictly forbidden by competition rules.")

    arch = str(model_cfg.get("architecture", "segresnet3d")).lower()
    if arch == "segresnet3d":
        return SegResUNet3D(
            in_channels=int(model_cfg.get("in_channels", 4)),
            num_classes=int(model_cfg.get("num_classes", 4)),
            base_channels=int(model_cfg.get("base_channels", 24)),
            channel_multipliers=list(model_cfg.get("channel_multipliers", [1, 2, 4, 8])),
            blocks_per_stage=list(model_cfg.get("blocks_per_stage", [1, 2, 2, 4])),
            decoder_blocks_per_stage=list(model_cfg.get("decoder_blocks_per_stage", [1, 1, 1])),
            norm_type=str(model_cfg.get("norm_type", "group")),
            num_groups=int(model_cfg.get("num_groups", 8)),
            activation=str(model_cfg.get("activation", "leaky_relu")),
            leaky_relu_slope=float(model_cfg.get("leaky_relu_slope", 0.01)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            upsample_mode=str(model_cfg.get("upsample_mode", "trilinear")),
            deep_supervision=bool(model_cfg.get("deep_supervision", True)),
            use_checkpointing=bool(model_cfg.get("use_checkpointing", False)),
            init_mode=str(model_cfg.get("init_mode", "kaiming_normal")),
            zero_init_residual=bool(model_cfg.get("zero_init_residual", False)),
        )
    if arch == "unet25d":
        return SliceStackUNet25D(
            in_channels=int(model_cfg.get("in_channels", 4)),
            num_classes=int(model_cfg.get("num_classes", 4)),
            slice_context=int(model_cfg.get("slice_context", 3)),
            base_channels=int(model_cfg.get("base_channels_25d", 32)),
            num_groups=int(model_cfg.get("num_groups", 8)),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown architecture='{arch}'. Supported: 'segresnet3d', 'unet25d'.")
