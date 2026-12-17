"""Loss factory wired directly to ``configs/training.yaml``."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from src.losses.combined import CombinedSegmentationLoss, DeepSupervisionLossWrapper, TverskyCELoss
from src.losses.dice import GeneralizedDiceLoss, SoftDiceLoss


def build_loss(loss_cfg: Dict[str, Any], num_classes: int = 4, deep_supervision: bool = True) -> nn.Module:
    """Instantiate the configured segmentation loss function wrapped for optional deep supervision."""
    name = str(loss_cfg.get("name", "combined_ce_dice")).lower()
    class_weights = loss_cfg.get("class_weights", [0.5, 1.0, 1.0, 1.25])
    include_bg = bool(loss_cfg.get("include_background_in_dice", False))
    smooth_nr = float(loss_cfg.get("smooth_nr", 1e-5))
    smooth_dr = float(loss_cfg.get("smooth_dr", 1e-5))

    if name == "combined_ce_dice":
        base = CombinedSegmentationLoss(
            num_classes=num_classes,
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
            region_dice_weight=float(loss_cfg.get("region_dice_weight", 0.5)),
            class_weights=class_weights,
            include_background_in_dice=include_bg,
            smooth_nr=smooth_nr,
            smooth_dr=smooth_dr,
            use_focal=False,
        )
    elif name == "focal_dice":
        base = CombinedSegmentationLoss(
            num_classes=num_classes,
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
            region_dice_weight=float(loss_cfg.get("region_dice_weight", 0.5)),
            class_weights=class_weights,
            include_background_in_dice=include_bg,
            smooth_nr=smooth_nr,
            smooth_dr=smooth_dr,
            use_focal=True,
            focal_gamma=float(loss_cfg.get("focal_gamma", 2.0)),
        )
    elif name == "dice":
        base = SoftDiceLoss(
            num_classes=num_classes,
            include_background=include_bg,
            smooth_nr=smooth_nr,
            smooth_dr=smooth_dr,
            class_weights=class_weights,
        )
    elif name == "generalized_dice":
        base = GeneralizedDiceLoss(
            num_classes=num_classes,
            include_background=include_bg,
            smooth=smooth_nr,
        )
    elif name == "tversky_ce":
        base = TverskyCELoss(
            num_classes=num_classes,
            alpha=float(loss_cfg.get("tversky_alpha", 0.3)),
            beta=float(loss_cfg.get("tversky_beta", 0.7)),
            ce_weight=float(loss_cfg.get("ce_weight", 1.0)),
            tversky_weight=float(loss_cfg.get("dice_weight", 1.0)),
            class_weights=class_weights,
        )
    else:
        raise ValueError(
            f"Unknown loss name='{name}'. Supported: 'combined_ce_dice', 'focal_dice', 'dice', 'generalized_dice', 'tversky_ce'."
        )

    if deep_supervision:
        ds_weights = loss_cfg.get("deep_supervision_weights", [1.0, 0.5, 0.25])
        return DeepSupervisionLossWrapper(base_loss=base, scale_weights=ds_weights)
    return base
