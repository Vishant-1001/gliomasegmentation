"""Compound segmentation losses (Cross-Entropy + Soft Dice + Region Dice, Focal, Tversky, Deep Supervision)."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.dice import GeneralizedDiceLoss, NestedRegionDiceLoss, SoftDiceLoss, TverskyLoss


class MulticlassFocalLoss(nn.Module):
    """Multiclass Focal Cross-Entropy Loss computed safely in FP32."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(list(class_weights), dtype=torch.float32))
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        log_probs = F.log_softmax(logits_fp32, dim=1)
        targets_long = targets.long()
        log_pt = log_probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        focal_term = ((1.0 - pt).clamp_min(0.0) ** self.gamma) * (-log_pt)

        if self.class_weights is not None:
            w = self.class_weights.to(logits.device, dtype=torch.float32)
            voxel_w = w[targets_long]
            return (focal_term * voxel_w).mean()
        return focal_term.mean()


class CombinedSegmentationLoss(nn.Module):
    """Configurable compound loss combining Cross-Entropy (or Focal), Multiclass Soft Dice,
    and optional competition-aligned Nested Region (WT/TC/ET) Soft Dice.
    """

    def __init__(
        self,
        num_classes: int = 4,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        region_dice_weight: float = 0.5,
        class_weights: Optional[Sequence[float]] = (0.5, 1.0, 1.0, 1.25),
        include_background_in_dice: bool = False,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        use_focal: bool = False,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.region_dice_weight = float(region_dice_weight)
        self.use_focal = bool(use_focal)

        if class_weights is not None:
            w_tensor = torch.tensor(list(class_weights), dtype=torch.float32)
            self.register_buffer("ce_class_weights", w_tensor)
        else:
            self.ce_class_weights = None

        self.focal_loss = MulticlassFocalLoss(gamma=focal_gamma, class_weights=class_weights) if use_focal else None
        self.dice_loss = SoftDiceLoss(
            num_classes=num_classes,
            include_background=include_background_in_dice,
            smooth_nr=smooth_nr,
            smooth_dr=smooth_dr,
            class_weights=class_weights,
        )
        self.region_dice_loss = NestedRegionDiceLoss(smooth_nr=smooth_nr, smooth_dr=smooth_dr)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        targets_long = targets.long()

        total = torch.zeros((), dtype=torch.float32, device=logits.device)
        if self.ce_weight > 0.0:
            if self.use_focal and self.focal_loss is not None:
                ce_val = self.focal_loss(logits_fp32, targets_long)
            else:
                w = self.ce_class_weights.to(logits.device, dtype=torch.float32) if self.ce_class_weights is not None else None
                ce_val = F.cross_entropy(logits_fp32, targets_long, weight=w)
            total = total + self.ce_weight * ce_val

        if self.dice_weight > 0.0:
            total = total + self.dice_weight * self.dice_loss(logits_fp32, targets_long)

        if self.region_dice_weight > 0.0 and self.num_classes == 4:
            total = total + self.region_dice_weight * self.region_dice_loss(logits_fp32, targets_long)

        return total


class TverskyCELoss(nn.Module):
    """Compound Tversky + Cross-Entropy loss option."""

    def __init__(
        self,
        num_classes: int = 4,
        alpha: float = 0.3,
        beta: float = 0.7,
        ce_weight: float = 1.0,
        tversky_weight: float = 1.0,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.tversky_weight = float(tversky_weight)
        self.tversky = TverskyLoss(num_classes=num_classes, include_background=False, alpha=alpha, beta=beta)
        if class_weights is not None:
            self.register_buffer("ce_weights", torch.tensor(list(class_weights), dtype=torch.float32))
        else:
            self.ce_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_fp32 = logits.float()
        w = self.ce_weights.to(logits.device, dtype=torch.float32) if self.ce_weights is not None else None
        ce = F.cross_entropy(logits_fp32, targets.long(), weight=w)
        tv = self.tversky(logits_fp32, targets.long())
        return self.ce_weight * ce + self.tversky_weight * tv


class DeepSupervisionLossWrapper(nn.Module):
    """Wraps any base 3D segmentation loss to support multi-scale auxiliary logits tuple ``(full, aux1, aux2, ...)``."""

    def __init__(
        self,
        base_loss: nn.Module,
        scale_weights: Sequence[float] = (1.0, 0.5, 0.25),
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.scale_weights = [float(w) for w in scale_weights]

    def forward(
        self,
        outputs: Union[torch.Tensor, Sequence[torch.Tensor], Tuple[torch.Tensor, ...]],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return self.base_loss(outputs, targets)

        total_loss = torch.zeros((), dtype=torch.float32, device=targets.device)
        weight_sum = 0.0

        for idx, scale_logits in enumerate(outputs):
            w = self.scale_weights[idx] if idx < len(self.scale_weights) else (0.5**idx)
            if w <= 0.0:
                continue
            if scale_logits.shape[2:] != targets.shape[1:]:
                # Downsample integer mask strictly via nearest-neighbour interpolation
                ds_targets = F.interpolate(
                    targets.unsqueeze(1).float(),
                    size=scale_logits.shape[2:],
                    mode="nearest",
                ).squeeze(1).long()
            else:
                ds_targets = targets
            total_loss = total_loss + w * self.base_loss(scale_logits, ds_targets)
            weight_sum += w

        return total_loss / max(weight_sum, 1e-8)
