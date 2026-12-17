"""Numerically stable FP32-safe Soft Dice, Nested-Region Dice, Generalized Dice, and Tversky losses."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _one_hot_targets(targets: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    """Convert ``(B, D, H, W)`` integer labels to ``(B, C, D, H, W)`` float32 one-hot tensor."""
    if targets.ndim != 4:
        raise ValueError(f"Expected 4D integer mask tensor (B, D, H, W), got shape={tuple(targets.shape)}")
    clamped = targets.long()
    if torch.any((clamped < 0) | (clamped >= num_classes)):
        raise ValueError(f"Target mask values out of valid range [0, {num_classes - 1}].")
    oh = F.one_hot(clamped, num_classes=num_classes)  # (B, D, H, W, C)
    return oh.permute(0, 4, 1, 2, 3).contiguous().float()


class SoftDiceLoss(nn.Module):
    """Multiclass Soft Dice Loss computed in explicit FP32 precision for mixed-precision (AMP) safety.

    Handles missing classes and empty tumour subregions cleanly via ``smooth_nr`` and ``smooth_dr``
    (when both target and predicted probabilities for a class approach 0, the per-class Dice term
    approaches 1.0 -> loss approaches 0.0 without NaN gradients).
    """

    def __init__(
        self,
        num_classes: int = 4,
        include_background: bool = False,
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.include_background = bool(include_background)
        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)
        if class_weights is not None:
            w = torch.tensor(list(class_weights), dtype=torch.float32)
            self.register_buffer("class_weights", w)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 5 or logits.shape[1] != self.num_classes:
            raise ValueError(f"Expected logits (B, {self.num_classes}, D, H, W), got {tuple(logits.shape)}")

        # Cast to float32 before softmax & spatial reductions to prevent FP16 overflow on 128^3 = 2.1M voxels
        probs = F.softmax(logits.float(), dim=1)
        target_oh = _one_hot_targets(targets, num_classes=self.num_classes)

        start_ch = 0 if self.include_background else 1
        probs_sel = probs[:, start_ch:]
        target_sel = target_oh[:, start_ch:]

        dims = (2, 3, 4)
        intersection = torch.sum(probs_sel * target_sel, dim=dims)
        cardinality = torch.sum(probs_sel + target_sel, dim=dims)

        dice_per_class = (2.0 * intersection + self.smooth_nr) / (cardinality + self.smooth_dr)
        loss_per_class = 1.0 - dice_per_class  # (B, C_sel)

        if self.class_weights is not None:
            weights = self.class_weights[start_ch:].to(logits.device, dtype=torch.float32)
            weights = weights / weights.sum().clamp_min(1e-8)
            sample_loss = torch.sum(loss_per_class * weights.unsqueeze(0), dim=1)
        else:
            sample_loss = loss_per_class.mean(dim=1)

        return sample_loss.mean()


class NestedRegionDiceLoss(nn.Module):
    """Directly optimizes the three nested competition regions derived from mutually exclusive probabilities:
    - ``P(WT) = P(1) + P(2) + P(3)``
    - ``P(TC) = P(1) + P(3)``
    - ``P(ET) = P(3)``
    Weighted by competition regional importance (WT: 20, TC: 20, ET: 25 -> [20/65, 20/65, 25/65]).
    """

    def __init__(
        self,
        region_weights: Sequence[float] = (20.0, 20.0, 25.0),
        smooth_nr: float = 1e-5,
        smooth_dr: float = 1e-5,
    ) -> None:
        super().__init__()
        w = torch.tensor(list(region_weights), dtype=torch.float32)
        w = w / w.sum().clamp_min(1e-8)
        self.register_buffer("region_weights", w)
        self.smooth_nr = float(smooth_nr)
        self.smooth_dr = float(smooth_dr)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        p_wt = probs[:, 1] + probs[:, 2] + probs[:, 3]
        p_tc = probs[:, 1] + probs[:, 3]
        p_et = probs[:, 3]
        pred_regions = torch.stack([p_wt, p_tc, p_et], dim=1)

        t = targets.long()
        g_wt = ((t == 1) | (t == 2) | (t == 3)).float()
        g_tc = ((t == 1) | (t == 3)).float()
        g_et = (t == 3).float()
        gt_regions = torch.stack([g_wt, g_tc, g_et], dim=1)

        dims = (2, 3, 4)
        inter = torch.sum(pred_regions * gt_regions, dim=dims)
        denom = torch.sum(pred_regions + gt_regions, dim=dims)
        dice = (2.0 * inter + self.smooth_nr) / (denom + self.smooth_dr)
        loss_regions = 1.0 - dice  # (B, 3)

        w = self.region_weights.to(logits.device, dtype=torch.float32)
        return torch.sum(loss_regions * w.unsqueeze(0), dim=1).mean()


class GeneralizedDiceLoss(nn.Module):
    """Sudre et al. Generalized Dice Loss weighting classes inversely by squared target volume."""

    def __init__(self, num_classes: int = 4, include_background: bool = False, smooth: float = 1e-5) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.include_background = bool(include_background)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        target_oh = _one_hot_targets(targets, num_classes=self.num_classes)

        start_ch = 0 if self.include_background else 1
        p = probs[:, start_ch:]
        g = target_oh[:, start_ch:]

        dims = (2, 3, 4)
        g_vol = torch.sum(g, dim=dims)  # (B, C)
        # Clamp inverse squared weights so completely empty classes do not explode to infinity
        weights = 1.0 / (g_vol * g_vol + 1.0)

        inter = torch.sum(weights * torch.sum(p * g, dim=dims), dim=1)
        denom = torch.sum(weights * torch.sum(p + g, dim=dims), dim=1)
        gdl = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        return gdl.mean()


class TverskyLoss(nn.Module):
    """Multiclass Tversky Loss balancing False Positives (alpha) and False Negatives (beta)."""

    def __init__(
        self,
        num_classes: int = 4,
        include_background: bool = False,
        alpha: float = 0.3,
        beta: float = 0.7,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.include_background = bool(include_background)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=1)
        target_oh = _one_hot_targets(targets, num_classes=self.num_classes)

        start_ch = 0 if self.include_background else 1
        p = probs[:, start_ch:]
        g = target_oh[:, start_ch:]

        dims = (2, 3, 4)
        tp = torch.sum(p * g, dim=dims)
        fp = torch.sum(p * (1.0 - g), dim=dims)
        fn = torch.sum((1.0 - p) * g, dim=dims)

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return (1.0 - tversky).mean()
