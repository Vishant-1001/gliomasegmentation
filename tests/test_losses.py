"""Unit tests for all segmentation loss functions (empty classes, numerical stability, mixed precision)."""

from __future__ import annotations

import pytest
import torch

from src.losses.loss_factory import build_loss


@pytest.mark.parametrize(
    "loss_name",
    ["combined_ce_dice", "focal_dice", "dice", "generalized_dice", "tversky_ce"],
)
def test_all_configured_losses_handle_empty_subregions_and_fp16_logits(loss_name: str) -> None:
    loss_fn = build_loss({"name": loss_name}, num_classes=4, deep_supervision=True)

    # Simulate FP16 logits (as produced inside autocast) and a target mask completely missing classes 1 and 3
    logits_fp16 = torch.randn(2, 4, 16, 16, 16, dtype=torch.float16).float().requires_grad_(True)
    targets_missing_et_ncr = torch.zeros((2, 16, 16, 16), dtype=torch.long)
    targets_missing_et_ncr[:, 4:10, 4:10, 4:10] = 2  # Only background (0) and edema (2) present

    val = loss_fn(logits_fp16, targets_missing_et_ncr)
    assert torch.isfinite(val), f"{loss_name} produced non-finite loss on missing subregions!"
    val.backward()
    assert logits_fp16.grad is not None and torch.all(torch.isfinite(logits_fp16.grad))


def test_loss_decreases_strongly_when_logits_match_ground_truth() -> None:
    loss_fn = build_loss({"name": "combined_ce_dice"}, num_classes=4, deep_supervision=False)
    targets = torch.randint(0, 4, (2, 16, 16, 16), dtype=torch.long)

    # Construct high-confidence correct logits vs inverted wrong logits
    good_logits = torch.full((2, 4, 16, 16, 16), -8.0)
    for cls_id in range(4):
        good_logits[:, cls_id][targets == cls_id] = 8.0

    bad_logits = -good_logits
    good_loss = float(loss_fn(good_logits, targets).item())
    bad_loss = float(loss_fn(bad_logits, targets).item())
    assert good_loss < 0.05
    assert bad_loss > 2.0
