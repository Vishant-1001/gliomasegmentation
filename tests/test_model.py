"""Unit tests for 3D SegResUNet3D, 2.5D alternative, random initialization, profiling, and checkpoint recovery."""

from __future__ import annotations

from pathlib import Path

import torch

from src.losses.loss_factory import build_loss
from src.models.model_factory import build_model
from src.training.checkpoint import CheckpointManager, ModelEMA
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import load_all_configs
from src.utils.profiling import profile_model


def test_segresnet3d_forward_backward_and_deep_supervision() -> None:
    bundle = load_all_configs("configs")
    model = build_model(bundle["model"])
    criterion = build_loss(bundle["training"]["loss"], num_classes=4, deep_supervision=True)
    optimizer = build_optimizer(model, bundle["training"]["optimizer"])

    x = torch.randn(2, 4, 32, 32, 32)
    y = torch.randint(0, 4, (2, 32, 32, 32))

    model.train()
    outputs = model(x)
    assert isinstance(outputs, tuple)
    assert len(outputs) == 3  # Primary full-res + 1/2 scale + 1/4 scale
    assert outputs[0].shape == (2, 4, 32, 32, 32)
    assert outputs[1].shape == (2, 4, 16, 16, 16)
    assert outputs[2].shape == (2, 4, 8, 8, 8)

    loss = criterion(outputs, y)
    assert torch.isfinite(loss)
    loss.backward()

    grads_ok = [p.grad is not None and torch.all(torch.isfinite(p.grad)).item() for p in model.parameters() if p.requires_grad]
    assert all(grads_ok)
    optimizer.step()

    # Eval mode returns single primary logits tensor (B, 4, D, H, W)
    model.eval()
    with torch.no_grad():
        eval_out = model(x)
    assert isinstance(eval_out, torch.Tensor)
    assert eval_out.shape == (2, 4, 32, 32, 32)


def test_25d_alternative_architecture_matches_volumetric_io_contract() -> None:
    cfg = {
        "architecture": "unet25d",
        "in_channels": 4,
        "num_classes": 4,
        "slice_context": 3,
        "base_channels_25d": 16,
        "num_groups": 8,
    }
    model = build_model(cfg)
    x = torch.randn(1, 4, 12, 32, 32)
    out = model(x)
    assert out.shape == (1, 4, 12, 32, 32)


def test_checkpoint_best_score_protection_and_exact_state_recovery(tmp_path: Path) -> None:
    bundle = load_all_configs("configs")
    model = build_model(bundle["model"])
    opt = build_optimizer(model, bundle["training"]["optimizer"])
    sched = build_scheduler(opt, bundle["training"]["scheduler"], total_epochs=10, base_lr=3e-4)
    ema = ModelEMA(model, decay=0.99)
    mgr = CheckpointManager(tmp_path / "ckpts")

    # Save epoch 0 with val_score = 55.0 -> sets best.pt
    res0 = mgr.save(0, 10, model, opt, sched, None, ema, bundle, val_score=55.0)
    assert res0["is_new_best"] is True
    best_w_epoch0 = next(model.parameters()).detach().clone()

    # Mutate weights & save epoch 1 with worse val_score = 48.0 -> latest.pt updates, best.pt MUST NOT overwrite
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)
    res1 = mgr.save(1, 20, model, opt, sched, None, ema, bundle, val_score=48.0)
    assert res1["is_new_best"] is False
    assert mgr.best_score == 55.0
    assert mgr.best_epoch == 0

    reloaded_best = build_model(bundle["model"])
    mgr.load(mgr.best_path, model=reloaded_best, restore_rng=False)
    assert torch.allclose(next(reloaded_best.parameters()), best_w_epoch0)

    reloaded_latest = build_model(bundle["model"])
    latest_info = mgr.load(mgr.latest_path, model=reloaded_latest, restore_rng=True)
    assert latest_info["epoch"] == 1
    assert torch.allclose(next(reloaded_latest.parameters()), next(model.parameters()))


def test_model_profiler_reports_parameters_and_memory() -> None:
    bundle = load_all_configs("configs")
    model = build_model(bundle["model"])
    prof = profile_model(model, patch_size=(32, 32, 32), batch_size=1, device="cpu", use_amp=False)
    assert prof["total_parameters"] > 100_000
    assert prof["trainable_parameters"] == prof["total_parameters"]
    assert prof["output_shape"] == (1, 4, 32, 32, 32)
    assert prof["analytic_memory_estimates_mb"]["estimated_total_training_mb"] > 0
