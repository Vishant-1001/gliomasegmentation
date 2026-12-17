"""Synthetic model forward/backward/checkpoint smoke test (never starts full training)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.losses.loss_factory import build_loss
from src.models.model_factory import build_model
from src.training.checkpoint import CheckpointManager, ModelEMA
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import load_all_configs
from src.utils.seed import seed_everything


def run_smoke_test(config_dir: str = "configs", patch_override: tuple[int, int, int] = (64, 64, 64)) -> dict:
    bundle = load_all_configs(config_dir)
    seed_everything(int(bundle["training"].get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(bundle["model"]).to(device)
    criterion = build_loss(
        bundle["training"]["loss"],
        num_classes=int(bundle["model"]["num_classes"]),
        deep_supervision=bool(bundle["model"].get("deep_supervision", True)),
    ).to(device)
    optimizer = build_optimizer(model, bundle["training"]["optimizer"])
    scheduler = build_scheduler(optimizer, bundle["training"]["scheduler"], total_epochs=10, base_lr=3e-4)
    ema = ModelEMA(model, decay=0.99)

    b = 2
    c = int(bundle["model"]["in_channels"])
    d, h, w = patch_override
    x = torch.randn((b, c, d, h, w), dtype=torch.float32, device=device)
    y = torch.randint(0, 4, (b, d, h, w), dtype=torch.long, device=device)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    outputs = model(x)
    primary = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
    assert primary.shape == (b, 4, d, h, w), f"Unexpected output shape: {primary.shape}"

    loss = criterion(outputs, y)
    assert torch.isfinite(loss), f"Non-finite smoke loss: {loss}"
    loss.backward()

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(grad_norms))), "Non-finite or missing gradients!"

    pre_weight = next(model.parameters()).detach().clone()
    optimizer.step()
    scheduler.step()
    ema.update(model)
    post_weight = next(model.parameters()).detach().clone()
    assert not torch.allclose(pre_weight, post_weight), "Optimizer step did not update model parameters!"

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(tmpdir)
        mgr.save(
            epoch=0,
            global_step=1,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=None,
            ema=ema,
            config_bundle=bundle,
            val_score=42.5,
        )
        reloaded_model = build_model(bundle["model"]).to(device)
        info = mgr.load(mgr.best_path, model=reloaded_model, device=device)
        assert info["best_score"] == 42.5
        for p1, p2 in zip(model.parameters(), reloaded_model.parameters()):
            assert torch.allclose(p1, p2), "Reloaded checkpoint weights do not match saved model!"

    return {
        "status": "PASS",
        "device": str(device),
        "input_shape": [b, c, d, h, w],
        "output_shape": list(primary.shape),
        "loss_value": round(float(loss.item()), 5),
        "num_grad_tensors": len(grad_norms),
        "checkpoint_roundtrip": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run synthetic forward/backward/checkpoint smoke test.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--patch-dim", type=int, default=64, help="Cubic spatial patch dimension for rapid smoke test.")
    args = parser.parse_args()

    res = run_smoke_test(args.config_dir, patch_override=(args.patch_dim, args.patch_dim, args.patch_dim))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
