import importlib.util

import pytest

from rs_platform_core.training.optimizers import (
    build_optimizer,
    build_scheduler,
    step_scheduler,
)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_build_optimizer_and_scheduler_step() -> None:
    import torch

    model = torch.nn.Conv2d(3, 2, kernel_size=1)
    optimizer = build_optimizer(
        torch_module=torch,
        model_params=model.parameters(),
        name="sgd",
        base_lr=1e-2,
        params={"momentum": 0.9},
    )
    assert optimizer.__class__.__name__.lower() == "sgd"
    assert float(optimizer.param_groups[0]["lr"]) == pytest.approx(1e-2)

    scheduler, needs_metric = build_scheduler(
        torch_module=torch,
        optimizer=optimizer,
        name="steplr",
        epochs=3,
        params={"step_size": 1, "gamma": 0.5},
    )
    assert needs_metric is False
    step_scheduler(scheduler=scheduler, requires_metric=needs_metric, val_loss=1.0)
    assert float(optimizer.param_groups[0]["lr"]) == pytest.approx(5e-3)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_build_scheduler_reducelronplateau_with_metric() -> None:
    import torch

    model = torch.nn.Conv2d(3, 2, kernel_size=1)
    optimizer = build_optimizer(
        torch_module=torch,
        model_params=model.parameters(),
        name="adam",
        base_lr=1e-3,
        params={},
    )
    scheduler, needs_metric = build_scheduler(
        torch_module=torch,
        optimizer=optimizer,
        name="reducelronplateau",
        epochs=10,
        params={"factor": 0.5, "patience": 0},
    )
    assert needs_metric is True
    step_scheduler(scheduler=scheduler, requires_metric=needs_metric, val_loss=1.0)
    step_scheduler(scheduler=scheduler, requires_metric=needs_metric, val_loss=1.2)
    assert float(optimizer.param_groups[0]["lr"]) <= 1e-3


def test_build_optimizer_rejects_unknown_params() -> None:
    class _FakeOptim:
        class Adam:
            def __init__(self, *_args, **_kwargs):
                pass

    class _FakeTorch:
        optim = _FakeOptim()

    with pytest.raises(ValueError, match="unsupported keys"):
        build_optimizer(
            torch_module=_FakeTorch(),
            model_params=[],
            name="adam",
            base_lr=1e-3,
            params={"bad_key": 1},
        )
