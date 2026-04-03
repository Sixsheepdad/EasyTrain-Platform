from __future__ import annotations

from typing import Any


AVAILABLE_OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")
AVAILABLE_SCHEDULERS = (
    "none",
    "steplr",
    "multisteplr",
    "cosineannealinglr",
    "exponentiallr",
    "reducelronplateau",
)


def normalize_optimizer_name(name: str) -> str:
    v = str(name).strip().lower()
    if v not in AVAILABLE_OPTIMIZERS:
        raise ValueError(f"unsupported optimizer: {name}. available={list(AVAILABLE_OPTIMIZERS)}")
    return v


def normalize_scheduler_name(name: str) -> str:
    v = str(name).strip().lower()
    if v not in AVAILABLE_SCHEDULERS:
        raise ValueError(f"unsupported scheduler: {name}. available={list(AVAILABLE_SCHEDULERS)}")
    return v


def build_optimizer(
    *,
    torch_module: Any,
    model_params: Any,
    name: str,
    base_lr: float,
    params: dict[str, Any] | None,
) -> Any:
    cfg = dict(params or {})
    if "lr" not in cfg:
        cfg["lr"] = float(base_lr)

    key = normalize_optimizer_name(name)
    if key == "adam":
        _validate_keys(
            cfg,
            {"lr", "betas", "eps", "weight_decay", "amsgrad"},
            "adam",
        )
        return torch_module.optim.Adam(model_params, **cfg)
    if key == "adamw":
        _validate_keys(
            cfg,
            {"lr", "betas", "eps", "weight_decay", "amsgrad"},
            "adamw",
        )
        return torch_module.optim.AdamW(model_params, **cfg)
    if key == "sgd":
        _validate_keys(
            cfg,
            {"lr", "momentum", "weight_decay", "dampening", "nesterov"},
            "sgd",
        )
        return torch_module.optim.SGD(model_params, **cfg)
    if key == "rmsprop":
        _validate_keys(
            cfg,
            {"lr", "alpha", "eps", "weight_decay", "momentum", "centered"},
            "rmsprop",
        )
        return torch_module.optim.RMSprop(model_params, **cfg)

    raise ValueError(f"unsupported optimizer: {name}")


def build_scheduler(
    *,
    torch_module: Any,
    optimizer: Any,
    name: str,
    epochs: int,
    params: dict[str, Any] | None,
) -> tuple[Any | None, bool]:
    cfg = dict(params or {})
    key = normalize_scheduler_name(name)

    if key == "none":
        _validate_keys(cfg, set(), "none")
        return None, False

    if key == "steplr":
        _validate_keys(cfg, {"step_size", "gamma", "last_epoch"}, "steplr")
        step_size = int(cfg.get("step_size", max(1, epochs // 3)))
        gamma = float(cfg.get("gamma", 0.1))
        last_epoch = int(cfg.get("last_epoch", -1))
        scheduler = torch_module.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma,
            last_epoch=last_epoch,
        )
        return scheduler, False

    if key == "multisteplr":
        _validate_keys(cfg, {"milestones", "gamma", "last_epoch"}, "multisteplr")
        milestones = cfg.get("milestones")
        if milestones is None:
            milestones = [max(1, epochs // 2)]
        if not isinstance(milestones, (list, tuple)) or not milestones:
            raise ValueError("multisteplr requires non-empty milestones list")
        milestones = [int(x) for x in milestones]
        gamma = float(cfg.get("gamma", 0.1))
        last_epoch = int(cfg.get("last_epoch", -1))
        scheduler = torch_module.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=gamma,
            last_epoch=last_epoch,
        )
        return scheduler, False

    if key == "cosineannealinglr":
        _validate_keys(cfg, {"t_max", "eta_min", "last_epoch"}, "cosineannealinglr")
        t_max = int(cfg.get("t_max", epochs))
        eta_min = float(cfg.get("eta_min", 0.0))
        last_epoch = int(cfg.get("last_epoch", -1))
        scheduler = torch_module.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=eta_min,
            last_epoch=last_epoch,
        )
        return scheduler, False

    if key == "exponentiallr":
        _validate_keys(cfg, {"gamma", "last_epoch"}, "exponentiallr")
        gamma = float(cfg.get("gamma", 0.95))
        last_epoch = int(cfg.get("last_epoch", -1))
        scheduler = torch_module.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=gamma,
            last_epoch=last_epoch,
        )
        return scheduler, False

    if key == "reducelronplateau":
        _validate_keys(
            cfg,
            {
                "mode",
                "factor",
                "patience",
                "threshold",
                "threshold_mode",
                "cooldown",
                "min_lr",
                "eps",
            },
            "reducelronplateau",
        )
        scheduler = torch_module.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(cfg.get("mode", "min")),
            factor=float(cfg.get("factor", 0.1)),
            patience=int(cfg.get("patience", 10)),
            threshold=float(cfg.get("threshold", 1e-4)),
            threshold_mode=str(cfg.get("threshold_mode", "rel")),
            cooldown=int(cfg.get("cooldown", 0)),
            min_lr=float(cfg.get("min_lr", 0.0)),
            eps=float(cfg.get("eps", 1e-8)),
        )
        return scheduler, True

    raise ValueError(f"unsupported scheduler: {name}")


def step_scheduler(*, scheduler: Any | None, requires_metric: bool, val_loss: float) -> None:
    if scheduler is None:
        return
    if requires_metric:
        scheduler.step(val_loss)
    else:
        scheduler.step()


def _validate_keys(cfg: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = [k for k in cfg.keys() if k not in allowed]
    if unknown:
        raise ValueError(f"{name} params contain unsupported keys: {unknown}")
