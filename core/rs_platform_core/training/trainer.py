from __future__ import annotations

import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rs_platform_core.model_registry.registry import get_model_metadata
from rs_platform_core.runs.state import RunState, write_run_state
from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths
from rs_platform_core.training.augmentations import apply_augmentations, normalize_augmentations
from rs_platform_core.training.metrics import compute_confusion_matrix, compute_miou
from rs_platform_core.training.optimizers import (
    build_optimizer,
    build_scheduler,
    normalize_optimizer_name,
    normalize_scheduler_name,
    step_scheduler,
)


IGNORE_INDEX = 255
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
MASK_EXTENSIONS = {".png", ".tif", ".tiff", ".npy"}


@dataclass(frozen=True)
class TrainConfig:
    run_id: str
    dataset_id: str
    model_id: str
    num_classes: int
    in_channels: int
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 1e-3
    num_workers: int = 0
    seed: int = 42
    device: str = "cpu"
    load_package_weights: bool = False
    weights_mode: str = "none"
    weights_strict: bool = True
    external_weights_path: str | None = None
    augmentations: tuple[str, ...] = ()
    optimizer_name: str = "adam"
    optimizer_params: dict[str, Any] | None = None
    scheduler_name: str = "none"
    scheduler_params: dict[str, Any] | None = None


def train_run(*, storage: StoragePaths, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run unified training and save run artifacts into runs/{run_id}/."""

    torch = _require_torch()
    config = _parse_train_config(cfg)

    run_dir = storage.run_dir(config.run_id)
    if run_dir.exists():
        raise FileExistsError(f"run_id already exists: {config.run_id}")
    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoints_dir = run_dir / "checkpoints"
    logs_dir = run_dir / "logs"
    checkpoints_dir.mkdir(parents=True, exist_ok=False)
    logs_dir.mkdir(parents=True, exist_ok=False)

    resolved_cfg = {
        "run_id": config.run_id,
        "dataset_id": config.dataset_id,
        "model_id": config.model_id,
        "num_classes": config.num_classes,
        "in_channels": config.in_channels,
        "epochs": config.epochs,
        "batch_size": config.batch_size,
        "learning_rate": config.learning_rate,
        "num_workers": config.num_workers,
        "seed": config.seed,
        "device": config.device,
        "load_package_weights": config.load_package_weights,
        "weights_mode": config.weights_mode,
        "weights_strict": config.weights_strict,
        "external_weights_path": config.external_weights_path,
        "augmentations": list(config.augmentations),
        "optimizer": {
            "name": config.optimizer_name,
            "params": dict(config.optimizer_params or {}),
        },
        "scheduler": {
            "name": config.scheduler_name,
            "params": dict(config.scheduler_params or {}),
        },
        "ignore_index": IGNORE_INDEX,
    }

    write_run_state(storage=storage, run_id=config.run_id, state=RunState.PENDING)
    try:
        write_run_state(storage=storage, run_id=config.run_id, state=RunState.RUNNING)
        atomic_write_text(
            run_dir / "config.resolved.json",
            json.dumps(resolved_cfg, indent=2, sort_keys=True),
        )
        atomic_write_text(
            run_dir / "environment.json",
            json.dumps(_collect_environment_info(torch=torch), indent=2, sort_keys=True),
        )

        _set_seed(config.seed, torch_module=torch)
        device = torch.device(config.device)

        train_dataset = _ProcessedSegmentationDataset(
            images_dir=storage.processed_images_dir(config.dataset_id, "train"),
            masks_dir=storage.processed_masks_dir(config.dataset_id, "train"),
            in_channels=config.in_channels,
            augmentations=config.augmentations,
        )
        val_dataset = _ProcessedSegmentationDataset(
            images_dir=storage.processed_images_dir(config.dataset_id, "val"),
            masks_dir=storage.processed_masks_dir(config.dataset_id, "val"),
            in_channels=config.in_channels,
            augmentations=(),
        )
        if len(train_dataset) == 0:
            raise ValueError("train split is empty")
        if len(val_dataset) == 0:
            raise ValueError("val split is empty")

        train_mean, train_std = _compute_train_split_channel_stats(
            pairs=train_dataset._pairs,
            in_channels=config.in_channels,
        )
        train_dataset = _ProcessedSegmentationDataset(
            images_dir=storage.processed_images_dir(config.dataset_id, "train"),
            masks_dir=storage.processed_masks_dir(config.dataset_id, "train"),
            in_channels=config.in_channels,
            augmentations=config.augmentations,
            normalization_mean=train_mean,
            normalization_std=train_std,
        )
        val_dataset = _ProcessedSegmentationDataset(
            images_dir=storage.processed_images_dir(config.dataset_id, "val"),
            masks_dir=storage.processed_masks_dir(config.dataset_id, "val"),
            in_channels=config.in_channels,
            augmentations=(),
            normalization_mean=train_mean,
            normalization_std=train_std,
        )

        normalization_info = {
            "type": "train_split_channelwise",
            "mean": [float(x) for x in train_mean.tolist()],
            "std": [float(x) for x in train_std.tolist()],
        }
        resolved_cfg["normalization"] = normalization_info
        atomic_write_text(
            run_dir / "normalization.json",
            json.dumps(normalization_info, indent=2, sort_keys=True),
        )
        atomic_write_text(
            run_dir / "config.resolved.json",
            json.dumps(resolved_cfg, indent=2, sort_keys=True),
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            drop_last=False,
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            drop_last=False,
        )

        model = _build_registered_model(
            storage=storage,
            model_id=config.model_id,
            num_classes=config.num_classes,
            in_channels=config.in_channels,
            torch_module=torch,
            weights_mode=config.weights_mode,
            weights_strict=config.weights_strict,
            external_weights_path=config.external_weights_path,
        )
        model.to(device)
        atomic_write_text(
            run_dir / "pretrained_load.json",
            json.dumps(model._rs_pretrained_load_report, indent=2, sort_keys=True),
        )

        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        optimizer = build_optimizer(
            torch_module=torch,
            model_params=model.parameters(),
            name=config.optimizer_name,
            base_lr=config.learning_rate,
            params=config.optimizer_params,
        )
        scheduler, scheduler_requires_metric = build_scheduler(
            torch_module=torch,
            optimizer=optimizer,
            name=config.scheduler_name,
            epochs=config.epochs,
            params=config.scheduler_params,
        )

        epoch_metrics: list[dict[str, Any]] = []
        log_lines: list[str] = [
            (
                f"run_started run_id={config.run_id} dataset_id={config.dataset_id} "
                f"model_id={config.model_id} optimizer={config.optimizer_name} "
                f"scheduler={config.scheduler_name}"
            ),
            (
                "normalization "
                f"mean={','.join([f'{x:.6f}' for x in normalization_info['mean']])} "
                f"std={','.join([f'{x:.6f}' for x in normalization_info['std']])}"
            ),
        ]
        atomic_write_text(logs_dir / "train.log", "\n".join(log_lines) + "\n")
        best_miou = -1.0

        for epoch in range(1, config.epochs + 1):
            train_loss = _train_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                torch_module=torch,
            )
            val_loss, val_miou = _eval_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                num_classes=config.num_classes,
                device=device,
                torch_module=torch,
            )
            lr_before_step = float(optimizer.param_groups[0]["lr"])
            step_scheduler(
                scheduler=scheduler,
                requires_metric=scheduler_requires_metric,
                val_loss=val_loss,
            )
            lr_after_step = float(optimizer.param_groups[0]["lr"])

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_miou": val_miou,
                "lr_before_step": lr_before_step,
                "lr_after_step": lr_after_step,
            }
            epoch_metrics.append(row)
            line = (
                f"epoch={epoch} train_loss={train_loss:.6f} "
                f"val_loss={val_loss:.6f} val_miou={val_miou:.6f} "
                f"lr_before={lr_before_step:.8f} lr_after={lr_after_step:.8f}"
            )
            log_lines.append(line)
            atomic_write_text(logs_dir / "train.log", "\n".join(log_lines) + "\n")

            _atomic_torch_save(
                {"epoch": epoch, "model_state_dict": model.state_dict()},
                checkpoints_dir / "last.pth",
                torch_module=torch,
            )
            if val_miou > best_miou:
                best_miou = val_miou
                _atomic_torch_save(
                    {"epoch": epoch, "model_state_dict": model.state_dict()},
                    checkpoints_dir / "best.pth",
                    torch_module=torch,
                )

        metrics = {
            "run_id": config.run_id,
            "dataset_id": config.dataset_id,
            "model_id": config.model_id,
            "num_classes": config.num_classes,
            "best_val_miou": best_miou,
            "epochs": epoch_metrics,
        }
        atomic_write_text(
            run_dir / "metrics.json",
            json.dumps(metrics, indent=2, sort_keys=True),
        )
        log_lines.append(f"run_finished state=SUCCEEDED best_val_miou={best_miou:.6f}")
        atomic_write_text(logs_dir / "train.log", "\n".join(log_lines) + "\n")

        write_run_state(storage=storage, run_id=config.run_id, state=RunState.SUCCEEDED)
        return metrics
    except Exception as exc:
        try:
            run_log_file = run_dir / "logs" / "train.log"
            if run_log_file.parent.is_dir():
                existing = []
                if run_log_file.is_file():
                    existing = run_log_file.read_text(encoding="utf-8").splitlines()
                existing.append(f"run_finished state=FAILED error={exc}")
                atomic_write_text(run_log_file, "\n".join(existing) + "\n")
        except Exception:
            pass
        write_run_state(
            storage=storage,
            run_id=config.run_id,
            state=RunState.FAILED,
            error=str(exc),
        )
        raise


def _parse_train_config(cfg: dict[str, Any]) -> TrainConfig:
    required = ["run_id", "dataset_id", "model_id", "num_classes", "in_channels"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"missing required training config fields: {missing}")

    legacy_load = bool(cfg.get("load_package_weights", False))
    raw_mode = cfg.get("weights_mode")
    if raw_mode is None:
        weights_mode = "full" if legacy_load else "none"
    else:
        weights_mode = _normalize_weights_mode(str(raw_mode))

    config = TrainConfig(
        run_id=str(cfg["run_id"]),
        dataset_id=str(cfg["dataset_id"]),
        model_id=str(cfg["model_id"]),
        num_classes=int(cfg["num_classes"]),
        in_channels=int(cfg["in_channels"]),
        epochs=int(cfg.get("epochs", 1)),
        batch_size=int(cfg.get("batch_size", 2)),
        learning_rate=float(cfg.get("learning_rate", 1e-3)),
        num_workers=int(cfg.get("num_workers", 0)),
        seed=int(cfg.get("seed", 42)),
        device=str(cfg.get("device", "cpu")),
        load_package_weights=legacy_load,
        weights_mode=weights_mode,
        weights_strict=bool(cfg.get("weights_strict", True)),
        external_weights_path=(
            str(cfg.get("external_weights_path"))
            if cfg.get("external_weights_path") is not None
            else None
        ),
        augmentations=normalize_augmentations(cfg.get("augmentations", [])),
        optimizer_name=normalize_optimizer_name(str(cfg.get("optimizer_name", "adam"))),
        optimizer_params=dict(cfg.get("optimizer_params", {}) or {}),
        scheduler_name=normalize_scheduler_name(str(cfg.get("scheduler_name", "none"))),
        scheduler_params=dict(cfg.get("scheduler_params", {}) or {}),
    )
    if config.epochs <= 0:
        raise ValueError("epochs must be > 0")
    if config.batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be > 0")
    if config.num_workers < 0:
        raise ValueError("num_workers must be >= 0")
    if config.num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    if config.in_channels <= 0:
        raise ValueError("in_channels must be > 0")
    if config.device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")
    if config.external_weights_path is not None and not str(config.external_weights_path).strip():
        raise ValueError("external_weights_path must be non-empty when provided")
    if not isinstance(config.optimizer_params, dict):
        raise ValueError("optimizer_params must be a dict")
    if not isinstance(config.scheduler_params, dict):
        raise ValueError("scheduler_params must be a dict")
    return config


class _ProcessedSegmentationDataset:
    def __init__(
        self,
        *,
        images_dir: Path,
        masks_dir: Path,
        in_channels: int,
        augmentations: tuple[str, ...],
        normalization_mean: np.ndarray | None = None,
        normalization_std: np.ndarray | None = None,
    ) -> None:
        if not images_dir.is_dir():
            raise FileNotFoundError(f"images directory not found: {images_dir}")
        if not masks_dir.is_dir():
            raise FileNotFoundError(f"masks directory not found: {masks_dir}")

        self._pairs = _pair_split_files(images_dir=images_dir, masks_dir=masks_dir)
        self._in_channels = in_channels
        self._augmentations = augmentations
        self._normalization_mean = _normalize_channel_stats(
            values=normalization_mean,
            in_channels=in_channels,
            field_name="normalization_mean",
        )
        self._normalization_std = _normalize_channel_stats(
            values=normalization_std,
            in_channels=in_channels,
            field_name="normalization_std",
        )
        if (self._normalization_mean is None) != (self._normalization_std is None):
            raise ValueError("normalization_mean and normalization_std must both be provided or both be None")

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int):
        image_path, mask_path = self._pairs[index]
        image_np = _load_array(image_path)
        mask_np = _load_array(mask_path)

        if mask_np.ndim == 3 and mask_np.shape[2] == 1:
            mask_np = mask_np[:, :, 0]
        if mask_np.ndim != 2:
            raise ValueError(f"mask must be single-channel: {mask_path}")

        if image_np.ndim == 2:
            image_np = image_np[:, :, None]
        if image_np.ndim != 3:
            raise ValueError(f"image must be HxW or HxWxC: {image_path}")
        if image_np.shape[2] != self._in_channels:
            raise ValueError(
                f"image channels mismatch for {image_path.name}: "
                f"expected {self._in_channels}, got {image_np.shape[2]}"
            )
        if image_np.shape[0] != mask_np.shape[0] or image_np.shape[1] != mask_np.shape[1]:
            raise ValueError(f"shape mismatch between image and mask: {image_path.name}")

        image = _to_float_image(image_np)
        image, mask = apply_augmentations(
            image=image,
            mask=mask_np,
            augmentations=self._augmentations,
        )
        if self._normalization_mean is not None and self._normalization_std is not None:
            mean = self._normalization_mean.reshape((1, 1, self._in_channels))
            std = self._normalization_std.reshape((1, 1, self._in_channels))
            image = (image - mean) / std
        image = np.ascontiguousarray(image, dtype=np.float32)
        image = np.transpose(image, (2, 0, 1))

        if not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"mask must have integer dtype: {mask_path}")
        mask = mask.astype(np.int64, copy=False)

        import torch

        return torch.from_numpy(image), torch.from_numpy(mask)


def _normalize_channel_stats(
    *,
    values: np.ndarray | None,
    in_channels: int,
    field_name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != in_channels:
        raise ValueError(f"{field_name} must have shape ({in_channels},)")
    if not np.isfinite(arr).all():
        raise ValueError(f"{field_name} must be finite")
    return arr


def _to_float_image(image_np: np.ndarray) -> np.ndarray:
    image = image_np.astype(np.float32, copy=False)
    if np.issubdtype(image_np.dtype, np.integer):
        image = image / 255.0
    return image


def _pair_split_files(*, images_dir: Path, masks_dir: Path) -> list[tuple[Path, Path]]:
    images = _index_unique(images_dir, IMAGE_EXTENSIONS)
    masks = _index_unique(masks_dir, MASK_EXTENSIONS)
    common = sorted(set(images) & set(masks))
    if not common:
        return []
    return [(images[name], masks[name]) for name in common]


def _compute_train_split_channel_stats(
    *,
    pairs: list[tuple[Path, Path]],
    in_channels: int,
) -> tuple[np.ndarray, np.ndarray]:
    if not pairs:
        raise ValueError("train split is empty")

    channel_sum = np.zeros((in_channels,), dtype=np.float64)
    channel_sumsq = np.zeros((in_channels,), dtype=np.float64)
    total_pixels = 0

    for image_path, _ in pairs:
        image_np = _load_array(image_path)
        if image_np.ndim == 2:
            image_np = image_np[:, :, None]
        if image_np.ndim != 3:
            raise ValueError(f"image must be HxW or HxWxC: {image_path}")
        if image_np.shape[2] != in_channels:
            raise ValueError(
                f"image channels mismatch for {image_path.name}: "
                f"expected {in_channels}, got {image_np.shape[2]}"
            )

        image = _to_float_image(image_np)
        if not np.isfinite(image).all():
            raise ValueError(f"image contains NaN or Inf: {image_path}")

        flat = image.reshape(-1, in_channels).astype(np.float64, copy=False)
        channel_sum += flat.sum(axis=0)
        channel_sumsq += (flat * flat).sum(axis=0)
        total_pixels += flat.shape[0]

    if total_pixels <= 0:
        raise ValueError("train split contains no pixels")

    mean = channel_sum / float(total_pixels)
    var = channel_sumsq / float(total_pixels) - np.square(mean)
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    safe_std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), safe_std.astype(np.float32)


def _index_unique(directory: Path, extensions: set[str]) -> dict[str, Path]:
    by_name: dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file() or p.suffix.lower() not in extensions:
            continue
        if p.name in by_name:
            raise ValueError(f"duplicate filename in split directory: {p.name}")
        by_name[p.name] = p.resolve()
    return by_name


def _build_registered_model(
    *,
    storage: StoragePaths,
    model_id: str,
    num_classes: int,
    in_channels: int,
    torch_module: Any,
    weights_mode: str,
    weights_strict: bool,
    external_weights_path: str | None,
):
    metadata = get_model_metadata(storage=storage, model_id=model_id)
    model_dir = storage.model_dir(model_id)
    package_dir = model_dir / "package"
    model_py_rel = metadata.get("package_model_py")
    if not isinstance(model_py_rel, str) or not model_py_rel:
        raise ValueError("model metadata missing package_model_py")
    model_py = (package_dir / model_py_rel).resolve()
    if not model_py.is_file():
        raise FileNotFoundError(f"registered model.py not found: {model_py}")

    module_name = f"_rs_platform_train_model_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, model_py)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import model.py: {model_py}")
    module = importlib.util.module_from_spec(spec)
    old_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if old_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = old_module

    build_model = getattr(module, "build_model", None)
    if build_model is None or not callable(build_model):
        raise ValueError("registered model.py missing callable build_model(cfg)")

    model = build_model({"num_classes": num_classes, "in_channels": in_channels})
    if not isinstance(model, torch_module.nn.Module):
        raise ValueError("build_model(cfg) must return torch.nn.Module")

    report = {
        "mode": weights_mode,
        "strict": bool(weights_strict),
        "applied": False,
        "weights_file": None,
        "load_fn": None,
        "missing_keys": [],
        "unexpected_keys": [],
        "loaded_prefixes": [],
    }

    if weights_mode != "none":
        weights: Path
        if external_weights_path is not None:
            weights = Path(external_weights_path).expanduser().resolve()
            report["weights_source"] = "external"
        else:
            weights = package_dir / "weights.pth"
            report["weights_source"] = "package"
        if not weights.is_file():
            raise FileNotFoundError(
                f"weights_mode is not 'none' but weights file not found: {weights}"
            )
        report["weights_file"] = str(weights)
        raw_state = torch_module.load(weights, map_location="cpu")
        state_dict = _extract_state_dict(raw_state)
        state_dict = _strip_module_prefix_if_needed(state_dict)

        load_pretrained_weights = getattr(module, "load_pretrained_weights", None)
        load_backbone_weights = getattr(module, "load_backbone_weights", None)

        if callable(load_pretrained_weights):
            custom = load_pretrained_weights(
                model=model,
                state_dict=state_dict,
                mode=weights_mode,
                strict=weights_strict,
            )
            report["load_fn"] = "module.load_pretrained_weights"
            report["applied"] = True
            if isinstance(custom, dict):
                report.update(_jsonable_dict(custom))
        elif weights_mode == "full":
            if _looks_like_grouped_submodule_weights(state_dict):
                raise ValueError(
                    "weights file appears to be grouped backbone weights "
                    "(e.g. keys: detail/segment/bga). "
                    "Please use weights_mode='backbone' instead of 'full'."
                )
            incompatible = model.load_state_dict(state_dict, strict=weights_strict)
            report["load_fn"] = "model.load_state_dict(full)"
            report["applied"] = True
            report["missing_keys"] = list(getattr(incompatible, "missing_keys", []))
            report["unexpected_keys"] = list(getattr(incompatible, "unexpected_keys", []))
        elif weights_mode == "backbone":
            if callable(load_backbone_weights):
                custom = load_backbone_weights(
                    model=model,
                    state_dict=state_dict,
                    strict=weights_strict,
                )
                report["load_fn"] = "module.load_backbone_weights"
                report["applied"] = True
                if isinstance(custom, dict):
                    report.update(_jsonable_dict(custom))
            else:
                heuristic = _heuristic_load_backbone(
                    model=model,
                    state_dict=state_dict,
                    strict=weights_strict,
                )
                report["load_fn"] = "heuristic_backbone_loader"
                report["applied"] = True
                report.update(heuristic)
        else:
            raise ValueError(f"unsupported weights_mode: {weights_mode}")

    model._rs_pretrained_load_report = report  # type: ignore[attr-defined]

    return model


def _normalize_weights_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    allowed = {"none", "full", "backbone"}
    if key not in allowed:
        raise ValueError(f"weights_mode must be one of {sorted(allowed)}")
    return key


def _extract_state_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return dict(obj["state_dict"])
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            return dict(obj["model_state_dict"])
        if obj and all(isinstance(k, str) for k in obj.keys()):
            return dict(obj)
    raise ValueError("weights.pth does not contain a supported state_dict format")


def _strip_module_prefix_if_needed(state_dict: dict[str, Any]) -> dict[str, Any]:
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def _heuristic_load_backbone(
    *,
    model: Any,
    state_dict: dict[str, Any],
    strict: bool,
) -> dict[str, Any]:
    grouped = _try_load_grouped_backbone(
        model=model,
        state_dict=state_dict,
        strict=strict,
    )
    if grouped is not None:
        return grouped

    candidate_prefixes = [
        "backbone",
        "encoder",
        "feature_extractor",
        "segment",
        "detail",
        "net.backbone",
        "net.encoder",
        "net.feature_extractor",
        "net.segment",
        "net.detail",
    ]
    loaded_prefixes: list[str] = []
    missing_keys: list[str] = []
    unexpected_keys: list[str] = []

    for prefix in candidate_prefixes:
        submodule = _get_attr_by_dotted_path(model, prefix)
        if submodule is None:
            continue
        if submodule is None or not hasattr(submodule, "load_state_dict"):
            continue
        pref = f"{prefix}."
        sub_state = {
            k[len(pref) :]: v
            for k, v in state_dict.items()
            if isinstance(k, str) and k.startswith(pref)
        }
        if not sub_state:
            continue
        incompatible = submodule.load_state_dict(sub_state, strict=strict)
        loaded_prefixes.append(prefix)
        missing_keys.extend([f"{prefix}.{k}" for k in getattr(incompatible, "missing_keys", [])])
        unexpected_keys.extend([f"{prefix}.{k}" for k in getattr(incompatible, "unexpected_keys", [])])

    if not loaded_prefixes:
        raise ValueError(
            "backbone mode could not find loadable prefixes in state_dict. "
            "Please provide module.load_backbone_weights(model, state_dict, strict) in model.py"
        )
    return {
        "loaded_prefixes": loaded_prefixes,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }


def _try_load_grouped_backbone(
    *,
    model: Any,
    state_dict: dict[str, Any],
    strict: bool,
) -> dict[str, Any] | None:
    # Supports checkpoints like {"detail": {...}, "segment": {...}, "bga": {...}}
    grouped_keys = [k for k, v in state_dict.items() if isinstance(k, str) and isinstance(v, dict)]
    if not grouped_keys:
        return None

    loaded_prefixes: list[str] = []
    missing_keys: list[str] = []
    unexpected_keys: list[str] = []

    for group_name in grouped_keys:
        raw_group_state = state_dict[group_name]
        if not isinstance(raw_group_state, dict):
            continue

        for prefix in (group_name, f"net.{group_name}"):
            submodule = _get_attr_by_dotted_path(model, prefix)
            if submodule is None or not hasattr(submodule, "load_state_dict"):
                continue
            group_state = _strip_module_prefix_if_needed(dict(raw_group_state))
            incompatible = submodule.load_state_dict(group_state, strict=strict)
            loaded_prefixes.append(prefix)
            missing_keys.extend([f"{prefix}.{k}" for k in getattr(incompatible, "missing_keys", [])])
            unexpected_keys.extend([f"{prefix}.{k}" for k in getattr(incompatible, "unexpected_keys", [])])
            break

    if not loaded_prefixes:
        return None
    return {
        "loaded_prefixes": loaded_prefixes,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }


def _looks_like_grouped_submodule_weights(state_dict: dict[str, Any]) -> bool:
    if not isinstance(state_dict, dict) or not state_dict:
        return False
    grouped_names = {"detail", "segment", "bga", "backbone", "encoder"}
    has_group_key = any(k in grouped_names for k in state_dict.keys() if isinstance(k, str))
    has_group_dict = any(isinstance(v, dict) for v in state_dict.values())
    return has_group_key and has_group_dict


def _get_attr_by_dotted_path(obj: Any, path: str) -> Any | None:
    current = obj
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def _jsonable_dict(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v
        elif isinstance(v, Path):
            out[str(k)] = str(v)
        elif isinstance(v, (list, tuple)):
            out[str(k)] = [str(x) if isinstance(x, Path) else x for x in v]
        elif isinstance(v, dict):
            out[str(k)] = _jsonable_dict(v)
        else:
            out[str(k)] = str(v)
    return out


def _train_epoch(
    *,
    model: Any,
    loader: Any,
    optimizer: Any,
    criterion: Any,
    device: Any,
    torch_module: Any,
) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        out = model(images)
        logits = out["logits"] if isinstance(out, dict) else out
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach().item())
        steps += 1

    if steps == 0:
        return 0.0
    return total_loss / steps


def _eval_epoch(
    *,
    model: Any,
    loader: Any,
    criterion: Any,
    num_classes: int,
    device: Any,
    torch_module: Any,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    steps = 0
    confusion = torch_module.zeros((num_classes, num_classes), dtype=torch_module.float64)

    with torch_module.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            out = model(images)
            logits = out["logits"] if isinstance(out, dict) else out
            loss = criterion(logits, masks)
            total_loss += float(loss.item())
            steps += 1

            preds = torch_module.argmax(logits, dim=1)
            confusion += compute_confusion_matrix(
                preds=preds,
                targets=masks,
                num_classes=num_classes,
                ignore_index=IGNORE_INDEX,
            ).to(confusion.device)

    avg_loss = 0.0 if steps == 0 else total_loss / steps
    miou = compute_miou(confusion=confusion)
    return avg_loss, miou


def _set_seed(seed: int, *, torch_module: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)


def _collect_environment_info(*, torch: Any) -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "git_commit": _try_git_commit(),
    }


def _try_git_commit() -> str | None:
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None
    return output or None


def _atomic_torch_save(payload: Any, path: Path, *, torch_module: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix="tmp_", suffix=".pth", dir=str(path.parent))
    temp_path = Path(temp_name)
    os.close(fd)
    try:
        torch_module.save(payload, temp_name)
        temp_path.replace(path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"invalid npy file: {path}")
        return arr
    with Image.open(path) as img:
        return np.asarray(img)


def _require_torch():
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("torch is required for training")
    import torch  # type: ignore

    return torch
