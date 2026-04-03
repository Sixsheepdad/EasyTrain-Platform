from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rs_platform_core.model_registry.registry import get_model_metadata
from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}


@dataclass(frozen=True)
class PredictConfig:
    predict_id: str
    run_id: str
    dataset_id: str
    split: str
    checkpoint: str
    device: str


def predict_run(*, storage: StoragePaths, cfg: dict[str, Any]) -> dict[str, Any]:
    torch = _require_torch()
    config = _parse_predict_config(cfg)

    run_dir = storage.run_dir(config.run_id)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run not found: {config.run_id}")
    resolved_file = run_dir / "config.resolved.json"
    if not resolved_file.is_file():
        raise FileNotFoundError(f"run config not found: {resolved_file}")
    resolved_cfg = json.loads(resolved_file.read_text(encoding="utf-8"))

    model_id = str(resolved_cfg["model_id"])
    num_classes = int(resolved_cfg["num_classes"])
    in_channels = int(resolved_cfg["in_channels"])
    checkpoint_file = run_dir / "checkpoints" / f"{config.checkpoint}.pth"
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {checkpoint_file}")

    normalization_mean, normalization_std = _load_normalization(
        run_dir=run_dir,
        resolved_cfg=resolved_cfg,
        in_channels=in_channels,
    )

    images_dir = storage.processed_images_dir(config.dataset_id, config.split)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"processed image split not found: {images_dir}")
    images = _list_image_files(images_dir)
    if not images:
        raise ValueError(f"no images found in split directory: {images_dir}")

    palette = _load_palette(
        classes_file=storage.processed_meta_dir(config.dataset_id) / "classes.json",
        num_classes=num_classes,
    )

    output_dir = storage.run_prediction_dir(config.run_id, config.predict_id)
    if output_dir.exists():
        raise FileExistsError(f"predict_id already exists for run: {config.predict_id}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir.parent / f".tmp_predict_{config.predict_id}_{uuid.uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    masks_index_dir = temp_dir / "masks_index"
    masks_rgb_dir = temp_dir / "masks_rgb"
    masks_index_dir.mkdir(parents=True, exist_ok=False)
    masks_rgb_dir.mkdir(parents=True, exist_ok=False)

    try:
        model = _build_registered_model(
            storage=storage,
            model_id=model_id,
            num_classes=num_classes,
            in_channels=in_channels,
            torch_module=torch,
        )
        checkpoint_payload = torch.load(checkpoint_file, map_location="cpu")
        state_dict = _extract_state_dict(checkpoint_payload)
        state_dict = _strip_module_prefix_if_needed(state_dict)
        incompatible = model.load_state_dict(state_dict, strict=True)
        if getattr(incompatible, "missing_keys", []) or getattr(incompatible, "unexpected_keys", []):
            raise ValueError("checkpoint state_dict is incompatible with model")

        model.to(torch.device(config.device))
        model.eval()

        for image_path in images:
            pred_mask = _predict_single(
                model=model,
                image_path=image_path,
                in_channels=in_channels,
                mean=normalization_mean,
                std=normalization_std,
                device=torch.device(config.device),
                torch_module=torch,
            )
            file_name = Path(image_path.name).with_suffix(".png").name
            _save_index_mask(pred_mask, masks_index_dir / file_name)
            _save_rgb_mask(pred_mask, masks_rgb_dir / file_name, palette=palette)

        summary = {
            "predict_id": config.predict_id,
            "run_id": config.run_id,
            "dataset_id": config.dataset_id,
            "split": config.split,
            "checkpoint": config.checkpoint,
            "device": config.device,
            "model_id": model_id,
            "num_classes": num_classes,
            "num_images": len(images),
            "masks_index_dir": str((output_dir / "masks_index").resolve()),
            "masks_rgb_dir": str((output_dir / "masks_rgb").resolve()),
        }
        atomic_write_text(temp_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True))
        temp_dir.replace(output_dir)
        return summary
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def _parse_predict_config(cfg: dict[str, Any]) -> PredictConfig:
    required = ["predict_id", "run_id", "dataset_id"]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"missing required prediction config fields: {missing}")

    split = str(cfg.get("split", "test")).strip().lower()
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be one of ['train', 'val', 'test']")

    checkpoint = str(cfg.get("checkpoint", "best")).strip().lower()
    if checkpoint not in {"best", "last"}:
        raise ValueError("checkpoint must be 'best' or 'last'")

    device = str(cfg.get("device", "cpu")).strip().lower()
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")

    return PredictConfig(
        predict_id=str(cfg["predict_id"]),
        run_id=str(cfg["run_id"]),
        dataset_id=str(cfg["dataset_id"]),
        split=split,
        checkpoint=checkpoint,
        device=device,
    )


def _build_registered_model(
    *,
    storage: StoragePaths,
    model_id: str,
    num_classes: int,
    in_channels: int,
    torch_module: Any,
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

    module_name = f"_rs_platform_predict_model_{uuid.uuid4().hex}"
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
    return model


def _load_normalization(
    *,
    run_dir: Path,
    resolved_cfg: dict[str, Any],
    in_channels: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    normalization_file = run_dir / "normalization.json"
    raw: dict[str, Any] | None = None
    if normalization_file.is_file():
        raw = json.loads(normalization_file.read_text(encoding="utf-8"))
    elif isinstance(resolved_cfg.get("normalization"), dict):
        raw = dict(resolved_cfg["normalization"])
    if raw is None:
        return None, None

    mean = np.asarray(raw.get("mean"), dtype=np.float32)
    std = np.asarray(raw.get("std"), dtype=np.float32)
    if mean.ndim != 1 or mean.shape[0] != in_channels:
        raise ValueError(f"invalid normalization mean shape, expected ({in_channels},)")
    if std.ndim != 1 or std.shape[0] != in_channels:
        raise ValueError(f"invalid normalization std shape, expected ({in_channels},)")
    if (std <= 0).any():
        raise ValueError("normalization std must be > 0")
    return mean, std


def _list_image_files(images_dir: Path) -> list[Path]:
    files = [
        p.resolve()
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return files


def _predict_single(
    *,
    model: Any,
    image_path: Path,
    in_channels: int,
    mean: np.ndarray | None,
    std: np.ndarray | None,
    device: Any,
    torch_module: Any,
) -> np.ndarray:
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
    if mean is not None and std is not None:
        image = (image - mean.reshape((1, 1, in_channels))) / std.reshape((1, 1, in_channels))
    image = np.transpose(np.ascontiguousarray(image, dtype=np.float32), (2, 0, 1))
    tensor = torch_module.from_numpy(image[None, ...]).to(device)

    with torch_module.no_grad():
        out = model(tensor)
        logits = out["logits"] if isinstance(out, dict) else out
        if logits.ndim != 4:
            raise ValueError("model output logits must have shape (B, K, H, W)")
        h, w = int(image_np.shape[0]), int(image_np.shape[1])
        if int(logits.shape[-2]) != h or int(logits.shape[-1]) != w:
            logits = torch_module.nn.functional.interpolate(
                logits,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
        pred = torch_module.argmax(logits, dim=1)[0]
    return pred.detach().cpu().numpy().astype(np.int64, copy=False)


def _save_index_mask(mask: np.ndarray, path: Path) -> None:
    if mask.ndim != 2:
        raise ValueError("predicted mask must be single-channel")
    max_value = int(mask.max(initial=0))
    if max_value < 0:
        raise ValueError("predicted mask contains negative values")
    if max_value <= 255:
        arr = mask.astype(np.uint8, copy=False)
    elif max_value <= 65535:
        arr = mask.astype(np.uint16, copy=False)
    else:
        raise ValueError("predicted class index exceeds uint16 range")
    Image.fromarray(arr).save(path)


def _save_rgb_mask(mask: np.ndarray, path: Path, *, palette: np.ndarray) -> None:
    if mask.ndim != 2:
        raise ValueError("predicted mask must be single-channel")
    max_value = int(mask.max(initial=0))
    if max_value >= palette.shape[0]:
        raise ValueError(
            f"predicted class index {max_value} out of palette range {palette.shape[0]}"
        )
    rgb = palette[mask.astype(np.int64, copy=False)]
    Image.fromarray(rgb.astype(np.uint8, copy=False), mode="RGB").save(path)


def _load_palette(*, classes_file: Path, num_classes: int) -> np.ndarray:
    n = num_classes
    if classes_file.is_file():
        classes = json.loads(classes_file.read_text(encoding="utf-8"))
        if isinstance(classes, list):
            n = max(n, len(classes))
    return _build_default_palette(n)


def _build_default_palette(num_classes: int) -> np.ndarray:
    if num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    palette = np.zeros((num_classes, 3), dtype=np.uint8)
    for class_id in range(num_classes):
        lab = class_id
        r = 0
        g = 0
        b = 0
        i = 0
        while lab > 0 and i < 8:
            r |= ((lab >> 0) & 1) << (7 - i)
            g |= ((lab >> 1) & 1) << (7 - i)
            b |= ((lab >> 2) & 1) << (7 - i)
            i += 1
            lab >>= 3
        palette[class_id] = [r, g, b]
    return palette


def _extract_state_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return dict(obj["state_dict"])
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            return dict(obj["model_state_dict"])
        if obj and all(isinstance(k, str) for k in obj.keys()):
            return dict(obj)
    raise ValueError("checkpoint does not contain a supported state_dict format")


def _strip_module_prefix_if_needed(state_dict: dict[str, Any]) -> dict[str, Any]:
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module.") :]: v for k, v in state_dict.items()}
    return state_dict


def _to_float_image(image_np: np.ndarray) -> np.ndarray:
    image = image_np.astype(np.float32, copy=False)
    if np.issubdtype(image_np.dtype, np.integer):
        image = image / 255.0
    return image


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
        raise RuntimeError("torch is required for prediction")
    import torch  # type: ignore

    return torch
