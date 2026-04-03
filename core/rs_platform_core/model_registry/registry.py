from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import types
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


def register_model_package(
    *,
    storage: StoragePaths,
    model_id: str,
    package_zip: str | Path,
    num_classes: int,
    in_channels: int,
    input_hw: tuple[int, int] = (64, 64),
) -> dict[str, Any]:
    """Register a model package and validate its runtime contract."""

    if not model_id:
        raise ValueError("model_id is required")
    if num_classes <= 0:
        raise ValueError("num_classes must be > 0")
    if in_channels <= 0:
        raise ValueError("in_channels must be > 0")
    if len(input_hw) != 2 or int(input_hw[0]) <= 0 or int(input_hw[1]) <= 0:
        raise ValueError("input_hw must be a 2D shape with positive integers")

    zip_path = Path(package_zip).expanduser().resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"model package zip not found: {zip_path}")

    target_dir = storage.model_dir(model_id)
    if target_dir.exists():
        raise FileExistsError(f"model_id already exists: {model_id}")
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = target_dir.parent / f".tmp_{model_id}_{uuid.uuid4().hex}"
    package_dir = tmp_dir / "package"
    package_dir.mkdir(parents=True, exist_ok=False)

    try:
        _safe_extract_zip(zip_path=zip_path, dst_dir=package_dir)
        model_py = _locate_single_model_py(package_dir)

        validation = _validate_model_contract(
            model_py=model_py,
            num_classes=num_classes,
            in_channels=in_channels,
            input_hw=(int(input_hw[0]), int(input_hw[1])),
        )

        metadata = {
            "model_id": model_id,
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "package_zip_name": zip_path.name,
            "package_model_py": str(model_py.relative_to(package_dir)),
            "optional_files": {
                "config_yaml": _relative_if_exists(package_dir / "config.yaml", package_dir),
                "signature_json": _relative_if_exists(package_dir / "signature.json", package_dir),
                "weights_pth": _relative_if_exists(package_dir / "weights.pth", package_dir),
            },
            "validation": validation,
        }
        atomic_write_text(
            tmp_dir / "metadata.json",
            json.dumps(metadata, indent=2, sort_keys=True),
        )

        tmp_dir.replace(target_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return metadata


def get_model_metadata(*, storage: StoragePaths, model_id: str) -> dict[str, Any]:
    """Read metadata for a registered model."""

    model_dir = storage.model_dir(model_id)
    metadata_file = model_dir / "metadata.json"
    if not metadata_file.is_file():
        raise FileNotFoundError(f"metadata not found for model_id={model_id}")
    return json.loads(metadata_file.read_text(encoding="utf-8"))


def _safe_extract_zip(*, zip_path: Path, dst_dir: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            _assert_safe_zip_member(member=info.filename, dst_dir=dst_dir)
        zf.extractall(path=dst_dir)


def _assert_safe_zip_member(*, member: str, dst_dir: Path) -> None:
    candidate = (dst_dir / member).resolve()
    if not _is_subpath(candidate, dst_dir.resolve()):
        raise ValueError(f"unsafe zip member path: {member}")


def _is_subpath(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _locate_single_model_py(package_dir: Path) -> Path:
    matches = sorted(package_dir.rglob("model.py"))
    if not matches:
        raise ValueError("model package must contain exactly one model.py")
    if len(matches) > 1:
        raise ValueError("multiple model.py found; package must contain exactly one")
    return matches[0]


def _validate_model_contract(
    *,
    model_py: Path,
    num_classes: int,
    in_channels: int,
    input_hw: tuple[int, int],
) -> dict[str, Any]:
    torch = _require_torch()

    module_name = f"_rs_platform_model_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, model_py)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import model.py: {model_py}")

    module = importlib.util.module_from_spec(spec)
    loader = spec.loader
    old_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        loader.exec_module(module)
    finally:
        if old_module is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = old_module

    build_model = getattr(module, "build_model", None)
    if build_model is None or not callable(build_model):
        raise ValueError("model.py must define callable build_model(cfg)")

    cfg = {"num_classes": num_classes, "in_channels": in_channels}
    model = build_model(cfg)
    if not isinstance(model, torch.nn.Module):
        raise ValueError("build_model(cfg) must return torch.nn.Module")

    model.eval()
    bsz = 2
    h, w = input_hw
    x = torch.randn(bsz, in_channels, h, w)
    with torch.no_grad():
        out = model(x)

    logits = out.get("logits") if isinstance(out, dict) else out
    if logits is None:
        raise ValueError("model output dict must contain 'logits'")
    if not torch.is_tensor(logits):
        raise ValueError("model output must be tensor or dict with tensor 'logits'")
    if logits.ndim != 4:
        raise ValueError("logits must have shape (B, K, H, W)")

    out_b, out_k, out_h, out_w = [int(v) for v in logits.shape]
    if out_b != bsz:
        raise ValueError(f"invalid logits batch: expected {bsz}, got {out_b}")
    if out_k != num_classes:
        raise ValueError(f"invalid logits class dim: expected {num_classes}, got {out_k}")
    if out_h != h or out_w != w:
        raise ValueError(
            f"invalid logits spatial size: expected ({h}, {w}), got ({out_h}, {out_w})"
        )

    return {
        "contract_version": 1,
        "cfg": cfg,
        "dummy_input_shape": [bsz, in_channels, h, w],
        "output_shape": [out_b, out_k, out_h, out_w],
        "output_mode": "dict_logits" if isinstance(out, dict) else "tensor",
    }


def _require_torch() -> types.ModuleType:
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("torch is required for model contract validation")
    import torch  # type: ignore

    return torch


def _relative_if_exists(path: Path, root: Path) -> str | None:
    if not path.exists():
        return None
    return str(path.relative_to(root))
