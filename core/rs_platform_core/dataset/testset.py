from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from rs_platform_core.dataset.inspector import IMAGE_EXTENSIONS
from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


IMAGE_DIR_HINTS = {"image", "images", "img", "imgs", "test", "tests"}


def import_test_split(
    *,
    storage: StoragePaths,
    dataset_id: str,
    test_root: str | Path,
    image_dir: str | Path | None = None,
) -> dict[str, object]:
    if not dataset_id:
        raise ValueError("dataset_id is required")

    processed_dir = storage.processed_dataset_dir(dataset_id)
    if not processed_dir.is_dir():
        raise FileNotFoundError(f"processed dataset not found: {processed_dir}")
    meta_dir = storage.processed_meta_dir(dataset_id)
    dataset_meta = meta_dir / "dataset.json"
    if not dataset_meta.is_file():
        raise FileNotFoundError(f"dataset metadata not found: {dataset_meta}")

    root = Path(test_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"test_root not found: {root}")

    selected_image_dir = _resolve_test_image_dir(root=root, image_dir=image_dir)
    image_files = _list_image_files(selected_image_dir)
    if not image_files:
        raise ValueError(f"no image files found in test image dir: {selected_image_dir}")

    target_dir = storage.processed_images_dir(dataset_id, "test")
    target_parent = target_dir.parent
    target_parent.mkdir(parents=True, exist_ok=True)

    op_id = uuid.uuid4().hex
    temp_dir = target_parent / f".tmp_test_{op_id}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    backup_dir = target_parent / f".bak_test_{op_id}"

    test_sources: list[str] = []
    test_tiles: list[str] = []
    stems_seen: set[str] = set()

    try:
        for image_path in image_files:
            stem = image_path.stem
            if stem in stems_seen:
                raise ValueError(f"duplicate test image stem detected: {stem}")
            stems_seen.add(stem)

            arr = _load_array(image_path)
            out_name = f"{stem}.png"
            _save_image_png(arr, temp_dir / out_name)
            test_sources.append(stem)
            test_tiles.append(out_name)

        if target_dir.exists():
            target_dir.replace(backup_dir)
        temp_dir.replace(target_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        _update_splits_with_test(meta_dir=meta_dir, test_sources=test_sources, test_tiles=test_tiles)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        if backup_dir.exists() and not target_dir.exists():
            backup_dir.replace(target_dir)
        raise

    return {
        "dataset_id": dataset_id,
        "test_image_dir": str(target_dir),
        "num_test_images": len(test_tiles),
    }


def _resolve_test_image_dir(*, root: Path, image_dir: str | Path | None) -> Path:
    if image_dir is not None and str(image_dir).strip():
        p = Path(image_dir)
        selected = p.resolve() if p.is_absolute() else (root / p).resolve()
        try:
            selected.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"image_dir must stay under test_root: {image_dir}") from exc
        if not selected.is_dir():
            raise FileNotFoundError(f"image_dir not found: {selected}")
        return selected

    candidates = _find_candidate_image_dirs(root)
    if not candidates:
        raise ValueError(f"cannot detect test image directory under: {root}")

    preferred = [p for p in candidates if p.name.lower() in IMAGE_DIR_HINTS]
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        names = [str(p) for p in preferred]
        raise ValueError(f"multiple candidate test image dirs found, please specify image_dir: {names}")
    if len(candidates) == 1:
        return candidates[0]
    names = [str(p) for p in candidates]
    raise ValueError(f"multiple candidate test image dirs found, please specify image_dir: {names}")


def _find_candidate_image_dirs(root: Path) -> list[Path]:
    dirs: set[Path] = set()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            dirs.add(p.parent.resolve())
    return sorted(dirs)


def _list_image_files(directory: Path) -> list[Path]:
    return sorted(
        [
            p.resolve()
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def _load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"failed to load ndarray from: {path}")
        return arr
    with Image.open(path) as img:
        return np.asarray(img)


def _save_image_png(image: np.ndarray, path: Path) -> None:
    if image.ndim == 2:
        arr = _to_uint8(image)
        Image.fromarray(arr, mode="L").save(path)
        return
    if image.ndim != 3:
        raise ValueError("image must be HxW or HxWxC")

    channels = image.shape[2]
    if channels == 1:
        arr = _to_uint8(image[:, :, 0])
        Image.fromarray(arr, mode="L").save(path)
        return
    if channels == 3:
        arr = _to_uint8(image)
        Image.fromarray(arr, mode="RGB").save(path)
        return
    if channels == 4:
        arr = _to_uint8(image)
        Image.fromarray(arr, mode="RGBA").save(path)
        return
    raise ValueError(f"unsupported image channel count: {channels}")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8) * 255
    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if np.issubdtype(arr.dtype, np.integer):
        return np.clip(arr, 0, 255).astype(np.uint8)
    raise ValueError("unsupported image dtype")


def _update_splits_with_test(*, meta_dir: Path, test_sources: list[str], test_tiles: list[str]) -> None:
    splits_file = meta_dir / "splits.json"
    payload: dict[str, object] = {}
    if splits_file.is_file():
        payload = json.loads(splits_file.read_text(encoding="utf-8"))
    payload["test_sources"] = sorted(test_sources)
    payload["test_tiles"] = sorted(test_tiles)
    atomic_write_text(
        splits_file,
        json.dumps(payload, indent=2, sort_keys=True),
    )
