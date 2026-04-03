from __future__ import annotations

import json
import random
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from rs_platform_core.dataset.inspector import (
    IMAGE_EXTENSIONS,
    LABEL_EXTENSIONS,
    LabelType,
    MatchedPair,
)
from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


IGNORE_INDEX = 255


@dataclass(frozen=True)
class TileConfig:
    tile_size: tuple[int, int] | None = None
    stride: tuple[int, int] | None = None


def preprocess_dataset(
    *,
    storage: StoragePaths,
    dataset_id: str,
    image_dir: str | Path,
    label_dir: str | Path,
    label_type: LabelType | str,
    val_ratio: float = 0.2,
    random_seed: int = 42,
    tile_size: int | tuple[int, int] | None = None,
    stride: int | tuple[int, int] | None = None,
    num_classes: int | None = None,
    class_names: list[str] | None = None,
    rgb_to_index: dict[tuple[int, int, int], int] | None = None,
) -> Path:
    if not dataset_id:
        raise ValueError("dataset_id is required")
    if not 0 <= val_ratio <= 1:
        raise ValueError("val_ratio must be within [0, 1]")

    image_dir_path = Path(image_dir).expanduser().resolve()
    label_dir_path = Path(label_dir).expanduser().resolve()
    if not image_dir_path.is_dir():
        raise FileNotFoundError(f"image directory not found: {image_dir_path}")
    if not label_dir_path.is_dir():
        raise FileNotFoundError(f"label directory not found: {label_dir_path}")

    parsed_label_type = LabelType(label_type)
    tile_cfg = TileConfig(
        tile_size=_normalize_hw(tile_size),
        stride=_normalize_hw(stride) if stride is not None else _normalize_hw(tile_size),
    )

    pairs = _match_pairs(image_dir_path, label_dir_path)
    if not pairs:
        raise ValueError("no matched image-label pairs found")

    split = _split_sources([p.source_id for p in pairs], val_ratio=val_ratio, seed=random_seed)
    pair_by_source = {p.source_id: p for p in pairs}

    target_dir = storage.processed_dataset_dir(dataset_id)
    if target_dir.exists():
        raise FileExistsError(f"processed dataset already exists: {target_dir}")

    temp_dir = target_dir.parent / f".tmp_{dataset_id}_{uuid.uuid4().hex}"
    images_train = temp_dir / "images" / "train"
    images_val = temp_dir / "images" / "val"
    masks_train = temp_dir / "masks" / "train"
    masks_val = temp_dir / "masks" / "val"
    meta_dir = temp_dir / "meta"
    for p in (images_train, images_val, masks_train, masks_val, meta_dir):
        p.mkdir(parents=True, exist_ok=False)

    observed_max_class = -1
    train_tiles: list[str] = []
    val_tiles: list[str] = []

    try:
        for split_name, source_ids in (("train", split.train_sources), ("val", split.val_sources)):
            image_out_dir = images_train if split_name == "train" else images_val
            mask_out_dir = masks_train if split_name == "train" else masks_val
            split_tiles = train_tiles if split_name == "train" else val_tiles

            for source_id in source_ids:
                pair = pair_by_source[source_id]
                image_arr = _load_array(pair.image_path)
                mask_arr = _load_array(pair.label_path)

                if image_arr.shape[0] != mask_arr.shape[0] or image_arr.shape[1] != mask_arr.shape[1]:
                    raise ValueError(f"shape mismatch for source '{source_id}'")

                if parsed_label_type is LabelType.INDEX_MASK:
                    index_mask = _validate_index_mask(mask_arr, source_id=source_id)
                elif parsed_label_type is LabelType.RGB_MASK:
                    index_mask = convert_rgb_mask_to_index(
                        _validate_rgb_mask(mask_arr, source_id=source_id),
                        rgb_to_index=rgb_to_index,
                        num_classes=num_classes,
                    )
                else:
                    raise ValueError("label_type UNKNOWN is not allowed for preprocessing")

                if index_mask.size > 0:
                    valid = index_mask[index_mask != IGNORE_INDEX]
                    if valid.size > 0:
                        local_max = int(valid.astype(np.int64, copy=False).max())
                        observed_max_class = max(observed_max_class, local_max)

                windows = _tile_windows(
                    height=image_arr.shape[0],
                    width=image_arr.shape[1],
                    tile_size=tile_cfg.tile_size,
                    stride=tile_cfg.stride,
                )

                for y, x, h, w in windows:
                    image_tile = image_arr[y : y + h, x : x + w]
                    mask_tile = index_mask[y : y + h, x : x + w]
                    tile_name = (
                        f"{source_id}.png"
                        if tile_cfg.tile_size is None
                        else f"{source_id}_y{y}_x{x}.png"
                    )
                    _save_image_png(image_tile, image_out_dir / tile_name)
                    _save_mask_png(mask_tile, mask_out_dir / tile_name)
                    split_tiles.append(tile_name)

        resolved_num_classes = _resolve_num_classes(
            requested=num_classes,
            observed_max_class=observed_max_class,
            rgb_to_index=rgb_to_index,
        )
        resolved_class_names = _resolve_class_names(
            num_classes=resolved_num_classes,
            class_names=class_names,
        )
        classes_payload = [{"id": i, "name": resolved_class_names[i]} for i in range(resolved_num_classes)]

        atomic_write_text(
            meta_dir / "classes.json",
            json.dumps(classes_payload, indent=2, sort_keys=True),
        )
        atomic_write_text(
            meta_dir / "splits.json",
            json.dumps(
                {
                    "random_seed": random_seed,
                    "val_ratio": val_ratio,
                    "train_sources": split.train_sources,
                    "val_sources": split.val_sources,
                    "train_tiles": sorted(train_tiles),
                    "val_tiles": sorted(val_tiles),
                },
                indent=2,
                sort_keys=True,
            ),
        )
        atomic_write_text(
            meta_dir / "dataset.json",
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "label_type": parsed_label_type.value,
                    "num_classes": resolved_num_classes,
                    "ignore_index": IGNORE_INDEX,
                    "image_count": len(pairs),
                    "tile_size": list(tile_cfg.tile_size) if tile_cfg.tile_size else None,
                    "stride": list(tile_cfg.stride) if tile_cfg.stride else None,
                },
                indent=2,
                sort_keys=True,
            ),
        )

        temp_dir.replace(target_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return target_dir


def convert_rgb_mask_to_index(
    rgb_mask: np.ndarray,
    *,
    rgb_to_index: dict[tuple[int, int, int], int] | None,
    num_classes: int | None = None,
) -> np.ndarray:
    if rgb_to_index is None:
        raise ValueError("rgb_to_index mapping is required for RGB masks")
    if rgb_mask.ndim != 3 or rgb_mask.shape[2] != 3:
        raise ValueError("RGB mask must have shape (H, W, 3)")

    mapping = {
        (int(k[0]), int(k[1]), int(k[2])): int(v)
        for k, v in rgb_to_index.items()
    }
    if any(v < 0 for v in mapping.values()):
        raise ValueError("class indices must be >= 0")
    if num_classes is not None and any(v >= num_classes for v in mapping.values()):
        raise ValueError("rgb_to_index contains class id >= num_classes")

    flat = rgb_mask.reshape(-1, 3)
    out = np.full(flat.shape[0], IGNORE_INDEX, dtype=np.uint16)
    for color, class_id in mapping.items():
        c = np.array(color, dtype=flat.dtype)
        matched = np.all(flat == c, axis=1)
        out[matched] = class_id

    if np.any(out == IGNORE_INDEX):
        raise ValueError("RGB mask contains unmapped colors; explicit mapping is required")

    max_value = int(out.max(initial=0))
    dtype = np.uint8 if max_value <= 255 else np.uint16
    return out.reshape(rgb_mask.shape[0], rgb_mask.shape[1]).astype(dtype, copy=False)


@dataclass(frozen=True)
class _SplitResult:
    train_sources: list[str]
    val_sources: list[str]


def _split_sources(source_ids: list[str], *, val_ratio: float, seed: int) -> _SplitResult:
    unique_ids = sorted(set(source_ids))
    if not unique_ids:
        return _SplitResult(train_sources=[], val_sources=[])

    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    total = len(unique_ids)
    if total == 1 or val_ratio == 0:
        return _SplitResult(train_sources=unique_ids, val_sources=[])
    if val_ratio == 1:
        return _SplitResult(train_sources=[], val_sources=unique_ids)

    val_count = int(round(total * val_ratio))
    val_count = max(1, min(total - 1, val_count))
    val_sources = sorted(unique_ids[:val_count])
    train_sources = sorted(unique_ids[val_count:])
    return _SplitResult(train_sources=train_sources, val_sources=val_sources)


def _match_pairs(image_dir: Path, label_dir: Path) -> list[MatchedPair]:
    images = _index_unique_files(image_dir, IMAGE_EXTENSIONS)
    labels = _index_unique_files(label_dir, LABEL_EXTENSIONS)
    source_ids = sorted(set(images) & set(labels))
    return [
        MatchedPair(source_id=i, image_path=images[i], label_path=labels[i])
        for i in source_ids
    ]


def _index_unique_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file() or p.suffix.lower() not in extensions:
            continue
        if p.stem in by_stem:
            raise ValueError(f"duplicate stem detected in {directory}: {p.stem}")
        by_stem[p.stem] = p.resolve()
    return by_stem


def _normalize_hw(value: int | tuple[int, int] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("tile_size/stride must be > 0")
        return (value, value)
    if len(value) != 2:
        raise ValueError("tile_size/stride tuple must be length 2")
    h, w = int(value[0]), int(value[1])
    if h <= 0 or w <= 0:
        raise ValueError("tile_size/stride must be > 0")
    return (h, w)


def _tile_windows(
    *,
    height: int,
    width: int,
    tile_size: tuple[int, int] | None,
    stride: tuple[int, int] | None,
) -> list[tuple[int, int, int, int]]:
    if tile_size is None:
        return [(0, 0, height, width)]
    if stride is None:
        raise ValueError("stride must be provided when tile_size is set")

    tile_h, tile_w = tile_size
    stride_h, stride_w = stride

    ys = [0] if height <= tile_h else list(range(0, height - tile_h + 1, stride_h))
    xs = [0] if width <= tile_w else list(range(0, width - tile_w + 1, stride_w))

    if height > tile_h and ys[-1] != height - tile_h:
        ys.append(height - tile_h)
    if width > tile_w and xs[-1] != width - tile_w:
        xs.append(width - tile_w)

    windows: list[tuple[int, int, int, int]] = []
    for y in ys:
        for x in xs:
            h = min(tile_h, height - y)
            w = min(tile_w, width - x)
            windows.append((y, x, h, w))
    return windows


def _load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"failed to load ndarray from: {path}")
        return arr
    with Image.open(path) as img:
        return np.asarray(img)


def _validate_index_mask(mask: np.ndarray, *, source_id: str) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"index mask must be single-channel for source '{source_id}'")
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"index mask must have integer dtype for source '{source_id}'")

    if mask.size > 0:
        non_ignore = mask[mask != IGNORE_INDEX]
        if non_ignore.size > 0 and int(non_ignore.min()) < 0:
            raise ValueError(f"index mask contains negative values for source '{source_id}'")

    if mask.dtype not in (np.uint8, np.uint16):
        max_value = int(mask.max(initial=0))
        target_dtype = np.uint8 if max_value <= 255 else np.uint16
        return mask.astype(target_dtype)
    return mask


def _validate_rgb_mask(mask: np.ndarray, *, source_id: str) -> np.ndarray:
    if mask.ndim != 3 or mask.shape[2] != 3:
        raise ValueError(f"RGB mask must have shape (H, W, 3) for source '{source_id}'")
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"RGB mask must have integer dtype for source '{source_id}'")
    return mask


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


def _save_mask_png(mask: np.ndarray, path: Path) -> None:
    if mask.ndim != 2:
        raise ValueError("mask must be single-channel")

    if mask.size == 0:
        arr = mask.astype(np.uint8)
        Image.fromarray(arr, mode="L").save(path)
        return

    max_value = int(mask.max())
    if max_value <= 255:
        arr = mask.astype(np.uint8, copy=False)
        Image.fromarray(arr, mode="L").save(path)
    else:
        arr = mask.astype(np.uint16, copy=False)
        Image.fromarray(arr, mode="I;16").save(path)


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


def _resolve_num_classes(
    *,
    requested: int | None,
    observed_max_class: int,
    rgb_to_index: dict[tuple[int, int, int], int] | None,
) -> int:
    observed = observed_max_class + 1 if observed_max_class >= 0 else 0
    if rgb_to_index:
        observed = max(observed, max(int(v) for v in rgb_to_index.values()) + 1)

    if requested is None:
        if observed <= 0:
            raise ValueError("cannot resolve num_classes from data")
        return observed

    if requested <= 0:
        raise ValueError("num_classes must be > 0")
    if observed > requested:
        raise ValueError("observed class index exceeds requested num_classes")
    return requested


def _resolve_class_names(*, num_classes: int, class_names: list[str] | None) -> list[str]:
    if class_names is None:
        return [f"class_{i}" for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names length must equal num_classes")
    return class_names
