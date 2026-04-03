from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy"}
LABEL_EXTENSIONS = {".png", ".tif", ".tiff", ".npy"}
IMAGE_DIR_HINTS = {"image", "images", "img", "imgs"}
LABEL_DIR_HINTS = {"label", "labels", "mask", "masks", "annotation", "annotations"}


class LabelType(str, Enum):
    INDEX_MASK = "INDEX_MASK"
    RGB_MASK = "RGB_MASK"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class MatchedPair:
    source_id: str
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class DatasetInspectionReport:
    dataset_root: Path
    image_dir: Path | None
    label_dir: Path | None
    image_dir_candidates: tuple[Path, ...]
    label_dir_candidates: tuple[Path, ...]
    total_images: int
    total_labels: int
    matched_pairs: tuple[MatchedPair, ...]
    label_type: LabelType
    estimated_num_classes: int | None
    requires_confirmation: tuple[str, ...]


def inspect_dataset(dataset_root: str | Path, sample_size: int = 16) -> DatasetInspectionReport:
    root = Path(dataset_root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")

    image_candidates = _find_candidate_dirs(root, IMAGE_EXTENSIONS)
    label_candidates = _find_candidate_dirs(root, LABEL_EXTENSIONS)

    image_dir = _select_dir(image_candidates, IMAGE_DIR_HINTS)
    label_dir = _select_dir(label_candidates, LABEL_DIR_HINTS)

    requires_confirmation: list[str] = []
    if image_dir is None:
        requires_confirmation.append("image_dir")
    if label_dir is None:
        requires_confirmation.append("label_dir")

    total_images = _count_files(image_dir, IMAGE_EXTENSIONS) if image_dir else 0
    total_labels = _count_files(label_dir, LABEL_EXTENSIONS) if label_dir else 0

    pairs = _match_pairs(image_dir, label_dir) if image_dir and label_dir else []
    if not pairs:
        requires_confirmation.append("pairing")

    label_type = _detect_label_type(pairs, sample_size=sample_size)
    if label_type is LabelType.UNKNOWN:
        requires_confirmation.append("label_type")

    estimated_num_classes = _estimate_num_classes(pairs, label_type, sample_size=sample_size)
    if estimated_num_classes is not None:
        requires_confirmation.append("class_count")

    return DatasetInspectionReport(
        dataset_root=root,
        image_dir=image_dir,
        label_dir=label_dir,
        image_dir_candidates=tuple(image_candidates),
        label_dir_candidates=tuple(label_candidates),
        total_images=total_images,
        total_labels=total_labels,
        matched_pairs=tuple(pairs),
        label_type=label_type,
        estimated_num_classes=estimated_num_classes,
        requires_confirmation=tuple(dict.fromkeys(requires_confirmation)),
    )


def _find_candidate_dirs(root: Path, extensions: set[str]) -> list[Path]:
    dirs: set[Path] = set()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in extensions:
            dirs.add(p.parent.resolve())
    return sorted(dirs)


def _select_dir(candidates: list[Path], hints: set[str]) -> Path | None:
    if not candidates:
        return None

    preferred = [p for p in candidates if p.name.lower() in hints]
    if len(preferred) == 1:
        return preferred[0]
    if len(preferred) > 1:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return None


def _count_files(directory: Path | None, extensions: set[str]) -> int:
    if directory is None:
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def _match_pairs(image_dir: Path, label_dir: Path) -> list[MatchedPair]:
    image_by_stem = _index_unique_files(image_dir, IMAGE_EXTENSIONS)
    label_by_stem = _index_unique_files(label_dir, LABEL_EXTENSIONS)

    ids = sorted(set(image_by_stem) & set(label_by_stem))
    return [
        MatchedPair(source_id=i, image_path=image_by_stem[i], label_path=label_by_stem[i])
        for i in ids
    ]


def _index_unique_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    by_stem: dict[str, Path] = {}
    duplicates: set[str] = set()
    for p in sorted(directory.iterdir()):
        if not p.is_file() or p.suffix.lower() not in extensions:
            continue
        if p.stem in by_stem:
            duplicates.add(p.stem)
            continue
        by_stem[p.stem] = p.resolve()

    for stem in duplicates:
        by_stem.pop(stem, None)
    return by_stem


def _detect_label_type(pairs: list[MatchedPair], sample_size: int) -> LabelType:
    if not pairs:
        return LabelType.UNKNOWN

    observed: set[LabelType] = set()
    for pair in pairs[:sample_size]:
        mask = _read_array(pair.label_path)
        if mask.ndim == 2:
            observed.add(LabelType.INDEX_MASK)
        elif mask.ndim == 3 and mask.shape[2] == 3:
            observed.add(LabelType.RGB_MASK)
        else:
            observed.add(LabelType.UNKNOWN)

    if len(observed) == 1:
        return next(iter(observed))
    return LabelType.UNKNOWN


def _estimate_num_classes(
    pairs: list[MatchedPair], label_type: LabelType, sample_size: int
) -> int | None:
    if not pairs:
        return None

    sample = pairs[:sample_size]
    if label_type is LabelType.INDEX_MASK:
        max_value = -1
        for pair in sample:
            mask = _read_array(pair.label_path)
            if mask.ndim != 2:
                return None
            values = mask[mask != 255]
            if values.size == 0:
                continue
            local_max = int(values.max())
            if local_max > max_value:
                max_value = local_max
        return max_value + 1 if max_value >= 0 else None

    if label_type is LabelType.RGB_MASK:
        colors: set[tuple[int, int, int]] = set()
        for pair in sample:
            mask = _read_array(pair.label_path)
            if mask.ndim != 3 or mask.shape[2] != 3:
                return None
            flat = mask.reshape(-1, 3)
            for color in np.unique(flat, axis=0):
                colors.add((int(color[0]), int(color[1]), int(color[2])))
        return len(colors)

    return None


def _read_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if not isinstance(arr, np.ndarray):
            raise ValueError(f"failed to load ndarray from: {path}")
        return arr
    with Image.open(path) as img:
        return np.asarray(img)
