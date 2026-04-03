from __future__ import annotations

from typing import Iterable

import numpy as np


AVAILABLE_AUGMENTATIONS = (
    "hflip",
    "vflip",
    "rot90",
    "brightness",
    "contrast",
    "gaussian_noise",
)


def normalize_augmentations(values: Iterable[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()

    out: list[str] = []
    for raw in values:
        name = str(raw).strip()
        if not name:
            continue
        if name not in AVAILABLE_AUGMENTATIONS:
            raise ValueError(
                f"unsupported augmentation: {name}. "
                f"available={list(AVAILABLE_AUGMENTATIONS)}"
            )
        if name not in out:
            out.append(name)
    return tuple(out)


def apply_augmentations(
    *,
    image: np.ndarray,
    mask: np.ndarray,
    augmentations: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    if not augmentations:
        return image, mask

    if image.ndim != 3:
        raise ValueError("image must be HxWxC before augmentation")
    if mask.ndim != 2:
        raise ValueError("mask must be HxW before augmentation")

    out_image = image
    out_mask = mask

    if "hflip" in augmentations and np.random.rand() < 0.5:
        out_image = np.flip(out_image, axis=1)
        out_mask = np.flip(out_mask, axis=1)

    if "vflip" in augmentations and np.random.rand() < 0.5:
        out_image = np.flip(out_image, axis=0)
        out_mask = np.flip(out_mask, axis=0)

    if "rot90" in augmentations and np.random.rand() < 0.5:
        k = int(np.random.randint(1, 4))
        out_image = np.rot90(out_image, k=k, axes=(0, 1))
        out_mask = np.rot90(out_mask, k=k, axes=(0, 1))

    if "brightness" in augmentations:
        delta = float(np.random.uniform(-0.15, 0.15))
        out_image = np.clip(out_image + delta, 0.0, 1.0)

    if "contrast" in augmentations:
        alpha = float(np.random.uniform(0.75, 1.25))
        mean = out_image.mean(axis=(0, 1), keepdims=True)
        out_image = np.clip((out_image - mean) * alpha + mean, 0.0, 1.0)

    if "gaussian_noise" in augmentations:
        sigma = float(np.random.uniform(0.0, 0.03))
        noise = np.random.normal(0.0, sigma, size=out_image.shape).astype(np.float32, copy=False)
        out_image = np.clip(out_image + noise, 0.0, 1.0)

    return np.ascontiguousarray(out_image), np.ascontiguousarray(out_mask)
