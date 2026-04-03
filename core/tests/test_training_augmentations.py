import numpy as np
import pytest

from rs_platform_core.training.augmentations import (
    apply_augmentations,
    normalize_augmentations,
)


def test_normalize_augmentations_accepts_and_deduplicates() -> None:
    out = normalize_augmentations(["hflip", "vflip", "hflip", "contrast"])
    assert out == ("hflip", "vflip", "contrast")


def test_normalize_augmentations_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unsupported augmentation"):
        normalize_augmentations(["unknown_aug"])


def test_apply_augmentations_preserves_shapes() -> None:
    np.random.seed(123)
    image = np.random.rand(16, 20, 3).astype(np.float32)
    mask = np.random.randint(0, 4, size=(16, 20), dtype=np.uint8)

    aug_image, aug_mask = apply_augmentations(
        image=image,
        mask=mask,
        augmentations=("hflip", "vflip", "rot90", "brightness", "contrast", "gaussian_noise"),
    )
    assert aug_image.ndim == 3
    assert aug_mask.ndim == 2
    assert aug_image.shape[2] == 3
    assert aug_image.shape[:2] == aug_mask.shape
    assert aug_image.dtype == np.float32
