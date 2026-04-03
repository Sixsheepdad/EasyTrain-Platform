import numpy as np
import pytest

from rs_platform_core.dataset.preprocessing import convert_rgb_mask_to_index


def test_convert_rgb_mask_to_index_with_explicit_mapping() -> None:
    rgb = np.array(
        [
            [[0, 0, 0], [255, 0, 0]],
            [[0, 255, 0], [255, 0, 0]],
        ],
        dtype=np.uint8,
    )
    mapping = {
        (0, 0, 0): 0,
        (255, 0, 0): 1,
        (0, 255, 0): 2,
    }

    idx = convert_rgb_mask_to_index(rgb, rgb_to_index=mapping, num_classes=3)
    expected = np.array([[0, 1], [2, 1]], dtype=np.uint8)

    assert idx.dtype == np.uint8
    assert np.array_equal(idx, expected)


def test_convert_rgb_mask_rejects_unmapped_colors() -> None:
    rgb = np.array([[[0, 0, 0], [123, 123, 123]]], dtype=np.uint8)
    mapping = {(0, 0, 0): 0}

    with pytest.raises(ValueError, match="unmapped colors"):
        convert_rgb_mask_to_index(rgb, rgb_to_index=mapping, num_classes=1)
