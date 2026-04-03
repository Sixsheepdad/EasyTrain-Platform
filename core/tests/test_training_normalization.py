from pathlib import Path

import numpy as np

from rs_platform_core.training.trainer import _compute_train_split_channel_stats


def _write_image(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, value)


def test_compute_train_split_channel_stats_uint8_scaled_to_unit(tmp_path) -> None:
    base = tmp_path / "norm_case"
    img1 = base / "img1.npy"
    img2 = base / "img2.npy"
    _write_image(img1, np.array([[[0, 255, 128]]], dtype=np.uint8))
    _write_image(img2, np.array([[[255, 0, 128]]], dtype=np.uint8))

    mean, std = _compute_train_split_channel_stats(
        pairs=[(img1, img1), (img2, img2)],
        in_channels=3,
    )

    # Channel-0 and channel-1 are [0,1], mean=0.5 std=0.5
    assert np.allclose(mean[:2], np.array([0.5, 0.5], dtype=np.float32), atol=1e-6)
    assert np.allclose(std[:2], np.array([0.5, 0.5], dtype=np.float32), atol=1e-6)
    # Channel-2 is constant 128/255, std should be replaced by safe value 1.0
    assert np.allclose(mean[2], np.float32(128.0 / 255.0), atol=1e-6)
    assert np.allclose(std[2], np.float32(1.0), atol=1e-6)


def test_compute_train_split_channel_stats_rejects_channel_mismatch(tmp_path) -> None:
    image = np.zeros((4, 4, 1), dtype=np.uint8)
    p = tmp_path / "img.npy"
    np.save(p, image)
    try:
        _compute_train_split_channel_stats(
            pairs=[(p, p)],
            in_channels=3,
        )
    except ValueError as exc:
        assert "image channels mismatch" in str(exc)
    else:
        raise AssertionError("expected ValueError for channel mismatch")
