import numpy as np

from rs_platform_core.dataset.inspector import LabelType, inspect_dataset


def test_dataset_inspector_detects_dirs_pairs_and_label_type(tmp_path) -> None:
    dataset_root = tmp_path / "raw_set"
    image_dir = dataset_root / "images"
    label_dir = dataset_root / "masks"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    np.save(image_dir / "a.npy", np.zeros((4, 4, 3), dtype=np.uint8))
    np.save(image_dir / "b.npy", np.ones((4, 4, 3), dtype=np.uint8))
    np.save(label_dir / "a.npy", np.array([[0, 1], [1, 2]], dtype=np.uint8))
    np.save(label_dir / "b.npy", np.array([[2, 0], [1, 2]], dtype=np.uint8))

    report = inspect_dataset(dataset_root)

    assert report.image_dir == image_dir.resolve()
    assert report.label_dir == label_dir.resolve()
    assert report.total_images == 2
    assert report.total_labels == 2
    assert len(report.matched_pairs) == 2
    assert report.label_type is LabelType.INDEX_MASK
    assert report.estimated_num_classes == 3
    assert "class_count" in report.requires_confirmation
