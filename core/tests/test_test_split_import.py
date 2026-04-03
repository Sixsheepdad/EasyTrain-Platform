import json

import numpy as np

from rs_platform_core.dataset.testset import import_test_split
from rs_platform_core.storage.paths import StoragePaths


def _prepare_processed_dataset(storage: StoragePaths, dataset_id: str) -> None:
    train_img = storage.processed_images_dir(dataset_id, "train")
    val_img = storage.processed_images_dir(dataset_id, "val")
    train_msk = storage.processed_masks_dir(dataset_id, "train")
    val_msk = storage.processed_masks_dir(dataset_id, "val")
    meta_dir = storage.processed_meta_dir(dataset_id)
    for d in (train_img, val_img, train_msk, val_msk, meta_dir):
        d.mkdir(parents=True, exist_ok=True)
    (meta_dir / "dataset.json").write_text(
        json.dumps({"dataset_id": dataset_id, "num_classes": 2, "ignore_index": 255}, indent=2),
        encoding="utf-8",
    )
    (meta_dir / "splits.json").write_text(
        json.dumps({"train_sources": ["a"], "val_sources": ["b"]}, indent=2),
        encoding="utf-8",
    )


def test_import_test_split_creates_processed_test_images_and_updates_meta(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    dataset_id = "d1"
    _prepare_processed_dataset(storage, dataset_id)

    test_root = tmp_path / "test_upload"
    images_dir = test_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    np.save(images_dir / "t1.npy", np.zeros((8, 8, 3), dtype=np.uint8))
    np.save(images_dir / "t2.npy", np.ones((8, 8, 3), dtype=np.uint8) * 255)

    out = import_test_split(
        storage=storage,
        dataset_id=dataset_id,
        test_root=test_root,
        image_dir="images",
    )
    assert out["dataset_id"] == dataset_id
    assert out["num_test_images"] == 2

    test_dir = storage.processed_images_dir(dataset_id, "test")
    assert test_dir.is_dir()
    assert (test_dir / "t1.png").is_file()
    assert (test_dir / "t2.png").is_file()

    splits = json.loads((storage.processed_meta_dir(dataset_id) / "splits.json").read_text(encoding="utf-8"))
    assert splits["test_sources"] == ["t1", "t2"]
    assert splits["test_tiles"] == ["t1.png", "t2.png"]


def test_import_test_split_replaces_existing_test_split(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    dataset_id = "d2"
    _prepare_processed_dataset(storage, dataset_id)

    old_test_dir = storage.processed_images_dir(dataset_id, "test")
    old_test_dir.mkdir(parents=True, exist_ok=True)
    (old_test_dir / "old.png").write_bytes(b"old")

    test_root = tmp_path / "new_test_upload"
    images_dir = test_root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    np.save(images_dir / "new1.npy", np.zeros((8, 8, 3), dtype=np.uint8))

    out = import_test_split(storage=storage, dataset_id=dataset_id, test_root=test_root, image_dir="images")
    assert out["num_test_images"] == 1
    assert not (old_test_dir / "old.png").exists()
    assert (old_test_dir / "new1.png").is_file()
