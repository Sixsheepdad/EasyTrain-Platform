import json

import numpy as np
from PIL import Image

from rs_platform_core.dataset.inspector import LabelType
from rs_platform_core.dataset.preprocessing import preprocess_dataset
from rs_platform_core.storage.paths import StoragePaths


def test_preprocess_tiling_split_prevents_source_leakage(tmp_path) -> None:
    data_root = tmp_path / "data"
    raw_root = data_root / "raw" / "d1"
    image_dir = raw_root / "images"
    label_dir = raw_root / "masks"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    # Two sources, each becomes multiple tiles.
    for source_id in ("src_a", "src_b"):
        image = np.full((8, 8, 3), 10 if source_id == "src_a" else 200, dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:, 4:] = 1
        np.save(image_dir / f"{source_id}.npy", image)
        np.save(label_dir / f"{source_id}.npy", mask)

    storage = StoragePaths.from_root(data_root)
    out_dir = preprocess_dataset(
        storage=storage,
        dataset_id="d1",
        image_dir=image_dir,
        label_dir=label_dir,
        label_type=LabelType.INDEX_MASK,
        val_ratio=0.5,
        random_seed=7,
        tile_size=4,
        stride=4,
        num_classes=2,
        class_names=["bg", "fg"],
    )

    assert out_dir == data_root.resolve() / "processed" / "d1"
    assert (out_dir / "images" / "train").is_dir()
    assert (out_dir / "images" / "val").is_dir()
    assert (out_dir / "masks" / "train").is_dir()
    assert (out_dir / "masks" / "val").is_dir()
    assert (out_dir / "meta" / "classes.json").is_file()
    assert (out_dir / "meta" / "splits.json").is_file()
    assert (out_dir / "meta" / "dataset.json").is_file()

    splits = json.loads((out_dir / "meta" / "splits.json").read_text(encoding="utf-8"))
    train_sources = set(splits["train_sources"])
    val_sources = set(splits["val_sources"])
    assert train_sources.isdisjoint(val_sources)
    assert train_sources | val_sources == {"src_a", "src_b"}

    for tile_name in splits["train_tiles"]:
        source_id = tile_name.split("_y")[0]
        assert source_id in train_sources
        assert (out_dir / "images" / "train" / tile_name).is_file()
        assert (out_dir / "masks" / "train" / tile_name).is_file()

    for tile_name in splits["val_tiles"]:
        source_id = tile_name.split("_y")[0]
        assert source_id in val_sources
        assert (out_dir / "images" / "val" / tile_name).is_file()
        assert (out_dir / "masks" / "val" / tile_name).is_file()

    sample_mask = next((out_dir / "masks" / "train").glob("*.png"), None)
    if sample_mask is None:
        sample_mask = next((out_dir / "masks" / "val").glob("*.png"))
    with Image.open(sample_mask) as img:
        arr = np.asarray(img)
    assert arr.ndim == 2
