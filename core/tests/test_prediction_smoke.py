import importlib.util
import json
import zipfile

import numpy as np
import pytest

from rs_platform_core.inference.predictor import predict_run
from rs_platform_core.model_registry.registry import register_model_package
from rs_platform_core.storage.paths import StoragePaths
from rs_platform_core.training.trainer import train_run


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_prediction_smoke_with_test_split(tmp_path) -> None:
    data_root = tmp_path / "data"
    storage = StoragePaths.from_root(data_root)

    dataset_id = "proc_predict"
    train_img = storage.processed_images_dir(dataset_id, "train")
    train_msk = storage.processed_masks_dir(dataset_id, "train")
    val_img = storage.processed_images_dir(dataset_id, "val")
    val_msk = storage.processed_masks_dir(dataset_id, "val")
    test_img = storage.processed_images_dir(dataset_id, "test")
    meta_dir = storage.processed_meta_dir(dataset_id)
    for d in (train_img, train_msk, val_img, val_msk, test_img, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    for split_name, img_dir, msk_dir in (
        ("train", train_img, train_msk),
        ("val", val_img, val_msk),
    ):
        for i in range(2):
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            image[:, :, 0] = 255 if i % 2 == 0 else 0
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[:, 8:] = 1
            np.save(img_dir / f"{split_name}_{i}.npy", image)
            np.save(msk_dir / f"{split_name}_{i}.npy", mask)

    for i in range(3):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[:, :, 1] = (i + 1) * 40
        np.save(test_img / f"test_{i}.npy", image)

    (meta_dir / "classes.json").write_text(
        json.dumps([{"id": 0, "name": "bg"}, {"id": 1, "name": "fg"}], indent=2),
        encoding="utf-8",
    )
    (meta_dir / "dataset.json").write_text(
        json.dumps({"dataset_id": dataset_id, "num_classes": 2, "ignore_index": 255}, indent=2),
        encoding="utf-8",
    )
    (meta_dir / "splits.json").write_text(
        json.dumps({"train_sources": ["a"], "val_sources": ["b"]}, indent=2),
        encoding="utf-8",
    )

    zip_path = tmp_path / "tiny_model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "model.py",
            "import torch.nn as nn\n"
            "\n"
            "class Tiny(nn.Module):\n"
            "    def __init__(self, c_in, c_out):\n"
            "        super().__init__()\n"
            "        self.net = nn.Sequential(\n"
            "            nn.Conv2d(c_in, 8, kernel_size=3, padding=1),\n"
            "            nn.ReLU(inplace=True),\n"
            "            nn.Conv2d(8, c_out, kernel_size=1),\n"
            "        )\n"
            "\n"
            "    def forward(self, x):\n"
            "        return self.net(x)\n"
            "\n"
            "def build_model(cfg):\n"
            "    return Tiny(cfg['in_channels'], cfg['num_classes'])\n",
        )

    register_model_package(
        storage=storage,
        model_id="m1",
        package_zip=zip_path,
        num_classes=2,
        in_channels=3,
        input_hw=(16, 16),
    )

    train_run(
        storage=storage,
        cfg={
            "run_id": "r1",
            "dataset_id": dataset_id,
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "epochs": 1,
            "batch_size": 1,
            "learning_rate": 1e-3,
            "num_workers": 0,
            "seed": 123,
            "device": "cpu",
        },
    )

    summary = predict_run(
        storage=storage,
        cfg={
            "predict_id": "p1",
            "run_id": "r1",
            "dataset_id": dataset_id,
            "split": "test",
            "checkpoint": "best",
            "device": "cpu",
        },
    )
    assert summary["predict_id"] == "p1"
    assert summary["num_images"] == 3

    pred_dir = storage.run_prediction_dir("r1", "p1")
    assert pred_dir.is_dir()
    assert (pred_dir / "summary.json").is_file()
    assert len(list((pred_dir / "masks_index").glob("*.png"))) == 3
    assert len(list((pred_dir / "masks_rgb").glob("*.png"))) == 3
