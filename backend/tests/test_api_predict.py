import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest


fastapi = pytest.importorskip("fastapi")
_ = fastapi
from fastapi.testclient import TestClient

from rs_platform_api.app import create_app


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_api_predict_flow(tmp_path) -> None:
    data_root = tmp_path / "data"
    app = create_app(data_root=data_root, enable_async_worker=False)
    client = TestClient(app)

    dataset_zip = _build_tiny_dataset_zip(tmp_path)
    with dataset_zip.open("rb") as f:
        resp_upload = client.post(
            "/datasets/upload",
            data={"dataset_id": "d1"},
            files={"dataset_zip": ("dataset.zip", f, "application/zip")},
        )
    assert resp_upload.status_code == 200, resp_upload.text

    resp_preprocess = client.post(
        "/datasets/d1/preprocess",
        json={
            "image_dir": "images",
            "label_dir": "masks",
            "label_type": "INDEX_MASK",
            "val_ratio": 0.5,
            "random_seed": 7,
            "tile_size": None,
            "stride": None,
            "num_classes": 2,
            "class_names": ["bg", "fg"],
        },
    )
    assert resp_preprocess.status_code == 200, resp_preprocess.text

    model_zip = _build_tiny_model_zip(tmp_path)
    with model_zip.open("rb") as f:
        resp_model = client.post(
            "/models/upload",
            data={
                "model_id": "m1",
                "num_classes": 2,
                "in_channels": 3,
                "input_h": 8,
                "input_w": 8,
            },
            files={"model_zip": ("model.zip", f, "application/zip")},
        )
    assert resp_model.status_code == 200, resp_model.text

    resp_run = client.post(
        "/runs",
        json={
            "run_id": "r1",
            "dataset_id": "d1",
            "model_id": "m1",
            "num_classes": 2,
            "in_channels": 3,
            "epochs": 1,
            "batch_size": 1,
            "learning_rate": 1e-3,
            "num_workers": 0,
            "seed": 42,
            "device": "cpu",
        },
    )
    assert resp_run.status_code == 200, resp_run.text

    resp_predict = client.post(
        "/predict",
        json={
            "predict_id": "p1",
            "run_id": "r1",
            "dataset_id": "d1",
            "split": "val",
            "checkpoint": "best",
            "device": "cpu",
        },
    )
    assert resp_predict.status_code == 200, resp_predict.text
    body = resp_predict.json()
    assert body["predict_id"] == "p1"
    assert body["run_id"] == "r1"
    assert body["num_images"] >= 1

    resp_get = client.get("/runs/r1/predictions/p1")
    assert resp_get.status_code == 200, resp_get.text
    assert resp_get.json()["predict_id"] == "p1"


def _build_tiny_dataset_zip(tmp_path: Path) -> Path:
    source_root = tmp_path / "raw_dataset"
    image_dir = source_root / "images"
    label_dir = source_root / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for source_id in ("a", "b"):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :, 0] = 255 if source_id == "a" else 0
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:, 4:] = 1
        np.save(image_dir / f"{source_id}.npy", image)
        np.save(label_dir / f"{source_id}.npy", mask)

    zip_path = tmp_path / "dataset.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in sorted(source_root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(source_root)))
    return zip_path


def _build_tiny_model_zip(tmp_path: Path) -> Path:
    zip_path = tmp_path / "model.zip"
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
    return zip_path
