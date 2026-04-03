import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest


fastapi = pytest.importorskip("fastapi")
_ = fastapi  # keep linter quiet
from fastapi.testclient import TestClient

from rs_platform_api.app import create_app


def test_api_smoke_dataset_flow(tmp_path) -> None:
    data_root = tmp_path / "data"
    app = create_app(data_root=data_root)
    client = TestClient(app)

    index = client.get("/")
    assert index.status_code == 200
    assert "Interactive Control Console" in index.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    datasets_before = client.get("/datasets")
    assert datasets_before.status_code == 200
    assert datasets_before.json()["datasets"] == []

    models_before = client.get("/models")
    assert models_before.status_code == 200
    assert models_before.json()["models"] == []

    runs_before = client.get("/runs")
    assert runs_before.status_code == 200
    assert runs_before.json()["runs"] == []

    dataset_zip = _build_tiny_dataset_zip(tmp_path)
    with dataset_zip.open("rb") as f:
        resp_upload = client.post(
            "/datasets/upload",
            data={"dataset_id": "d1"},
            files={"dataset_zip": ("dataset.zip", f, "application/zip")},
        )
    assert resp_upload.status_code == 200, resp_upload.text

    datasets_after_upload = client.get("/datasets")
    assert datasets_after_upload.status_code == 200
    dataset_ids = [x["dataset_id"] for x in datasets_after_upload.json()["datasets"]]
    assert "d1" in dataset_ids

    resp_inspect = client.get("/datasets/d1/inspect")
    assert resp_inspect.status_code == 200, resp_inspect.text
    body = resp_inspect.json()
    assert body["label_type"] == "INDEX_MASK"
    assert body["total_images"] == 2
    assert body["total_labels"] == 2

    resp_preprocess = client.post(
        "/datasets/d1/preprocess",
        json={
            "image_dir": "images",
            "label_dir": "masks",
            "label_type": "INDEX_MASK",
            "val_ratio": 0.5,
            "random_seed": 7,
            "tile_size": 4,
            "stride": 4,
            "num_classes": 2,
            "class_names": ["bg", "fg"],
        },
    )
    assert resp_preprocess.status_code == 200, resp_preprocess.text

    datasets_after_preprocess = client.get("/datasets")
    assert datasets_after_preprocess.status_code == 200
    d1_rows = [x for x in datasets_after_preprocess.json()["datasets"] if x["dataset_id"] == "d1"]
    assert len(d1_rows) == 1
    assert d1_rows[0]["has_processed"] is True
    assert d1_rows[0]["processed_meta_ready"] is True

    processed = data_root / "processed" / "d1"
    assert (processed / "images" / "train").is_dir()
    assert (processed / "images" / "val").is_dir()
    assert (processed / "masks" / "train").is_dir()
    assert (processed / "masks" / "val").is_dir()
    assert (processed / "meta" / "classes.json").is_file()
    assert (processed / "meta" / "dataset.json").is_file()
    assert (processed / "meta" / "splits.json").is_file()

    test_zip = _build_tiny_test_zip(tmp_path)
    with test_zip.open("rb") as f:
        resp_test = client.post(
            "/datasets/d1/upload-test",
            data={"image_dir": "images"},
            files={"test_zip": ("test.zip", f, "application/zip")},
        )
    assert resp_test.status_code == 200, resp_test.text
    assert (processed / "images" / "test").is_dir()
    assert len(list((processed / "images" / "test").glob("*.png"))) == 2

    # Minimal run API smoke: non-existent run should return 404.
    resp_run = client.get("/runs/not_found")
    assert resp_run.status_code == 404

    jobs = client.get("/jobs")
    assert jobs.status_code == 200
    assert isinstance(jobs.json()["jobs"], list)


def test_api_async_preprocess_job(tmp_path) -> None:
    data_root = tmp_path / "data"
    app = create_app(data_root=data_root, enable_async_worker=True, worker_max_workers=1)
    client = TestClient(app)

    dataset_zip = _build_tiny_dataset_zip(tmp_path)
    with dataset_zip.open("rb") as f:
        resp_upload = client.post(
            "/datasets/upload",
            data={"dataset_id": "d2"},
            files={"dataset_zip": ("dataset.zip", f, "application/zip")},
        )
    assert resp_upload.status_code == 200, resp_upload.text

    resp_preprocess = client.post(
        "/datasets/d2/preprocess?async_mode=true",
        json={
            "image_dir": "images",
            "label_dir": "masks",
            "label_type": "INDEX_MASK",
            "val_ratio": 0.5,
            "random_seed": 5,
            "tile_size": 4,
            "stride": 4,
            "num_classes": 2,
            "class_names": ["bg", "fg"],
        },
    )
    assert resp_preprocess.status_code == 202, resp_preprocess.text
    job_id = resp_preprocess.json()["job"]["job_id"]

    terminal = None
    for _ in range(80):
        status = client.get(f"/jobs/{job_id}")
        assert status.status_code == 200, status.text
        body = status.json()
        if body["state"] in {"SUCCEEDED", "FAILED"}:
            terminal = body
            break
        time.sleep(0.02)
    assert terminal is not None
    assert terminal["state"] == "SUCCEEDED"

    processed = data_root / "processed" / "d2"
    assert (processed / "meta" / "dataset.json").is_file()


def test_api_run_upload_requires_weights_when_mode_enabled(tmp_path) -> None:
    data_root = tmp_path / "data"
    app = create_app(data_root=data_root)
    client = TestClient(app)

    run_config = {
        "run_id": "r_need_weights",
        "dataset_id": "d1",
        "model_id": "m1",
        "num_classes": 2,
        "in_channels": 3,
        "weights_mode": "full",
    }
    resp = client.post("/runs/upload", data={"run_config": json.dumps(run_config)})
    assert resp.status_code == 400
    assert "weights_file is required" in resp.text

    run_config_none = {
        "run_id": "r_no_weights",
        "dataset_id": "d1",
        "model_id": "m1",
        "num_classes": 2,
        "in_channels": 3,
        "weights_mode": "none",
    }
    fake_weights = b"dummy"
    resp2 = client.post(
        "/runs/upload",
        data={"run_config": json.dumps(run_config_none)},
        files={"weights_file": ("weights.pth", fake_weights, "application/octet-stream")},
    )
    assert resp2.status_code == 400
    assert "not allowed when weights_mode='none'" in resp2.text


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


def _build_tiny_test_zip(tmp_path: Path) -> Path:
    source_root = tmp_path / "test_dataset"
    image_dir = source_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    for source_id in ("t1", "t2"):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        image[:, :, 1] = 255 if source_id == "t1" else 0
        np.save(image_dir / f"{source_id}.npy", image)

    zip_path = tmp_path / "test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in sorted(source_root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=str(p.relative_to(source_root)))
    return zip_path
