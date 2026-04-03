from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo client for RS platform API flow.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="API base URL")
    parser.add_argument("--dataset-id", default="demo_dataset")
    parser.add_argument("--dataset-zip", required=True, help="Path to zipped raw dataset")
    parser.add_argument("--model-id", default="demo_model")
    parser.add_argument("--model-zip", required=True, help="Path to zipped model package")
    parser.add_argument("--run-id", default="demo_run")
    parser.add_argument("--async-preprocess", action="store_true", help="Submit preprocess as async job")
    parser.add_argument("--async-run", action="store_true", help="Submit training as async job")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")

    print("[1/6] health")
    print(_get_json(f"{base}/health"))

    print("[2/6] upload dataset")
    with Path(args.dataset_zip).open("rb") as f:
        print(
            _post_multipart(
                f"{base}/datasets/upload",
                data={"dataset_id": args.dataset_id},
                files={"dataset_zip": ("dataset.zip", f, "application/zip")},
            )
        )

    print("[3/6] inspect dataset")
    inspect = _get_json(f"{base}/datasets/{args.dataset_id}/inspect")
    print(inspect)

    image_dir = Path(inspect["image_dir"]).name if inspect.get("image_dir") else "images"
    label_dir = Path(inspect["label_dir"]).name if inspect.get("label_dir") else "masks"
    label_type = inspect.get("label_type", "INDEX_MASK")

    print("[4/6] preprocess dataset")
    preprocess_url = f"{base}/datasets/{args.dataset_id}/preprocess"
    if args.async_preprocess:
        preprocess_url = f"{preprocess_url}?async_mode=true"
    preprocess_resp = _post_json(
        preprocess_url,
        {
            "image_dir": image_dir,
            "label_dir": label_dir,
            "label_type": label_type,
            "val_ratio": 0.2,
            "random_seed": 42,
        },
    )
    print(preprocess_resp)
    if args.async_preprocess:
        _wait_job(base=base, job_id=preprocess_resp["job"]["job_id"])

    print("[5/6] upload model")
    with Path(args.model_zip).open("rb") as f:
        print(
            _post_multipart(
                f"{base}/models/upload",
                data={
                    "model_id": args.model_id,
                    "num_classes": "2",
                    "in_channels": "3",
                    "input_h": "64",
                    "input_w": "64",
                },
                files={"model_zip": ("model.zip", f, "application/zip")},
            )
        )

    print("[6/6] create run")
    run_url = f"{base}/runs"
    if args.async_run:
        run_url = f"{run_url}?async_mode=true"
    run = _post_json(
        run_url,
        {
            "run_id": args.run_id,
            "dataset_id": args.dataset_id,
            "model_id": args.model_id,
            "num_classes": 2,
            "in_channels": 3,
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 1e-3,
            "num_workers": 0,
            "seed": 42,
            "device": "cpu",
        },
    )
    print(run)
    if args.async_run:
        _wait_job(base=base, job_id=run["job"]["job_id"])

    print("run state:")
    print(_get_json(f"{base}/runs/{args.run_id}"))
    print("artifacts:")
    print(_get_json(f"{base}/runs/{args.run_id}/artifacts"))


def _get_json(url: str) -> dict:
    resp = requests.get(url, timeout=120)
    _raise_for_status(resp)
    return resp.json()


def _post_json(url: str, payload: dict) -> dict:
    resp = requests.post(url, json=payload, timeout=120)
    _raise_for_status(resp)
    return resp.json()


def _post_multipart(url: str, *, data: dict, files: dict) -> dict:
    resp = requests.post(url, data=data, files=files, timeout=120)
    _raise_for_status(resp)
    return resp.json()


def _raise_for_status(resp: requests.Response) -> None:
    if resp.status_code >= 400:
        raise RuntimeError(f"{resp.request.method} {resp.url} failed: {resp.status_code} {resp.text}")


def _wait_job(*, base: str, job_id: str, timeout_sec: float = 120.0) -> dict:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        job = _get_json(f"{base}/jobs/{job_id}")
        state = job.get("state")
        if state in {"SUCCEEDED", "FAILED"}:
            print(f"job {job_id} -> {state}")
            if state == "FAILED":
                raise RuntimeError(f"job failed: {job.get('error')}")
            return job
        time.sleep(0.5)
    raise TimeoutError(f"job timeout: {job_id}")


if __name__ == "__main__":
    main()
