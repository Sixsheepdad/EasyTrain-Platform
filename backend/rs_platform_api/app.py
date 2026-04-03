from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rs_platform_core.config.settings import load_settings
from rs_platform_core.dataset.inspector import DatasetInspectionReport, LabelType, inspect_dataset
from rs_platform_core.dataset.preprocessing import preprocess_dataset
from rs_platform_core.dataset.testset import import_test_split
from rs_platform_core.inference.predictor import predict_run
from rs_platform_core.model_registry.registry import get_model_metadata, register_model_package
from rs_platform_core.runs.state import read_run_state
from rs_platform_core.storage.paths import StoragePaths
from rs_platform_core.training.trainer import train_run
from rs_platform_worker import AsyncWorkerExecutor, BaseWorkerExecutor, SyncWorkerExecutor

WEBUI_DIR = Path(__file__).resolve().parents[2] / "webui"


class PreprocessRequest(BaseModel):
    image_dir: str = Field(description="Path relative to raw/{dataset_id} or absolute path under it.")
    label_dir: str = Field(description="Path relative to raw/{dataset_id} or absolute path under it.")
    label_type: Literal["INDEX_MASK", "RGB_MASK"]
    val_ratio: float = 0.2
    random_seed: int = 42
    tile_size: int | list[int] | None = None
    stride: int | list[int] | None = None
    num_classes: int | None = None
    class_names: list[str] | None = None
    rgb_to_index: dict[str, int] | None = None


class RunCreateRequest(BaseModel):
    run_id: str
    dataset_id: str
    model_id: str
    num_classes: int
    in_channels: int
    epochs: int = 1
    batch_size: int = 2
    learning_rate: float = 1e-3
    num_workers: int = 0
    seed: int = 42
    device: Literal["cpu", "cuda"] = "cpu"
    load_package_weights: bool = False
    weights_mode: Literal["none", "full", "backbone"] = "none"
    weights_strict: bool = True
    augmentations: list[
        Literal["hflip", "vflip", "rot90", "brightness", "contrast", "gaussian_noise"]
    ] = Field(default_factory=list)
    optimizer_name: Literal["adam", "adamw", "sgd", "rmsprop"] = "adam"
    optimizer_params: dict[str, Any] = Field(default_factory=dict)
    scheduler_name: Literal[
        "none",
        "steplr",
        "multisteplr",
        "cosineannealinglr",
        "exponentiallr",
        "reducelronplateau",
    ] = "none"
    scheduler_params: dict[str, Any] = Field(default_factory=dict)


class PredictRequest(BaseModel):
    predict_id: str
    run_id: str
    dataset_id: str
    split: Literal["train", "val", "test"] = "test"
    checkpoint: Literal["best", "last"] = "best"
    device: Literal["cpu", "cuda"] = "cpu"


def create_app(
    *,
    data_root: str | Path | None = None,
    enable_async_worker: bool = True,
    worker_max_workers: int = 2,
) -> FastAPI:
    if data_root is None:
        storage = StoragePaths.from_root(load_settings().data_root)
    else:
        storage = StoragePaths.from_root(data_root)
    storage.root.mkdir(parents=True, exist_ok=True)

    worker: BaseWorkerExecutor
    if enable_async_worker:
        worker = AsyncWorkerExecutor(storage=storage, max_workers=worker_max_workers)
    else:
        worker = SyncWorkerExecutor(storage=storage)

    app = FastAPI(title="RS Semantic Segmentation Platform API", version="0.1.0")
    if WEBUI_DIR.is_dir():
        app.mount("/webui", StaticFiles(directory=str(WEBUI_DIR)), name="webui")

    @app.on_event("shutdown")
    def shutdown_worker() -> None:
        if isinstance(worker, AsyncWorkerExecutor):
            worker.shutdown()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/")
    def index() -> FileResponse:
        index_file = WEBUI_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="webui/index.html not found")
        return FileResponse(index_file)

    @app.post("/datasets/upload")
    async def upload_dataset(
        dataset_id: str = Form(...),
        dataset_zip: UploadFile = File(...),
    ) -> dict[str, Any]:
        raw_target = storage.raw_dataset_dir(dataset_id)
        if raw_target.exists():
            raise HTTPException(status_code=409, detail=f"dataset already exists: {dataset_id}")

        tmp_dir = raw_target.parent / f".tmp_{dataset_id}_{uuid.uuid4().hex}"
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            zip_path = tmp_dir / "dataset.zip"
            with zip_path.open("wb") as f:
                f.write(await dataset_zip.read())

            extracted = tmp_dir / "extracted"
            extracted.mkdir(parents=True, exist_ok=False)
            _safe_extract_zip(zip_path=zip_path, dst_dir=extracted)
            extracted.replace(raw_target)
        except HTTPException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "dataset_id": dataset_id,
            "raw_dir": str(raw_target),
        }

    @app.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        raw_root = storage.root / "raw"
        processed_root = storage.root / "processed"
        raw_ids = _list_child_dirs(raw_root)
        processed_ids = _list_child_dirs(processed_root)
        all_ids = sorted(set(raw_ids) | set(processed_ids))
        datasets = []
        for dataset_id in all_ids:
            datasets.append(
                {
                    "dataset_id": dataset_id,
                    "has_raw": dataset_id in raw_ids,
                    "has_processed": dataset_id in processed_ids,
                    "has_test": storage.processed_images_dir(dataset_id, "test").is_dir(),
                    "processed_meta_ready": (storage.processed_meta_dir(dataset_id) / "dataset.json").is_file(),
                }
            )
        return {"datasets": datasets}

    @app.get("/datasets/{dataset_id}/inspect")
    def inspect(dataset_id: str) -> dict[str, Any]:
        raw_root = storage.raw_dataset_dir(dataset_id)
        if not raw_root.is_dir():
            raise HTTPException(status_code=404, detail=f"dataset not found: {dataset_id}")
        try:
            report = inspect_dataset(raw_root)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _serialize_inspection_report(report)

    @app.post("/datasets/{dataset_id}/preprocess")
    def preprocess(dataset_id: str, req: PreprocessRequest, async_mode: bool = False) -> dict[str, Any]:
        raw_root = storage.raw_dataset_dir(dataset_id)
        if not raw_root.is_dir():
            raise HTTPException(status_code=404, detail=f"dataset not found: {dataset_id}")

        try:
            image_dir = _resolve_under_root(root=raw_root, value=req.image_dir)
            label_dir = _resolve_under_root(root=raw_root, value=req.label_dir)
            payload = {
                "dataset_id": dataset_id,
                "image_dir": str(image_dir),
                "label_dir": str(label_dir),
                "label_type": req.label_type,
            }
            task = lambda: {
                "dataset_id": dataset_id,
                "processed_dir": str(
                    preprocess_dataset(
                        storage=storage,
                        dataset_id=dataset_id,
                        image_dir=image_dir,
                        label_dir=label_dir,
                        label_type=LabelType(req.label_type),
                        val_ratio=req.val_ratio,
                        random_seed=req.random_seed,
                        tile_size=_to_hw_param(req.tile_size),
                        stride=_to_hw_param(req.stride),
                        num_classes=req.num_classes,
                        class_names=req.class_names,
                        rgb_to_index=_parse_rgb_to_index(req.rgb_to_index),
                    )
                ),
            }
            if async_mode:
                job = worker.submit_job(job_type="preprocess", payload=payload, fn=task)
                return JSONResponse(status_code=202, content={"job": job})
            out = task()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return out

    @app.post("/datasets/{dataset_id}/upload-test")
    async def upload_test_split(
        dataset_id: str,
        test_zip: UploadFile = File(...),
        image_dir: str | None = Form(None),
    ) -> dict[str, Any]:
        tmp_dir = storage.root / f".tmp_test_upload_{uuid.uuid4().hex}"
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            zip_path = tmp_dir / "test.zip"
            with zip_path.open("wb") as f:
                f.write(await test_zip.read())
            extracted = tmp_dir / "extracted"
            extracted.mkdir(parents=True, exist_ok=False)
            _safe_extract_zip(zip_path=zip_path, dst_dir=extracted)
            out = import_test_split(
                storage=storage,
                dataset_id=dataset_id,
                test_root=extracted,
                image_dir=image_dir,
            )
            return out
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    @app.post("/models/upload")
    async def upload_model(
        model_id: str = Form(...),
        model_zip: UploadFile = File(...),
        num_classes: int = Form(...),
        in_channels: int = Form(...),
        input_h: int = Form(64),
        input_w: int = Form(64),
    ) -> dict[str, Any]:
        tmp_zip = storage.root / f".tmp_model_{uuid.uuid4().hex}.zip"
        try:
            with tmp_zip.open("wb") as f:
                f.write(await model_zip.read())
            metadata = register_model_package(
                storage=storage,
                model_id=model_id,
                package_zip=tmp_zip,
                num_classes=num_classes,
                in_channels=in_channels,
                input_hw=(input_h, input_w),
            )
            return metadata
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_zip.unlink(missing_ok=True)

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        models_root = storage.root / "models"
        model_ids = _list_child_dirs(models_root)
        models = []
        for model_id in model_ids:
            model_dir = storage.model_dir(model_id)
            metadata_file = model_dir / "metadata.json"
            registered_at_utc = None
            if metadata_file.is_file():
                try:
                    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                    registered_at_utc = metadata.get("registered_at_utc")
                except Exception:
                    registered_at_utc = None
            models.append(
                {
                    "model_id": model_id,
                    "has_metadata": metadata_file.is_file(),
                    "registered_at_utc": registered_at_utc,
                }
            )
        return {"models": models}

    @app.get("/models/{model_id}")
    def get_model(model_id: str) -> dict[str, Any]:
        try:
            return get_model_metadata(storage=storage, model_id=model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/runs")
    def create_run(req: RunCreateRequest, async_mode: bool = False) -> dict[str, Any]:
        return _submit_run(req=req, async_mode=async_mode, external_weights_path=None)

    @app.post("/runs/upload")
    async def create_run_with_uploaded_weights(
        run_config: str = Form(...),
        weights_file: UploadFile | None = File(None),
        async_mode: bool = False,
    ) -> dict[str, Any]:
        try:
            req = RunCreateRequest.model_validate(json.loads(run_config))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid run_config JSON: {exc}") from exc

        if req.weights_mode == "none":
            if weights_file is not None:
                raise HTTPException(
                    status_code=400,
                    detail="weights_file is not allowed when weights_mode='none'",
                )
            return _submit_run(req=req, async_mode=async_mode, external_weights_path=None)

        if weights_file is None:
            raise HTTPException(
                status_code=400,
                detail="weights_file is required when weights_mode is not 'none'",
            )

        upload_dir = storage.root / ".uploaded_weights"
        upload_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(weights_file.filename or "weights.pth").suffix or ".pth"
        saved_path = (upload_dir / f"{req.run_id}_{uuid.uuid4().hex}{suffix}").resolve()
        try:
            with saved_path.open("wb") as f:
                f.write(await weights_file.read())
        except Exception as exc:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"failed to save uploaded weights: {exc}") from exc

        return _submit_run(
            req=req,
            async_mode=async_mode,
            external_weights_path=str(saved_path),
        )

    def _submit_run(
        *,
        req: RunCreateRequest,
        async_mode: bool,
        external_weights_path: str | None,
    ) -> dict[str, Any]:
        payload = {"run_id": req.run_id, "dataset_id": req.dataset_id, "model_id": req.model_id}

        def task() -> dict[str, Any]:
            try:
                cfg = req.model_dump()
                if external_weights_path is not None:
                    cfg["external_weights_path"] = external_weights_path
                return {"run_id": req.run_id, "metrics": train_run(storage=storage, cfg=cfg)}
            finally:
                if external_weights_path is not None:
                    Path(external_weights_path).unlink(missing_ok=True)

        try:
            if async_mode:
                job = worker.submit_job(job_type="train", payload=payload, fn=task)
                return JSONResponse(status_code=202, content={"job": job, "run_id": req.run_id})
            return task()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/predict")
    def create_prediction(req: PredictRequest, async_mode: bool = False) -> dict[str, Any]:
        payload = {
            "predict_id": req.predict_id,
            "run_id": req.run_id,
            "dataset_id": req.dataset_id,
            "split": req.split,
        }

        def task() -> dict[str, Any]:
            return predict_run(storage=storage, cfg=req.model_dump())

        try:
            if async_mode:
                job = worker.submit_job(job_type="predict", payload=payload, fn=task)
                return JSONResponse(
                    status_code=202,
                    content={
                        "job": job,
                        "predict_id": req.predict_id,
                        "run_id": req.run_id,
                    },
                )
            return task()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/runs")
    def list_runs() -> dict[str, Any]:
        runs_root = storage.root / "runs"
        run_ids = _list_child_dirs(runs_root)
        runs = []
        for run_id in run_ids:
            run_dir = storage.run_dir(run_id)
            state_file = run_dir / "state.json"
            if not state_file.is_file():
                continue
            state = None
            updated_at_utc = None
            error = None
            try:
                state_obj = json.loads(state_file.read_text(encoding="utf-8"))
                state = state_obj.get("state")
                updated_at_utc = state_obj.get("updated_at_utc")
                error = state_obj.get("error")
            except Exception:
                state = None
            runs.append(
                {
                    "run_id": run_id,
                    "state": state,
                    "updated_at_utc": updated_at_utc,
                    "error": error,
                    "has_metrics": (run_dir / "metrics.json").is_file(),
                }
            )
        runs.sort(key=lambda x: x["run_id"])
        return {"runs": runs}

    @app.get("/jobs")
    def list_jobs() -> dict[str, Any]:
        jobs_root = storage.jobs_dir()
        job_ids = _list_child_dirs(jobs_root)
        # backward compatibility: include legacy job records under runs/job_*/
        runs_root = storage.root / "runs"
        for legacy_id in _list_child_dirs(runs_root):
            if legacy_id.startswith("job_") and legacy_id not in job_ids:
                job_ids.append(legacy_id)
        jobs = []
        for item_id in sorted(job_ids):
            job_file = storage.job_file(item_id)
            if not job_file.is_file():
                job_file = storage.run_dir(item_id) / "job.json"
            if not job_file.is_file():
                continue
            try:
                job = json.loads(job_file.read_text(encoding="utf-8"))
                jobs.append(job)
            except Exception:
                jobs.append({"job_id": item_id, "state": None, "error": "failed to parse job.json"})
        jobs.sort(key=lambda x: str(x.get("job_id", "")))
        return {"jobs": jobs}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            return worker.get_job(job_id=job_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        run_dir = storage.run_dir(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")

        state = read_run_state(storage=storage, run_id=run_id)
        metrics_file = run_dir / "metrics.json"
        metrics = None
        if metrics_file.is_file():
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        return {
            "run_id": run_id,
            "state": state,
            "metrics": metrics,
        }

    @app.get("/runs/{run_id}/logs")
    def get_run_logs(run_id: str, tail: int = 200) -> dict[str, Any]:
        run_dir = storage.run_dir(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        if tail <= 0:
            raise HTTPException(status_code=400, detail="tail must be > 0")

        log_file = run_dir / "logs" / "train.log"
        if not log_file.is_file():
            return {"run_id": run_id, "exists": False, "offset": 0, "total_lines": 0, "lines": []}

        all_lines = log_file.read_text(encoding="utf-8").splitlines()
        total_lines = len(all_lines)
        offset = max(0, total_lines - tail)
        lines = all_lines[offset:]
        return {
            "run_id": run_id,
            "exists": True,
            "offset": offset,
            "total_lines": total_lines,
            "lines": lines,
        }

    @app.get("/runs/{run_id}/artifacts")
    def get_artifacts(run_id: str) -> dict[str, Any]:
        run_dir = storage.run_dir(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")

        artifacts = [
            str(p.relative_to(run_dir))
            for p in sorted(run_dir.rglob("*"))
            if p.is_file()
        ]
        return {"run_id": run_id, "artifacts": artifacts}

    @app.get("/runs/{run_id}/predictions")
    def list_predictions(run_id: str) -> dict[str, Any]:
        run_dir = storage.run_dir(run_id)
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run not found: {run_id}")
        predictions_dir = storage.run_predictions_dir(run_id)
        if not predictions_dir.is_dir():
            return {"run_id": run_id, "predictions": []}

        rows: list[dict[str, Any]] = []
        for p in sorted(predictions_dir.iterdir()):
            if not p.is_dir():
                continue
            summary_file = p / "summary.json"
            row = {"predict_id": p.name, "has_summary": summary_file.is_file()}
            if summary_file.is_file():
                try:
                    row["summary"] = json.loads(summary_file.read_text(encoding="utf-8"))
                except Exception:
                    row["summary"] = None
            rows.append(row)
        return {"run_id": run_id, "predictions": rows}

    @app.get("/runs/{run_id}/predictions/{predict_id}")
    def get_prediction(run_id: str, predict_id: str) -> dict[str, Any]:
        pred_dir = storage.run_prediction_dir(run_id, predict_id)
        if not pred_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"prediction not found: {predict_id}")
        summary_file = pred_dir / "summary.json"
        if summary_file.is_file():
            return json.loads(summary_file.read_text(encoding="utf-8"))
        artifacts = [
            str(p.relative_to(pred_dir))
            for p in sorted(pred_dir.rglob("*"))
            if p.is_file()
        ]
        return {
            "predict_id": predict_id,
            "run_id": run_id,
            "artifacts": artifacts,
        }

    return app


def _safe_extract_zip(*, zip_path: Path, dst_dir: Path) -> None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = info.filename
            candidate = (dst_dir / member).resolve()
            try:
                candidate.relative_to(dst_dir.resolve())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"unsafe zip member: {member}") from exc
        zf.extractall(path=dst_dir)


def _list_child_dirs(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted([p.name for p in root.iterdir() if p.is_dir()])


def _resolve_under_root(*, root: Path, value: str) -> Path:
    p = Path(value)
    resolved = p.resolve() if p.is_absolute() else (root / p).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path must stay under dataset root: {value}") from exc
    return resolved


def _parse_rgb_to_index(raw: dict[str, int] | None) -> dict[tuple[int, int, int], int] | None:
    if raw is None:
        return None
    parsed: dict[tuple[int, int, int], int] = {}
    for key, value in raw.items():
        parts = [x.strip() for x in key.split(",")]
        if len(parts) != 3:
            raise ValueError(f"invalid rgb_to_index key: {key}, expected 'R,G,B'")
        try:
            rgb = (int(parts[0]), int(parts[1]), int(parts[2]))
        except Exception as exc:
            raise ValueError(f"invalid rgb values in key: {key}") from exc
        if any(v < 0 or v > 255 for v in rgb):
            raise ValueError(f"rgb values must be within [0,255]: {key}")
        parsed[rgb] = int(value)
    return parsed


def _to_hw_param(value: int | list[int] | None) -> int | tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if len(value) != 2:
        raise ValueError("tile_size/stride list must have exactly two values")
    return int(value[0]), int(value[1])


def _serialize_inspection_report(report: DatasetInspectionReport) -> dict[str, Any]:
    return {
        "dataset_root": str(report.dataset_root),
        "image_dir": str(report.image_dir) if report.image_dir else None,
        "label_dir": str(report.label_dir) if report.label_dir else None,
        "image_dir_candidates": [str(p) for p in report.image_dir_candidates],
        "label_dir_candidates": [str(p) for p in report.label_dir_candidates],
        "total_images": report.total_images,
        "total_labels": report.total_labels,
        "matched_pairs": [
            {
                "source_id": p.source_id,
                "image_path": str(p.image_path),
                "label_path": str(p.label_path),
            }
            for p in report.matched_pairs
        ],
        "label_type": report.label_type.value,
        "estimated_num_classes": report.estimated_num_classes,
        "requires_confirmation": list(report.requires_confirmation),
    }
