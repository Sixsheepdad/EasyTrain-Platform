from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


class JobState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    job_type: str
    state: JobState
    created_at_utc: str
    updated_at_utc: str
    payload: dict[str, Any]
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "state": self.state.value,
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "payload": self.payload,
            "result": self.result,
            "error": self.error,
        }


class BaseWorkerExecutor:
    def submit_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        raise NotImplementedError


class SyncWorkerExecutor(BaseWorkerExecutor):
    def __init__(self, *, storage: StoragePaths) -> None:
        self._storage = storage
        self._lock = threading.Lock()

    def submit_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex}"
        now = _utc_now()
        record = JobRecord(
            job_id=job_id,
            job_type=job_type,
            state=JobState.PENDING,
            created_at_utc=now,
            updated_at_utc=now,
            payload=payload,
        )
        self._persist(record)

        try:
            self._persist(_with_state(record, state=JobState.RUNNING))
            result = _jsonable(fn())
            done = _with_state(record, state=JobState.SUCCEEDED, result=result)
            self._persist(done)
            return done.to_dict()
        except Exception as exc:
            failed = _with_state(record, state=JobState.FAILED, error=str(exc))
            self._persist(failed)
            return failed.to_dict()

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        return _read_job_record(storage=self._storage, job_id=job_id)

    def _persist(self, record: JobRecord) -> None:
        with self._lock:
            _write_job_record(storage=self._storage, record=record)


class AsyncWorkerExecutor(BaseWorkerExecutor):
    def __init__(self, *, storage: StoragePaths, max_workers: int = 2) -> None:
        if max_workers <= 0:
            raise ValueError("max_workers must be > 0")
        self._storage = storage
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="rs-worker")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}

    def submit_job(
        self,
        *,
        job_type: str,
        payload: dict[str, Any],
        fn: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex}"
        now = _utc_now()
        record = JobRecord(
            job_id=job_id,
            job_type=job_type,
            state=JobState.PENDING,
            created_at_utc=now,
            updated_at_utc=now,
            payload=payload,
        )
        with self._lock:
            self._jobs[job_id] = record
            _write_job_record(storage=self._storage, record=record)
        self._pool.submit(self._run_job, record, fn)
        return record.to_dict()

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id].to_dict()
        return _read_job_record(storage=self._storage, job_id=job_id)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)

    def _run_job(self, base: JobRecord, fn: Callable[[], dict[str, Any]]) -> None:
        running = _with_state(base, state=JobState.RUNNING)
        self._update_job(running)

        try:
            result = _jsonable(fn())
            done = _with_state(base, state=JobState.SUCCEEDED, result=result)
            self._update_job(done)
        except Exception as exc:
            failed = _with_state(base, state=JobState.FAILED, error=str(exc))
            self._update_job(failed)

    def _update_job(self, record: JobRecord) -> None:
        with self._lock:
            self._jobs[record.job_id] = record
            _write_job_record(storage=self._storage, record=record)


def _with_state(
    base: JobRecord,
    *,
    state: JobState,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> JobRecord:
    return JobRecord(
        job_id=base.job_id,
        job_type=base.job_type,
        state=state,
        created_at_utc=base.created_at_utc,
        updated_at_utc=_utc_now(),
        payload=base.payload,
        result=result,
        error=error,
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_job_record(*, storage: StoragePaths, record: JobRecord) -> None:
    job_dir = storage.job_dir(record.job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        job_dir / "job.json",
        json.dumps(record.to_dict(), indent=2, sort_keys=True),
    )


def _read_job_record(*, storage: StoragePaths, job_id: str) -> dict[str, Any]:
    job_file = storage.job_file(job_id)
    if not job_file.is_file():
        # backward compatibility for legacy locations under runs/{job_id}/job.json
        legacy_job_file = storage.run_dir(job_id) / "job.json"
        if legacy_job_file.is_file():
            job_file = legacy_job_file
        else:
            raise FileNotFoundError(f"job not found: {job_id}")
    return json.loads(job_file.read_text(encoding="utf-8"))


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)
