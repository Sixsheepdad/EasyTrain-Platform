import time

from rs_platform_core.storage.paths import StoragePaths
from rs_platform_worker.executor import AsyncWorkerExecutor, SyncWorkerExecutor


def test_sync_worker_executor_success_and_failure(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    worker = SyncWorkerExecutor(storage=storage)

    ok = worker.submit_job(
        job_type="unit",
        payload={"x": 1},
        fn=lambda: {"value": 42},
    )
    assert ok["state"] == "SUCCEEDED"
    assert ok["result"]["value"] == 42

    fail = worker.submit_job(
        job_type="unit",
        payload={"x": 2},
        fn=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert fail["state"] == "FAILED"
    assert "boom" in fail["error"]

    loaded = worker.get_job(job_id=ok["job_id"])
    assert loaded["job_id"] == ok["job_id"]
    assert loaded["state"] == "SUCCEEDED"
    assert storage.job_file(ok["job_id"]).is_file()
    assert not (storage.run_dir(ok["job_id"]) / "job.json").is_file()


def test_async_worker_executor_runs_in_background(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    worker = AsyncWorkerExecutor(storage=storage, max_workers=1)
    try:
        job = worker.submit_job(
            job_type="unit",
            payload={"mode": "async"},
            fn=lambda: {"done": True},
        )
        assert job["state"] == "PENDING"

        terminal = None
        for _ in range(50):
            current = worker.get_job(job_id=job["job_id"])
            if current["state"] in {"SUCCEEDED", "FAILED"}:
                terminal = current
                break
            time.sleep(0.02)

        assert terminal is not None
        assert terminal["state"] == "SUCCEEDED"
        assert terminal["result"]["done"] is True
        assert storage.job_file(job["job_id"]).is_file()
        assert not (storage.run_dir(job["job_id"]) / "job.json").is_file()
    finally:
        worker.shutdown()
