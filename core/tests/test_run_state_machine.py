from rs_platform_core.runs.state import RunState, read_run_state, write_run_state
from rs_platform_core.storage.paths import StoragePaths


def test_run_state_machine_persistence(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    run_id = "run_1"

    write_run_state(storage=storage, run_id=run_id, state=RunState.PENDING)
    s1 = read_run_state(storage=storage, run_id=run_id)
    assert s1["state"] == "PENDING"
    assert s1["error"] is None

    write_run_state(storage=storage, run_id=run_id, state=RunState.RUNNING)
    s2 = read_run_state(storage=storage, run_id=run_id)
    assert s2["state"] == "RUNNING"

    write_run_state(
        storage=storage,
        run_id=run_id,
        state=RunState.FAILED,
        error="boom",
    )
    s3 = read_run_state(storage=storage, run_id=run_id)
    assert s3["state"] == "FAILED"
    assert s3["error"] == "boom"
