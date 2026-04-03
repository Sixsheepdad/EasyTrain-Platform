from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from rs_platform_core.storage.atomic import atomic_write_text
from rs_platform_core.storage.paths import StoragePaths


class RunState(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class RunStateRecord:
    run_id: str
    state: RunState
    updated_at_utc: str
    error: str | None = None


def write_run_state(
    *,
    storage: StoragePaths,
    run_id: str,
    state: RunState,
    error: str | None = None,
) -> RunStateRecord:
    payload = RunStateRecord(
        run_id=run_id,
        state=state,
        updated_at_utc=datetime.now(timezone.utc).isoformat(),
        error=error,
    )

    state_file = storage.run_state_file(run_id)
    atomic_write_text(
        state_file,
        json.dumps(
            {
                "run_id": payload.run_id,
                "state": payload.state.value,
                "updated_at_utc": payload.updated_at_utc,
                "error": payload.error,
            },
            indent=2,
            sort_keys=True,
        ),
    )
    return payload


def read_run_state(*, storage: StoragePaths, run_id: str) -> dict:
    state_file = storage.run_state_file(run_id)
    if not state_file.is_file():
        raise FileNotFoundError(f"state file not found for run_id={run_id}")
    return json.loads(state_file.read_text(encoding="utf-8"))
