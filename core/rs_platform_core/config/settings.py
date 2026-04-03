from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    data_root: Path


def load_settings() -> Settings:
    """Load required settings from environment.

    Raises:
        RuntimeError: If required environment variables are missing.
    """

    raw_root = os.getenv("RS_PLATFORM_DATA_ROOT")
    if not raw_root:
        raise RuntimeError("RS_PLATFORM_DATA_ROOT is required")

    return Settings(data_root=Path(raw_root).expanduser().resolve())
