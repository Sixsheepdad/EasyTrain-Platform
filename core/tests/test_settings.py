import os

import pytest

from rs_platform_core.config.settings import load_settings


def test_load_settings_reads_data_root(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("RS_PLATFORM_DATA_ROOT", str(tmp_path))
    settings = load_settings()
    assert settings.data_root == tmp_path.resolve()


def test_load_settings_requires_env(monkeypatch) -> None:
    monkeypatch.delenv("RS_PLATFORM_DATA_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="RS_PLATFORM_DATA_ROOT is required"):
        load_settings()
