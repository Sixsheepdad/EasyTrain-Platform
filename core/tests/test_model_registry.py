import importlib.util
import zipfile

import pytest

from rs_platform_core.model_registry.registry import (
    get_model_metadata,
    register_model_package,
)
from rs_platform_core.storage.paths import StoragePaths


def test_model_registry_rejects_missing_model_py(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    zip_path = tmp_path / "bad_model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.txt", "no model here")

    with pytest.raises(ValueError, match="model.py"):
        register_model_package(
            storage=storage,
            model_id="bad1",
            package_zip=zip_path,
            num_classes=2,
            in_channels=3,
        )


def test_model_registry_requires_torch_for_validation(tmp_path) -> None:
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch is available in this environment")

    storage = StoragePaths.from_root(tmp_path / "data")
    zip_path = tmp_path / "model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "model.py",
            "def build_model(cfg):\n"
            "    return object()\n",
        )

    with pytest.raises(RuntimeError, match="torch is required"):
        register_model_package(
            storage=storage,
            model_id="m_no_torch",
            package_zip=zip_path,
            num_classes=2,
            in_channels=3,
        )


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_model_registry_contract_and_metadata(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    zip_path = tmp_path / "good_model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "model.py",
            "import torch\n"
            "import torch.nn as nn\n"
            "\n"
            "class TinySeg(nn.Module):\n"
            "    def __init__(self, in_channels, num_classes):\n"
            "        super().__init__()\n"
            "        self.head = nn.Conv2d(in_channels, num_classes, kernel_size=1)\n"
            "\n"
            "    def forward(self, x):\n"
            "        return self.head(x)\n"
            "\n"
            "def build_model(cfg):\n"
            "    return TinySeg(cfg['in_channels'], cfg['num_classes'])\n",
        )
        zf.writestr("config.yaml", "name: tiny\n")

    metadata = register_model_package(
        storage=storage,
        model_id="m_ok",
        package_zip=zip_path,
        num_classes=4,
        in_channels=3,
        input_hw=(16, 16),
    )
    assert metadata["model_id"] == "m_ok"
    assert metadata["validation"]["output_shape"] == [2, 4, 16, 16]

    on_disk = get_model_metadata(storage=storage, model_id="m_ok")
    assert on_disk["model_id"] == "m_ok"
    assert (storage.model_dir("m_ok") / "package" / "model.py").is_file()


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_model_registry_supports_dataclass_in_model_module(tmp_path) -> None:
    storage = StoragePaths.from_root(tmp_path / "data")
    zip_path = tmp_path / "dataclass_model.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "model.py",
            "from dataclasses import dataclass\n"
            "import torch.nn as nn\n"
            "\n"
            "@dataclass\n"
            "class TrainCfg:\n"
            "    use_aux: bool = True\n"
            "\n"
            "class TinySeg(nn.Module):\n"
            "    def __init__(self, in_channels, num_classes):\n"
            "        super().__init__()\n"
            "        self.head = nn.Conv2d(in_channels, num_classes, kernel_size=1)\n"
            "\n"
            "    def forward(self, x):\n"
            "        return self.head(x)\n"
            "\n"
            "def build_model(cfg):\n"
            "    _ = TrainCfg()\n"
            "    return TinySeg(cfg['in_channels'], cfg['num_classes'])\n",
        )

    metadata = register_model_package(
        storage=storage,
        model_id="m_dataclass",
        package_zip=zip_path,
        num_classes=3,
        in_channels=3,
        input_hw=(8, 8),
    )
    assert metadata["model_id"] == "m_dataclass"
