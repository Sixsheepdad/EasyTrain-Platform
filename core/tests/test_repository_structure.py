from pathlib import Path


def test_mandatory_repository_structure_exists() -> None:
    root = Path(__file__).resolve().parents[2]
    required = [
        "docker",
        "scripts",
        "data",
        "backend",
        "core",
        "worker",
        "examples",
        "webui",
    ]

    for name in required:
        assert (root / name).is_dir(), f"missing required directory: {name}"
