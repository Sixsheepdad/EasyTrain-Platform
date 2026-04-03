from pathlib import Path

from rs_platform_core.training.trainer import _atomic_torch_save


class _FakeTorch:
    @staticmethod
    def save(payload, filename):
        p = Path(filename)
        if p.name.startswith(".tmp_"):
            raise RuntimeError("invalid file name for fake torch")
        p.write_bytes(b"ok")


def test_atomic_torch_save_uses_compatible_temp_name(tmp_path) -> None:
    target = tmp_path / "checkpoints" / "last.pth"
    _atomic_torch_save({"a": 1}, target, torch_module=_FakeTorch())
    assert target.is_file()
    assert target.read_bytes() == b"ok"
