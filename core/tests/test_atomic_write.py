from rs_platform_core.storage.atomic import atomic_write_bytes, atomic_write_text


def test_atomic_write_text_replaces_target(tmp_path) -> None:
    target = tmp_path / "x" / "a.txt"

    atomic_write_text(target, "v1")
    assert target.read_text(encoding="utf-8") == "v1"

    atomic_write_text(target, "v2")
    assert target.read_text(encoding="utf-8") == "v2"


def test_atomic_write_bytes_replaces_target(tmp_path) -> None:
    target = tmp_path / "x" / "b.bin"

    atomic_write_bytes(target, b"abc")
    assert target.read_bytes() == b"abc"

    atomic_write_bytes(target, b"xyz")
    assert target.read_bytes() == b"xyz"
