import pytest

from rs_platform_core.training.trainer import (
    _extract_state_dict,
    _heuristic_load_backbone,
    _looks_like_grouped_submodule_weights,
    _strip_module_prefix_if_needed,
    _try_load_grouped_backbone,
)


class _FakeIncompatible:
    def __init__(self) -> None:
        self.missing_keys = []
        self.unexpected_keys = []


class _FakeSubmodule:
    def __init__(self) -> None:
        self.loaded = {}

    def load_state_dict(self, state, strict=True):  # noqa: ARG002
        self.loaded = dict(state)
        return _FakeIncompatible()


class _FakeModel:
    def __init__(self) -> None:
        self.backbone = _FakeSubmodule()


class _FakeInner:
    def __init__(self) -> None:
        self.segment = _FakeSubmodule()
        self.detail = _FakeSubmodule()
        self.bga = _FakeSubmodule()


class _FakeWrappedModel:
    def __init__(self) -> None:
        self.net = _FakeInner()


def test_extract_state_dict_supports_common_layouts() -> None:
    assert _extract_state_dict({"a": 1}) == {"a": 1}
    assert _extract_state_dict({"state_dict": {"a": 1}}) == {"a": 1}
    assert _extract_state_dict({"model_state_dict": {"a": 1}}) == {"a": 1}


def test_extract_state_dict_rejects_unknown_layout() -> None:
    with pytest.raises(ValueError, match="supported state_dict"):
        _extract_state_dict(["bad"])  # type: ignore[arg-type]


def test_strip_module_prefix_if_needed() -> None:
    assert _strip_module_prefix_if_needed({"module.a": 1, "module.b": 2}) == {"a": 1, "b": 2}
    assert _strip_module_prefix_if_needed({"a": 1, "module.b": 2}) == {"a": 1, "module.b": 2}


def test_heuristic_backbone_loader_loads_prefixed_keys() -> None:
    model = _FakeModel()
    report = _heuristic_load_backbone(
        model=model,
        state_dict={"backbone.conv.weight": 1, "head.weight": 2},
        strict=True,
    )
    assert report["loaded_prefixes"] == ["backbone"]
    assert model.backbone.loaded == {"conv.weight": 1}


def test_heuristic_backbone_loader_rejects_when_no_prefix_matches() -> None:
    model = _FakeModel()
    with pytest.raises(ValueError, match="could not find loadable prefixes"):
        _heuristic_load_backbone(
            model=model,
            state_dict={"head.weight": 1},
            strict=True,
        )


def test_heuristic_backbone_loader_supports_nested_prefixes() -> None:
    model = _FakeWrappedModel()
    report = _heuristic_load_backbone(
        model=model,
        state_dict={"net.segment.block.weight": 1},
        strict=True,
    )
    assert report["loaded_prefixes"] == ["net.segment"]
    assert model.net.segment.loaded == {"block.weight": 1}


def test_try_load_grouped_backbone_weights() -> None:
    model = _FakeWrappedModel()
    report = _try_load_grouped_backbone(
        model=model,
        state_dict={
            "detail": {"x.weight": 1},
            "segment": {"y.weight": 2},
            "bga": {"z.weight": 3},
        },
        strict=True,
    )
    assert report is not None
    assert "net.detail" in report["loaded_prefixes"]
    assert "net.segment" in report["loaded_prefixes"]
    assert "net.bga" in report["loaded_prefixes"]
    assert model.net.detail.loaded == {"x.weight": 1}


def test_looks_like_grouped_submodule_weights() -> None:
    assert _looks_like_grouped_submodule_weights({"detail": {"a": 1}, "segment": {"b": 2}})
    assert not _looks_like_grouped_submodule_weights({"net.detail.a": 1})
