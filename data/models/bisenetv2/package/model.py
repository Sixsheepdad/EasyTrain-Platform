from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn


def _load_local_bisenet_class():
    model_file = Path(__file__).resolve().with_name("bisenetv2.py")
    spec = importlib.util.spec_from_file_location("_plugin_bisenetv2", model_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load local module: {model_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, "BiSeNetV2", None)
    if cls is None:
        raise ImportError("BiSeNetV2 class not found in bisenetv2.py")
    return cls


BiSeNetV2 = _load_local_bisenet_class()


class BiSeNetV2Plugin(nn.Module):
    """Adapter that satisfies the platform model plugin contract."""

    def __init__(self, *, num_classes: int, in_channels: int) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be > 0")
        if in_channels <= 0:
            raise ValueError("in_channels must be > 0")

        # Original BiSeNetV2 is implemented for 3-channel input.
        self.input_adapter = nn.Identity() if in_channels == 3 else nn.Conv2d(in_channels, 3, 1, 1, 0, bias=False)
        self.net = BiSeNetV2(
            n_classes=num_classes,
            aux_mode="eval",
            use_pretrained_backbone=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_adapter(x)
        out = self.net(x)
        if isinstance(out, tuple):
            return out[0]
        if isinstance(out, dict):
            logits = out.get("logits")
            if logits is None:
                raise ValueError("model output dict must contain 'logits'")
            return logits
        return out


def build_model(cfg: dict) -> torch.nn.Module:
    num_classes = int(cfg["num_classes"])
    in_channels = int(cfg["in_channels"])
    return BiSeNetV2Plugin(num_classes=num_classes, in_channels=in_channels)
