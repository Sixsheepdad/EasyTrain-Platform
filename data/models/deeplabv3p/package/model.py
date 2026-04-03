from __future__ import annotations

from pathlib import Path
import sys

import torch.nn as nn


_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from net.deeplabv3_plus import DeepLab


def build_model(cfg: dict) -> nn.Module:
    num_classes = int(cfg["num_classes"])
    in_channels = int(cfg.get("in_channels", 3))
    if in_channels != 3:
        raise ValueError("This DeepLabV3+ package currently supports in_channels=3 only.")

    backbone = str(cfg.get("backbone", "mobilenet"))
    downsample_factor = int(cfg.get("downsample_factor", 16))

    # Keep pretrained disabled in platform validation/training path to avoid network dependency.
    return DeepLab(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=False,
        downsample_factor=downsample_factor,
    )
