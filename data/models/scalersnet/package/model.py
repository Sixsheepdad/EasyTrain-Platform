from pathlib import Path
import sys
import torch.nn as nn

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from scalersnet import ScaleRSNet


def build_model(cfg: dict) -> nn.Module:
    num_classes = int(cfg["num_classes"])
    in_channels = int(cfg.get("in_channels", 3))
    base_channels = int(cfg.get("base_channels", 64))  # 可选
    return ScaleRSNet(
        in_channels=in_channels,
        out_channels=num_classes,
        base_channels=base_channels,
    )
 