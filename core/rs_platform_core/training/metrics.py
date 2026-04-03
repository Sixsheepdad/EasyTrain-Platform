from __future__ import annotations

from typing import Any


def compute_confusion_matrix(
    *,
    preds: Any,
    targets: Any,
    num_classes: int,
    ignore_index: int,
) -> Any:
    import torch

    if preds.ndim != 3:
        raise ValueError("preds must have shape (B, H, W)")
    if targets.ndim != 3:
        raise ValueError("targets must have shape (B, H, W)")
    if preds.shape != targets.shape:
        raise ValueError("preds and targets must have the same shape")

    valid = targets != ignore_index
    if valid.sum().item() == 0:
        return torch.zeros((num_classes, num_classes), dtype=torch.float64)

    p = preds[valid].to(torch.int64)
    t = targets[valid].to(torch.int64)
    encoded = t * num_classes + p
    bincount = torch.bincount(encoded, minlength=num_classes * num_classes)
    return bincount.reshape(num_classes, num_classes).to(torch.float64)


def compute_miou(*, confusion: Any) -> float:
    import torch

    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be a square matrix")

    diag = torch.diag(confusion)
    gt = confusion.sum(dim=1)
    pred = confusion.sum(dim=0)
    denom = gt + pred - diag
    valid = denom > 0
    if valid.sum().item() == 0:
        return 0.0
    iou = diag[valid] / denom[valid]
    return float(iou.mean().item())
