"""Region label objective, Sec. 2.5."""

from __future__ import annotations

from torch import Tensor
from torch.nn import functional as F

from pasiformer.pasi.regions import Region


def region_loss(logits: Tensor, labels: Tensor, valid: Tensor) -> Tensor:
    losses = F.cross_entropy(logits, labels, reduction="none")
    weight = valid.to(losses.dtype)
    return (losses * weight).sum() / weight.sum().clamp_min(1.0)


def region_valid(labels: Tensor) -> Tensor:
    return labels.ne(int(Region.UNKNOWN))
