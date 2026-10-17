"""Plaque mask objective: soft Dice plus binary cross-entropy, Sec. 2.5."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def dice_coefficient(probability: Tensor, target: Tensor, epsilon: float = 1e-6) -> Tensor:
    if probability.shape != target.shape:
        raise ValueError("probability and target must share a shape")
    dimensions = tuple(range(1, probability.ndim))
    intersection = torch.sum(probability * target, dim=dimensions)
    denominator = torch.sum(probability, dim=dimensions) + torch.sum(target, dim=dimensions)
    return (2.0 * intersection + epsilon) / (denominator + epsilon)


def dice_loss(probability: Tensor, target: Tensor, valid: Tensor, epsilon: float = 1e-6) -> Tensor:
    scores = dice_coefficient(probability, target, epsilon)
    weight = valid.to(scores.dtype)
    return 1.0 - (scores * weight).sum() / weight.sum().clamp_min(1.0)


def bce_loss(logits: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    losses = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    per_sample = losses.mean(dim=tuple(range(1, losses.ndim)))
    weight = valid.to(per_sample.dtype)
    return (per_sample * weight).sum() / weight.sum().clamp_min(1.0)


def segmentation_loss(
    logits: Tensor,
    target: Tensor,
    valid: Tensor,
    dice_weight: float = 1.0,
    bce_weight: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor]:
    probability = torch.sigmoid(logits)
    dice = dice_loss(probability, target, valid)
    bce = bce_loss(logits, target, valid)
    return dice_weight * dice + bce_weight * bce, dice, bce
