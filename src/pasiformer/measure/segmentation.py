"""Plaque mask metrics, Sec. 2.9."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F


def dice_score(prediction: NDArray[np.bool_], reference: NDArray[np.bool_]) -> float:
    prediction = np.asarray(prediction, dtype=bool).reshape(-1)
    reference = np.asarray(reference, dtype=bool).reshape(-1)
    denominator = prediction.sum() + reference.sum()
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(prediction, reference).sum() / denominator)


def iou_score(prediction: NDArray[np.bool_], reference: NDArray[np.bool_]) -> float:
    prediction = np.asarray(prediction, dtype=bool).reshape(-1)
    reference = np.asarray(reference, dtype=bool).reshape(-1)
    union = np.logical_or(prediction, reference).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(prediction, reference).sum() / union)


def _boundary(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(0)
    kernel = torch.ones((1, 1, 3, 3), dtype=mask.dtype, device=mask.device)
    eroded = (F.conv2d(mask, kernel, padding=1) >= 9.0).to(mask.dtype)
    return (mask - eroded).clamp_min(0.0)


def _dilate(boundary: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return boundary
    kernel = torch.ones(
        (1, 1, 2 * radius + 1, 2 * radius + 1), dtype=boundary.dtype, device=boundary.device
    )
    return (F.conv2d(boundary, kernel, padding=radius) > 0).to(boundary.dtype)


def boundary_f1(prediction: torch.Tensor, reference: torch.Tensor, tolerance: int = 2) -> float:
    predicted_boundary = _boundary(prediction.float())
    reference_boundary = _boundary(reference.float())
    if predicted_boundary.sum() == 0 and reference_boundary.sum() == 0:
        return 1.0
    if predicted_boundary.sum() == 0 or reference_boundary.sum() == 0:
        return 0.0
    matched_prediction = (predicted_boundary * _dilate(reference_boundary, tolerance)).sum()
    matched_reference = (reference_boundary * _dilate(predicted_boundary, tolerance)).sum()
    precision = float(matched_prediction / predicted_boundary.sum().clamp_min(1.0))
    recall = float(matched_reference / reference_boundary.sum().clamp_min(1.0))
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _points(boundary: torch.Tensor, limit: int = 2048) -> torch.Tensor:
    coordinates = torch.nonzero(boundary.reshape(-1), as_tuple=False).to(torch.float32)
    if coordinates.shape[0] > limit:
        stride = int(np.ceil(coordinates.shape[0] / limit))
        coordinates = coordinates[::stride]
    return coordinates


def hausdorff_95(prediction: torch.Tensor, reference: torch.Tensor) -> float:
    predicted = _points(_boundary(prediction.float()))
    target = _points(_boundary(reference.float()))
    if predicted.shape[0] == 0 or target.shape[0] == 0:
        return float("nan")
    distances = torch.cdist(predicted, target)
    forward = distances.min(dim=1).values
    backward = distances.min(dim=0).values
    stacked = torch.cat((forward, backward))
    return float(torch.quantile(stacked, 0.95))


@dataclass(frozen=True)
class SegmentationSummary:
    dice: float
    iou: float
    boundary_f1: float
    hausdorff95: float

    def as_dict(self) -> dict[str, float]:
        return {
            "dice": self.dice,
            "iou": self.iou,
            "boundary_f1": self.boundary_f1,
            "hausdorff95": self.hausdorff95,
        }
