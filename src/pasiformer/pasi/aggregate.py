"""Differentiable whole-patient aggregation, Sec. 2.3 Eq. (1) and Sec. 2.4."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from pasiformer.pasi.regions import GUIDELINE_WEIGHTS, OBSERVED_REGION_COUNT, Region, weight_tensor


@dataclass(frozen=True)
class SessionScore:
    score: Tensor
    contribution: Tensor
    observed: Tensor
    partial: Tensor


def region_contribution(band: Tensor, grade_sum: Tensor, weight: Tensor) -> Tensor:
    if band.shape != grade_sum.shape or band.shape != weight.shape:
        raise ValueError("band, grade_sum and weight must share a shape")
    return weight * band * grade_sum


def aggregate_session(
    band: Tensor,
    grades: Tensor,
    region: Tensor,
    observed: Tensor,
    weights: Tensor | None = None,
) -> SessionScore:
    if band.ndim != 2:
        raise ValueError("band must be [batch, regions]")
    if grades.shape != (band.shape[0], band.shape[1], 3):
        raise ValueError("grades must be [batch, regions, 3]")
    if region.shape != band.shape or observed.shape != band.shape:
        raise ValueError("region and observed must match band")
    table = weight_tensor(band.dtype) if weights is None else weights
    if table.numel() != OBSERVED_REGION_COUNT + 1:
        raise ValueError("weight table needs four observed weights and one unknown slot")
    safe_region = region.clamp(0, table.numel() - 1)
    region_weight = table[safe_region]
    contribution = region_weight * band * grades.sum(dim=-1) * observed.to(band.dtype)
    score = contribution.sum(dim=1)
    partial = observed.sum(dim=1).lt(OBSERVED_REGION_COUNT)
    return SessionScore(score=score, contribution=contribution, observed=observed, partial=partial)


def expected_region_weight(logits: Tensor, table: Tensor | None = None) -> Tensor:
    if logits.ndim != 2 or logits.shape[1] != OBSERVED_REGION_COUNT + 1:
        raise ValueError("region logits must be [batch, 5]")
    weights = weight_tensor(logits.dtype) if table is None else table
    probability = torch.softmax(logits, dim=-1)
    return torch.sum(probability * weights.unsqueeze(0), dim=-1)


def reference_score(
    bands: list[int],
    grade_triples: list[tuple[int, int, int]],
    regions: list[Region],
) -> float:
    if not (len(bands) == len(grade_triples) == len(regions)):
        raise ValueError("component lists must have equal length")
    total = 0.0
    for band, grades, region in zip(bands, grade_triples, regions, strict=True):
        if region is Region.UNKNOWN:
            continue
        total += float(GUIDELINE_WEIGHTS[int(region)]) * band * sum(grades)
    return total


def maximum_score() -> float:
    return float(weight_tensor().sum()) * 6.0 * 12.0
