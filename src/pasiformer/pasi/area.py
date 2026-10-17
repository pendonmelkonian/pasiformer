"""Area fraction and the guideline area band, Sec. 2.3."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def fraction_from_mask(mask: Tensor) -> Tensor:
    if mask.ndim < 2:
        raise ValueError("mask needs at least two spatial dimensions")
    return mask.mean(dim=tuple(range(mask.ndim - 2, mask.ndim)))


def band_from_fraction(fraction: Tensor, max_band: int = 6) -> Tensor:
    if fraction.numel() and (bool((fraction < 0).any()) or bool((fraction > 1).any())):
        raise ValueError("area fraction must lie in [0, 1]")
    scaled = fraction * max_band
    hard = torch.ceil(scaled).clamp(max=float(max_band))
    return scaled + (hard - scaled).detach()


def hard_band(fraction: Tensor, max_band: int = 6) -> Tensor:
    scaled = fraction * max_band
    return torch.ceil(scaled).clamp(max=float(max_band))


def mask_area_fraction(mask: Tensor, field_of_view: float | None = None) -> Tensor:
    fraction = fraction_from_mask(mask)
    if field_of_view is not None:
        if field_of_view <= 0:
            raise ValueError("field_of_view must be positive")
        fraction = fraction / field_of_view
    return fraction.clamp(0.0, 1.0)


def band_reference_table(max_band: int = 6) -> list[tuple[float, float, int]]:
    rows: list[tuple[float, float, int]] = []
    for band in range(max_band + 1):
        lower = band / max_band
        upper = min(1.0, (band + 1) / max_band)
        rows.append((lower, upper, band))
    return rows


def band_for_fraction(fraction: float, max_band: int = 6) -> int:
    if not math.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
        raise ValueError("area fraction must be finite and lie in [0, 1]")
    return int(min(max_band, math.ceil(fraction * max_band)))
