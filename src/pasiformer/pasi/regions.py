"""Four-region partition and guideline weights, Sec. 1 and Sec. 2.3."""

from __future__ import annotations

from enum import IntEnum

import torch
from torch import Tensor


class Region(IntEnum):
    HEAD = 0
    TRUNK = 1
    UPPER = 2
    LOWER = 3
    UNKNOWN = 4


REGION_COUNT = 5
OBSERVED_REGION_COUNT = 4
REGION_NAMES: tuple[str, ...] = ("head", "trunk", "upper", "lower", "unknown")
GUIDELINE_WEIGHTS: tuple[float, ...] = (0.10, 0.30, 0.20, 0.40, 0.0)
OBSERVED_WEIGHTS: tuple[float, ...] = GUIDELINE_WEIGHTS[:OBSERVED_REGION_COUNT]


def weight_tensor(dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.tensor(GUIDELINE_WEIGHTS, dtype=dtype)


def observed_weight_tensor(dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.tensor(OBSERVED_WEIGHTS, dtype=dtype)


def parse_region(value: str | int) -> Region:
    if isinstance(value, int):
        return Region(value)
    key = value.strip().lower().replace("-", "_")
    aliases = {
        "head": Region.HEAD,
        "trunk": Region.TRUNK,
        "upper": Region.UPPER,
        "upper_limb": Region.UPPER,
        "lower": Region.LOWER,
        "lower_limb": Region.LOWER,
        "unknown": Region.UNKNOWN,
    }
    if key not in aliases:
        raise ValueError(f"unknown region label: {value!r}")
    return aliases[key]


def observed_mask(regions: Tensor) -> Tensor:
    return regions.ne(int(Region.UNKNOWN))
