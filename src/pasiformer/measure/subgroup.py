"""Skin-tone subgroup summaries, Sec. 3.5 and Table 4."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pasiformer.measure.bootstrap import two_sample_difference_interval


@dataclass(frozen=True)
class StratumSummary:
    light: float
    dark: float
    gap: float
    worst: float


def fitzpatrick_group(types: NDArray[np.int64]) -> NDArray[np.int64]:
    values = np.asarray(types, dtype=np.int64)
    if values.size and (values.min() < 1 or values.max() > 6):
        raise ValueError("Fitzpatrick types lie in 1-6")
    return (values > 3).astype(np.int64)


def metric_by_group(values: NDArray[np.float64], groups: NDArray[np.int64]) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    if values.shape != groups.shape:
        raise ValueError("values and groups must be aligned")
    light = values[groups == 0]
    dark = values[groups == 1]
    if light.size == 0 or dark.size == 0:
        raise ValueError("both tone strata are required")
    light_mean = float(np.mean(light))
    dark_mean = float(np.mean(dark))
    return {
        "light": light_mean,
        "dark": dark_mean,
        "gap": abs(light_mean - dark_mean),
        "worst": max(light_mean, dark_mean),
    }


def gap_statistics(
    values: NDArray[np.float64], groups: NDArray[np.int64], draws: int = 2000, seed: int = 0
) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    groups = np.asarray(groups, dtype=np.int64).reshape(-1)
    light = values[groups == 0]
    dark = values[groups == 1]
    if light.size == 0 or dark.size == 0:
        raise ValueError("both tone strata are required")
    observed = float(np.mean(light) - np.mean(dark))
    lower, upper = two_sample_difference_interval(light, dark, draws=draws, seed=seed)
    return {
        "light": float(np.mean(light)),
        "dark": float(np.mean(dark)),
        "difference": observed,
        "gap": abs(observed),
        "ci_low": lower,
        "ci_high": upper,
    }


def reduction_fraction(before: float, after: float) -> float:
    if before == 0.0:
        return 0.0
    return (before - after) / before
