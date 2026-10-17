"""Percentile bootstrap intervals for session-level statistics, Sec. 2.8-2.9."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray


def percentile_interval(
    values: NDArray[np.float64],
    statistic: Callable[[NDArray[np.float64]], float],
    level: float = 0.95,
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("bootstrap needs at least one value")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    generator = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        sample = values[generator.integers(0, values.size, values.size)]
        estimates[index] = statistic(sample)
    alpha = (1.0 - level) / 2.0
    lower = float(np.quantile(estimates, alpha))
    upper = float(np.quantile(estimates, 1.0 - alpha))
    return lower, upper


def mean_interval(
    values: NDArray[np.float64], level: float = 0.95, draws: int = 2000, seed: int = 0
) -> tuple[float, float]:
    return percentile_interval(values, lambda sample: float(np.mean(sample)), level, draws, seed)


def paired_mean_difference_interval(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    level: float = 0.95,
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.shape != right.shape:
        raise ValueError("paired arrays must be aligned")
    difference = left - right
    return mean_interval(difference, level, draws, seed)


def two_sample_difference_interval(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    level: float = 0.95,
    draws: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.size == 0 or right.size == 0:
        raise ValueError("both samples are required")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    generator = np.random.default_rng(seed)
    estimates = np.empty(draws, dtype=np.float64)
    for index in range(draws):
        left_sample = left[generator.integers(0, left.size, left.size)]
        right_sample = right[generator.integers(0, right.size, right.size)]
        estimates[index] = float(np.mean(left_sample) - np.mean(right_sample))
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1.0 - alpha))
