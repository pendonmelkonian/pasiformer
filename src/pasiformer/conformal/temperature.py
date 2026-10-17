"""Temperature scaling and the isotonic comparison, Sec. 2.6 and Table A2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray


def _as_probabilities(values: NDArray[np.float64]) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("probabilities must be [samples, classes]")
    total = array.sum(axis=1, keepdims=True)
    if np.any(total <= 0.0):
        raise ValueError("probability rows must be positive")
    return cast(NDArray[np.float64], array / total)


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return cast(NDArray[np.float64], exponent / exponent.sum(axis=1, keepdims=True))


def apply_temperature(
    probabilities: NDArray[np.float64], temperature: float
) -> NDArray[np.float64]:
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    values = _as_probabilities(probabilities)
    return _softmax(np.log(np.clip(values, 1e-12, 1.0)) / temperature)


def nll(probabilities: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    values = _as_probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    selected = values[np.arange(labels.size), labels].clip(1e-12, 1.0)
    return float(-np.mean(np.log(selected)))


@dataclass(frozen=True)
class TemperatureFit:
    temperature: float
    objective: float
    degenerate: bool


def fit_temperature(
    probabilities: NDArray[np.float64],
    labels: NDArray[np.int64],
    lower: float = 0.5,
    upper: float = 5.0,
    step: float = 0.01,
) -> TemperatureFit:
    values = _as_probabilities(probabilities)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if lower <= 0.0 or upper <= lower or step <= 0.0:
        raise ValueError("temperature grid must be positive and increasing")
    grid = np.arange(lower, upper + step / 2.0, step, dtype=np.float64)
    objectives = np.array([nll(apply_temperature(values, value), labels) for value in grid])
    best = int(np.argmin(objectives))
    degenerate = float(np.max(objectives) - np.min(objectives)) < 1e-8
    return TemperatureFit(
        temperature=float(grid[best]),
        objective=float(objectives[best]),
        degenerate=degenerate,
    )


def isotonic_regression(
    values: NDArray[np.float64], weights: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("isotonic regression needs values")
    weight = (
        np.ones_like(values)
        if weights is None
        else np.asarray(weights, dtype=np.float64).reshape(-1)
    )
    if weight.shape != values.shape or np.any(weight < 0.0):
        raise ValueError("weights must be aligned and non-negative")
    blocks: list[list[float]] = []
    for value, item_weight in zip(values, weight, strict=True):
        blocks.append([float(value), float(item_weight), 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right = blocks.pop()
            left = blocks.pop()
            total_weight = left[1] + right[1]
            merged = (left[0] * left[1] + right[0] * right[1]) / total_weight
            blocks.append([merged, total_weight, left[2] + right[2]])
    result: list[float] = []
    for level, _, count in blocks:
        result.extend([level] * int(count))
    return np.asarray(result, dtype=np.float64)
