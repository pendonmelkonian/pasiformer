"""Probability calibration metrics, Sec. 2.9 and Table A2."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray


def _normalise(probabilities: NDArray[np.float64]) -> NDArray[np.float64]:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("probabilities must be [samples, classes]")
    total = values.sum(axis=1, keepdims=True)
    if np.any(total <= 0.0):
        raise ValueError("probability rows must be positive")
    return cast(NDArray[np.float64], values / total)


def negative_log_likelihood(probabilities: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    values = _normalise(probabilities)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape[0] != labels.shape[0]:
        raise ValueError("probabilities and labels must be aligned")
    selected = values[np.arange(labels.shape[0]), labels].clip(1e-12, 1.0)
    return float(-np.mean(np.log(selected)))


def brier_score(probabilities: NDArray[np.float64], labels: NDArray[np.int64]) -> float:
    values = _normalise(probabilities)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    one_hot = np.zeros_like(values)
    one_hot[np.arange(labels.shape[0]), labels] = 1.0
    return float(np.mean(np.sum((values - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64], bins: int = 15
) -> float:
    values = _normalise(probabilities)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    confidence = values.max(axis=1)
    prediction = values.argmax(axis=1)
    correctness = (prediction == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        if bool(mask.any()):
            error += float(mask.mean()) * abs(
                float(correctness[mask].mean()) - float(confidence[mask].mean())
            )
    return error


def calibration_report(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64], bins: int = 15
) -> dict[str, float]:
    return {
        "ece": expected_calibration_error(probabilities, labels, bins),
        "nll": negative_log_likelihood(probabilities, labels),
        "brier": brier_score(probabilities, labels),
    }
