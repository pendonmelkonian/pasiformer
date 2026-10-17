"""Post-hoc temperature fitting for the sign distributions, Sec. 2.6."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from pasiformer.conformal.temperature import TemperatureFit, apply_temperature, fit_temperature
from pasiformer.eval.predict import SessionPrediction


def _stacked(
    probabilities: NDArray[np.float64], labels: NDArray[np.int64], observed: NDArray[np.bool_]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    rows = []
    targets = []
    for index in range(probabilities.shape[1]):
        rows.append(probabilities[observed, index, :])
        targets.append(labels[observed, index])
    return np.concatenate(rows, axis=0), np.concatenate(targets, axis=0)


def fit_sign_temperature(prediction: SessionPrediction) -> TemperatureFit:
    probabilities, labels = _stacked(
        prediction.grade_probabilities, prediction.reference_grades, prediction.observed
    )
    return fit_temperature(probabilities, labels)


def apply_sign_temperature(prediction: SessionPrediction, temperature: float) -> SessionPrediction:
    transformed = prediction.grade_probabilities.copy()
    for index in range(transformed.shape[1]):
        rows = transformed[prediction.observed, index, :]
        transformed[prediction.observed, index, :] = apply_temperature(rows, temperature)
    labels = np.argmax(transformed, axis=-1).astype(np.int64)
    labels[~prediction.observed] = 0
    return replace(prediction, grade_probabilities=transformed, predicted_labels=labels)
