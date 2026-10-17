"""Conformal, temperature and calibration layers."""

from __future__ import annotations

import numpy as np
import pytest

from pasiformer.conformal.selective import SelectiveRule, risk_coverage_curve
from pasiformer.conformal.split import SplitConformal, conformal_quantile, residual_scores
from pasiformer.conformal.temperature import (
    apply_temperature,
    fit_temperature,
    isotonic_regression,
    nll,
)


def test_conformal_quantile_uses_finite_sample_rank() -> None:
    residuals = np.arange(1, 11, dtype=np.float64)
    value = conformal_quantile(residuals, 0.10)
    assert value == 10.0


def test_conformal_interval_width_and_abstention() -> None:
    residuals = np.full(100, 2.0)
    conformal = SplitConformal.calibrate(residuals, alpha=0.10, tolerance=5.0)
    interval = conformal.interval(np.array([10.0, 20.0]))
    assert np.allclose(interval.width, 4.0)
    assert not interval.abstain.any()


def test_conformal_coverage_on_exchangeable_data() -> None:
    generator = np.random.default_rng(11)
    calibration = 10.0 + generator.uniform(0.0, 1.0, 2000)
    testing = 10.0 + generator.uniform(0.0, 1.0, 2000)
    conformal = SplitConformal.calibrate(
        residual_scores(calibration, np.full(2000, 10.0)), 0.10, 5.0
    )
    interval = conformal.interval(np.full(2000, 10.0))
    covered = np.mean((testing >= interval.lower) & (testing <= interval.upper))
    assert abs(float(covered) - 0.90) < 0.03


def test_residual_scores_are_absolute() -> None:
    assert residual_scores(np.array([1.0, 2.0]), np.array([2.0, 2.0])).tolist() == [1.0, 0.0]


def test_temperature_fit_reduces_nll() -> None:
    generator = np.random.default_rng(2)
    labels = generator.integers(0, 2, 400)
    logits = np.where(labels[:, None] == 0, np.array([[4.0, -4.0]]), np.array([[-4.0, 4.0]]))
    flip = generator.uniform(size=400) < 0.1
    labels = np.where(flip, 1 - labels, labels)
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    before = nll(probabilities, labels)
    fit = fit_temperature(probabilities, labels)
    after = nll(apply_temperature(probabilities, fit.temperature), labels)
    assert after < before
    assert fit.temperature > 0.0


def test_temperature_rejects_non_positive() -> None:
    with pytest.raises(ValueError):
        apply_temperature(np.array([[0.5, 0.5]]), 0.0)


def test_isotonic_regression_is_monotone() -> None:
    values = np.array([3.0, 1.0, 2.0, 4.0])
    fitted = isotonic_regression(values)
    assert fitted.shape == values.shape
    assert np.all(fitted[1:] >= fitted[:-1])


def test_selective_rule_retains_ninety_percent() -> None:
    widths = np.arange(100, dtype=np.float64)
    rule = SelectiveRule.calibrate(widths, alpha=0.10)
    keep = rule.retain(widths)
    assert 0.88 <= keep.mean() <= 0.92


def test_risk_coverage_curve_is_monotone_in_coverage() -> None:
    coverage, risk = risk_coverage_curve(
        np.arange(10, dtype=np.float64), np.arange(10, dtype=np.float64)
    )
    assert coverage[0] == 0.1
    assert coverage[-1] == 1.0
    assert np.all(np.diff(coverage) > 0)
    assert np.all(np.diff(risk) > 0)
