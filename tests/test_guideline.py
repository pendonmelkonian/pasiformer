"""Guideline algebra tests."""

from __future__ import annotations

import torch

from pasiformer.pasi.aggregate import aggregate_session, maximum_score, reference_score
from pasiformer.pasi.area import band_for_fraction, band_from_fraction, hard_band
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS, Region, observed_weight_tensor


def test_weights_match_the_four_regions() -> None:
    assert GUIDELINE_WEIGHTS == (0.10, 0.30, 0.20, 0.40, 0.0)
    assert abs(float(observed_weight_tensor().sum()) - 1.0) < 1e-9


def test_band_mapping_is_ceiling_of_six_times_fraction() -> None:
    assert band_for_fraction(0.0) == 0
    assert band_for_fraction(1.0 / 6.0) == 1
    assert band_for_fraction(0.5) == 3
    assert band_for_fraction(1.0) == 6


def test_straight_through_band_matches_hard_band_and_passes_gradient() -> None:
    fraction = torch.tensor([0.0, 0.2, 0.5, 1.0], requires_grad=True)
    result = band_from_fraction(fraction)
    assert torch.equal(result.detach(), hard_band(fraction))
    result.sum().backward()
    assert fraction.grad is not None
    assert torch.allclose(fraction.grad, torch.full((4,), 6.0))


def test_aggregator_zeroes_unknown_and_missing_regions() -> None:
    band = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 2.0]])
    grades = torch.ones(2, 3, 3)
    regions = torch.tensor([[0, 1, 4], [2, 3, 4]])
    observed = torch.tensor([[True, True, False], [True, True, False]])
    result = aggregate_session(band, grades, regions, observed)
    expected = torch.tensor([0.1 * 1 * 3 + 0.3 * 2 * 3, 0.2 * 4 * 3 + 0.4 * 1 * 3])
    assert torch.allclose(result.score, expected)
    assert bool(result.partial.all())


def test_reference_score_skips_unknown_region() -> None:
    score = reference_score([2, 3], [(1, 1, 1), (2, 2, 2)], [Region.HEAD, Region.UNKNOWN])
    assert abs(score - 0.1 * 2 * 3) < 1e-9


def test_maximum_score() -> None:
    assert abs(maximum_score() - 72.0) < 1e-9
