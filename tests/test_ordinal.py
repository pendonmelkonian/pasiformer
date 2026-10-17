"""Ordinal head algebra and losses."""

from __future__ import annotations

import torch

from pasiformer.heads.ordinal import (
    NominalHead,
    OrdinalHead,
    SignBank,
    nominal_loss,
    ordinal_loss,
    ordinal_targets,
)


def test_thresholds_are_strictly_increasing() -> None:
    head = OrdinalHead(8)
    thresholds = head.thresholds()
    assert torch.all(thresholds[1:] > thresholds[:-1])


def test_probabilities_sum_to_one() -> None:
    head = OrdinalHead(8)
    probabilities = head.probabilities(torch.randn(5, 8))
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(5), atol=1e-6)
    assert bool((probabilities >= 0).all())


def test_expectation_is_sum_of_survival() -> None:
    head = OrdinalHead(8)
    embedding = torch.randn(6, 8)
    assert torch.allclose(
        head.expectation(embedding), head.survival(embedding).sum(dim=1), atol=1e-6
    )


def test_raising_a_threshold_lowers_the_expected_grade() -> None:
    head = OrdinalHead(8)
    embedding = torch.randn(4, 8)
    before = head.expectation(embedding)
    with torch.no_grad():
        head.raw[0] += 2.0
    after = head.expectation(embedding)
    assert bool((after < before).all())


def test_ordinal_targets_are_cumulative() -> None:
    targets = ordinal_targets(torch.tensor([0, 2, 4]), 4)
    assert targets.tolist() == [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ]


def test_ordinal_loss_is_zero_for_perfect_survival() -> None:
    grades = torch.tensor([0, 4])
    survival = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    logits = torch.logit(survival.clamp(1e-4, 1 - 1e-4))
    value = ordinal_loss(logits, grades, torch.ones(2, dtype=torch.bool))
    assert float(value) < 1e-3


def test_nominal_head_is_normalised() -> None:
    head = NominalHead(8)
    probabilities = head.probabilities(torch.randn(3, 8))
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(3), atol=1e-6)


def test_nominal_loss_is_finite() -> None:
    head = NominalHead(8)
    logits = head.logits(torch.randn(3, 8))
    value = nominal_loss(logits, torch.tensor([0, 2, 4]), torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(value)


def test_sign_bank_shapes() -> None:
    bank = SignBank(8, signs=3, grades=5, ordinal=True)
    embedding = torch.randn(2, 8)
    assert bank.probabilities(embedding).shape == (2, 3, 5)
    assert bank.expectation(embedding).shape == (2, 3)
    assert bank.survival(embedding).shape == (2, 3, 4)
