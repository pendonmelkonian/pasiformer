"""Region model variants and gradient routing."""

from __future__ import annotations

import torch

from pasiformer.heads.model import (
    PASIFormerModel,
    SessionRegressor,
    aggregate_region_scores,
    flags_for_variant,
)
from pasiformer.objectives.total import PASIObjective
from pasiformer.shared.config import ExperimentConfig, experiment_from_mapping
from pasiformer.train.loop import Trainer


def _model(config: ExperimentConfig, variant: str = "pasiformer") -> PASIFormerModel:
    return PASIFormerModel(config, flags_for_variant(variant))


def test_forward_shapes(tiny_config: ExperimentConfig) -> None:
    model = _model(tiny_config)
    output = model(torch.randn(2, 3, 64, 64))
    assert output.mask_logits is not None
    assert output.mask_logits.shape == (2, 1, 64, 64)
    assert output.grade_probs.shape == (2, 3, 5)
    assert output.region_logits.shape == (2, 5)
    assert output.score.shape == (2,)


def test_nominal_variant_uses_five_way_logits(tiny_config: ExperimentConfig) -> None:
    model = _model(tiny_config, "ablation_nominal_heads")
    output = model(torch.randn(1, 3, 64, 64))
    assert output.sign_logits.shape == (1, 3, 5)


def test_private_severity_has_three_tokens(tiny_config: ExperimentConfig) -> None:
    model = _model(tiny_config, "ablation_private_severity")
    assert model.sign_tokens is not None
    assert len(model.sign_tokens) == 3


def test_regressed_area_has_no_mask(tiny_config: ExperimentConfig) -> None:
    model = _model(tiny_config, "ablation_regressed_area")
    output = model(torch.randn(1, 3, 64, 64))
    assert output.mask_logits is None
    assert output.rho.shape == (1,)


def test_uniform_aggregator_differs_from_region_aware(tiny_config: ExperimentConfig) -> None:
    torch.manual_seed(0)
    aware = _model(tiny_config, "pasiformer")
    torch.manual_seed(0)
    uniform = _model(tiny_config, "ablation_uniform_region_weights")
    image = torch.randn(1, 3, 64, 64)
    assert not torch.allclose(aware(image).score, uniform(image).score)


def test_mask_gradient_reaches_heads(tiny_config: ExperimentConfig) -> None:
    model = _model(tiny_config)
    objective = PASIObjective(tiny_config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, tiny_config, torch.device("cpu"), objective)
    from pasiformer.audit.checks import tensor_batch

    loss, _ = trainer._loss(tensor_batch(seed=1, batch=1, slots=2))
    loss.backward()
    assert model.decoder is not None
    assert model.decoder.head.weight.grad is not None
    assert model.signs.heads[0].projection.weight.grad is not None
    assert model.region.projection.weight.grad is not None
    assert model.encoder.patch.projection.weight.grad is None


def test_session_regressor_shapes(tiny_config: ExperimentConfig) -> None:
    config = experiment_from_mapping(
        {
            "name": "one_step",
            "variant": "one_step",
            "encoder": {"name": "unet_small", "image_size": 64, "frozen": False},
            "heads": {"embed_dim": 16},
            "train": {"precision": "fp32"},
        }
    )
    model = SessionRegressor(config)
    score = model(torch.randn(2, 3, 3, 64, 64), torch.ones(2, 3, dtype=torch.bool))
    assert score.shape == (2,)
    assert bool((score >= 0).all())


def test_region_score_aggregation() -> None:
    scores = torch.tensor([[1.0, 2.0, 0.0, 0.0]])
    observed = torch.tensor([[True, True, False, False]])
    total, partial = aggregate_region_scores(scores, observed)
    assert float(total) == 3.0
    assert bool(partial)
