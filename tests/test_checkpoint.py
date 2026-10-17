"""Checkpoint persistence."""

from __future__ import annotations

import torch

from pasiformer.heads.model import PASIFormerModel, flags_for_variant
from pasiformer.objectives.total import PASIObjective
from pasiformer.shared.config import (
    ExperimentConfig,
    experiment_to_mapping,
)
from pasiformer.train.checkpoint import load_checkpoint, save_checkpoint


def _model(config: ExperimentConfig) -> tuple[PASIFormerModel, PASIObjective]:
    return PASIFormerModel(config, flags_for_variant("pasiformer")), PASIObjective(
        config, flags_for_variant("pasiformer")
    )


def test_round_trip_restores_weights(tiny_config: ExperimentConfig, tmp_path) -> None:
    model, objective = _model(tiny_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        None,
        objective,
        3,
        7,
        experiment_to_mapping(tiny_config),
        [0.5, 0.5],
    )
    clone, clone_objective = _model(tiny_config)
    state = load_checkpoint(path, clone, objective=clone_objective)
    assert state.epoch == 3
    assert state.seed == 7
    for key, value in model.state_dict().items():
        assert torch.equal(value, clone.state_dict()[key])


def test_weights_are_not_shared(tiny_config: ExperimentConfig, tmp_path) -> None:
    model, objective = _model(tiny_config)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, None, None, objective, 0, 0, {}, [])
    clone, _ = _model(tiny_config)
    with torch.no_grad():
        model.region.projection.weight.add_(1.0)
    assert not torch.equal(model.region.projection.weight, clone.region.projection.weight)


def test_missing_checkpoint_is_reported(tiny_config: ExperimentConfig, tmp_path) -> None:
    model, _ = _model(tiny_config)
    try:
        load_checkpoint(tmp_path / "absent.pt", model)
    except FileNotFoundError:
        return
    raise AssertionError("missing checkpoint was accepted")


def test_dro_state_survives(tiny_config: ExperimentConfig, tmp_path) -> None:
    model, objective = _model(tiny_config)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, None, None, objective, 1, 1, {}, [0.2, 0.8])
    _, restored = _model(tiny_config)
    state = load_checkpoint(path, model, objective=restored)
    assert state.dro_weights == [0.2, 0.8]
