"""End-to-end smoke loop on the unit-test configuration."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from pasiformer.audit.checks import tensor_batch
from pasiformer.heads.model import PASIFormerModel, flags_for_variant
from pasiformer.objectives.total import PASIObjective
from pasiformer.shared.config import load_experiment
from pasiformer.train.checkpoint import load_checkpoint, save_checkpoint
from pasiformer.train.loop import Trainer


def test_smoke_configuration_is_small() -> None:
    config = load_experiment("configs/experiment/_smoke.yaml")
    assert config.encoder.image_size == 64
    assert config.train.epochs == 2
    assert config.train.batch_sessions == 1


def test_two_step_loop_reduces_the_objective() -> None:
    config = load_experiment("configs/experiment/_smoke.yaml")
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    batch = tensor_batch(seed=0, batch=1, slots=2)
    loader = DataLoader([batch], batch_size=None, collate_fn=lambda item: item)
    first = trainer.train_epoch(loader, 0)
    for epoch in range(1, 4):
        last = trainer.train_epoch(loader, epoch)
    assert last < first


def test_parameter_update_is_persisted() -> None:
    config = load_experiment("configs/experiment/_smoke.yaml")
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    batch = tensor_batch(seed=2, batch=1, slots=2)
    loader = DataLoader([batch], batch_size=None, collate_fn=lambda item: item)
    trainer.train_epoch(loader, 0)
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.pt"
        save_checkpoint(
            path, model, trainer.optimizer, None, objective, 0, config.train.seed, {}, []
        )
        clone = PASIFormerModel(config, flags_for_variant("pasiformer"))
        load_checkpoint(path, clone)
        assert torch.equal(clone.region.projection.weight, model.region.projection.weight)
