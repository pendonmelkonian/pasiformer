"""Configuration loading and overrides."""

from __future__ import annotations

import pytest

from pasiformer.shared.config import (
    apply_overrides,
    experiment_from_mapping,
    experiment_to_mapping,
    load_experiment,
)


def test_main_configuration_matches_paper_values() -> None:
    config = load_experiment("configs/experiment/main.yaml")
    assert config.encoder.image_size == 1024
    assert config.encoder.patch_size == 16
    assert config.guideline.weights == (0.10, 0.30, 0.20, 0.40)
    assert (
        config.loss.ordinal,
        config.loss.region,
        config.loss.area,
        config.loss.group_dro,
        config.loss.adversarial,
    ) == (1.0, 0.4, 0.3, 0.25, 0.1)
    assert config.train.effective_batch == 32
    assert config.train.seeds == (0, 1, 2, 3, 4)
    assert config.calibration.alpha == 0.10
    assert config.calibration.tolerance == 5.0


def test_override_changes_one_field() -> None:
    config = load_experiment("configs/experiment/main.yaml")
    changed = apply_overrides(config, ["train.epochs=3", "encoder.lora_rank=2"])
    assert changed.train.epochs == 3
    assert changed.encoder.lora_rank == 2
    assert changed.loss.ordinal == 1.0


def test_invalid_precision_is_rejected() -> None:
    with pytest.raises(ValueError):
        experiment_from_mapping({"train": {"precision": "fp8"}})


def test_mapping_round_trip() -> None:
    config = load_experiment("configs/experiment/_smoke.yaml")
    rebuilt = experiment_from_mapping(experiment_to_mapping(config))
    assert rebuilt == config


def test_ablation_variants_match_file_names() -> None:
    from pathlib import Path

    for path in sorted(Path("configs/experiment").glob("ablation_*.yaml")):
        assert load_experiment(path).variant == path.stem
