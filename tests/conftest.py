"""Shared pytest objects.

The suite runs against the experiment configuration that exists to make the tests quick. Nothing
here assembles a cohort: this release distributes none and generates none, so every object below
is a configuration. The reader's contract is exercised from a table literal declared inside
``test_table.py``, which is parser input rather than a dataset.
"""

from __future__ import annotations

import pytest

from pasiformer.shared.config import ExperimentConfig, experiment_from_mapping


@pytest.fixture()
def tiny_config() -> ExperimentConfig:
    return experiment_from_mapping(
        {
            "name": "test",
            "variant": "pasiformer",
            "encoder": {
                "name": "dinov3_vit_s16",
                "image_size": 64,
                "patch_size": 16,
                "embed_dim": 384,
                "lora_rank": 4,
                "lora_alpha": 8.0,
                "frozen": True,
            },
            "heads": {"embed_dim": 32, "decoder_dim": 32, "grades": 5},
            "loss": {"session": 1.0},
            "train": {
                "epochs": 2,
                "batch_sessions": 1,
                "grad_accum": 1,
                "lr": 1e-3,
                "adapter_lr": 2e-3,
                "precision": "fp32",
                "seed": 1,
            },
            "calibration": {"alpha": 0.10, "tolerance": 5.0, "bins": 5},
        }
    )
