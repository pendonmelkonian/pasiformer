"""Atomic checkpoints that carry the run seed and configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler


@dataclass(frozen=True)
class CheckpointState:
    epoch: int
    seed: int
    config: Mapping[str, Any]
    dro_weights: list[float]


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: LRScheduler | None,
    objective: nn.Module | None,
    epoch: int,
    seed: int,
    config: Mapping[str, Any],
    dro_weights: list[float],
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "objective": None if objective is None else objective.state_dict(),
        "epoch": epoch,
        "seed": seed,
        "config": dict(config),
        "dro_weights": list(dro_weights),
    }
    temporary = target.with_name(target.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, target)
    return target


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    objective: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> CheckpointState:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"checkpoint not found: {source.name}")
    payload = torch.load(source, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must hold a mapping")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if objective is not None and payload.get("objective") is not None:
        objective.load_state_dict(payload["objective"])
    return CheckpointState(
        epoch=int(payload.get("epoch", 0)),
        seed=int(payload.get("seed", 0)),
        config=payload.get("config", {}),
        dro_weights=[float(value) for value in payload.get("dro_weights", [])],
    )
