"""Optimizer groups that separate adapters from new heads."""

from __future__ import annotations

import torch
from torch import nn

from pasiformer.shared.config import TrainConfig


def adapter_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.endswith(("down", "up"))
    ]


def head_parameters(
    model: nn.Module, extra: list[nn.Parameter] | None = None
) -> list[nn.Parameter]:
    selected: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(("down", "up")):
            continue
        selected.append(parameter)
    if extra is not None:
        selected.extend(extra)
    return selected


def build_optimizer(
    model: nn.Module, config: TrainConfig, extra: list[nn.Parameter] | None = None
) -> torch.optim.Optimizer:
    adapters = adapter_parameters(model)
    heads = head_parameters(model, extra)
    groups: list[dict[str, object]] = []
    if adapters:
        groups.append({"params": adapters, "lr": config.adapter_lr, "weight_decay": 0.0})
    if heads:
        groups.append({"params": heads, "lr": config.lr, "weight_decay": config.weight_decay})
    if not groups:
        raise ValueError("no trainable parameters")
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
