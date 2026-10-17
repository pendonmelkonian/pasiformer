"""Mixed precision helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler


def build_scaler(precision: str, device: torch.device) -> GradScaler:
    enabled = precision == "fp16" and device.type == "cuda"
    return GradScaler(device.type if device.type == "cuda" else "cpu", enabled=enabled)


@contextmanager
def precision_context(precision: str, device: torch.device) -> Iterator[None]:
    enabled = precision in {"fp16", "bf16"} and device.type == "cuda"
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    with autocast(device_type=device.type, dtype=dtype, enabled=enabled):
        yield
