"""Encoder and adapter tests."""

from __future__ import annotations

import torch

from pasiformer.encoder.factory import (
    build_encoder,
    count_parameters,
    load_pretrained,
    supports_adapters,
)
from pasiformer.encoder.lora import LoRALinear, lora_parameters
from pasiformer.encoder.vit import build_vit
from pasiformer.shared.config import experiment_from_mapping


def test_vit_forward_returns_pyramid() -> None:
    model = build_vit("vit_s", image_size=64)
    output = model(torch.randn(1, 3, 64, 64))
    assert output.tokens.shape == (1, 21, 384)
    assert len(output.pyramid) == 4
    assert output.pyramid[0].shape == (1, 384, 4, 4)


def test_lora_injection_freezes_base() -> None:
    model = build_vit("vit_s", image_size=64)
    replaced = model.attach_adapters(4, 8.0)
    assert replaced == 12
    base = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.endswith(("down", "up"))
    ]
    assert all(parameter.requires_grad is False for parameter in base)
    adapted = lora_parameters(model)
    assert len(adapted) == 24
    assert all(parameter.requires_grad for parameter in adapted)


def test_lora_linear_matches_zero_initialised_update() -> None:
    base = torch.nn.Linear(8, 4)
    layer = LoRALinear(base, rank=2, alpha=4.0)
    inputs = torch.randn(3, 8)
    assert torch.allclose(layer(inputs), base(inputs))
    layer.up.data.normal_()
    assert not torch.allclose(layer(inputs), base(inputs))


def test_encoder_factory_covers_comparators() -> None:
    for name in (
        "dinov3_vit_s16",
        "swin_tiny",
        "resnet_small",
        "unet_small",
        "segformer_small",
        "gated_unet_small",
    ):
        config = experiment_from_mapping(
            {"encoder": {"name": name, "image_size": 64, "patch_size": 16}}
        )
        encoder = build_encoder(config.encoder)
        output = encoder(torch.randn(1, 3, 64, 64))
        assert len(output.pyramid) == 4
        assert output.tokens.ndim == 3
        assert count_parameters(encoder) > 0


def test_adapter_support_is_explicit() -> None:
    config = experiment_from_mapping({"encoder": {"name": "unet_small", "image_size": 64}})
    assert not supports_adapters(build_encoder(config.encoder))


def test_weight_loading_round_trip(tmp_path) -> None:
    model = build_vit("vit_s", image_size=64)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    clone = build_vit("vit_s", image_size=64)
    report = load_pretrained(clone, path)
    assert report.loaded
    assert not report.missing
    assert not report.unexpected


def test_parameter_count_is_positive() -> None:
    assert count_parameters(build_vit("vit_s", image_size=64)) > 1_000_000
