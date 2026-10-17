"""Encoder construction for the proposed model and the comparison ladder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from pasiformer.encoder.cnn import ResNet152, UNetEncoder
from pasiformer.encoder.segformer import SegFormerEncoder
from pasiformer.encoder.ssm import GatedStateSpaceUNet
from pasiformer.encoder.swin import SwinEncoder
from pasiformer.encoder.vit import VisionTransformer, build_vit, parameter_count
from pasiformer.shared.config import EncoderConfig


@dataclass(frozen=True)
class WeightReport:
    loaded: bool
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]


def build_encoder(config: EncoderConfig) -> nn.Module:
    name = config.name
    image_size = config.image_size
    patch = config.patch_size
    if name in {"dinov3_vit_s16", "dinov3_vit_b16", "dinov3_vit_l16", "dinov3_vit_h16"}:
        variant = {
            "dinov3_vit_s16": "vit_s",
            "dinov3_vit_b16": "vit_b",
            "dinov3_vit_l16": "vit_l",
            "dinov3_vit_h16": "vit_h",
        }[name]
        return build_vit(
            variant, image_size=image_size, patch_size=patch, drop_path=config.drop_path
        )
    if name in {"panderm_l", "medsam_l"}:
        return VisionTransformer(
            image_size=image_size,
            patch_size=patch,
            dim=1024,
            depth=24,
            heads=16,
            drop_path=config.drop_path,
        )
    if name == "swin_b":
        return SwinEncoder(
            dim=128, depths=(2, 2, 18, 2), heads=(4, 8, 16, 32), window=7, patch_size=4
        )
    if name == "swin_tiny":
        return SwinEncoder(dim=32, depths=(1, 1, 2, 1), heads=(2, 2, 4, 4), window=4, patch_size=4)
    if name == "resnet152":
        return ResNet152(width=64)
    if name == "resnet_small":
        return ResNet152(width=16)
    if name == "unet":
        return UNetEncoder(width=64)
    if name == "unet_small":
        return UNetEncoder(width=8)
    if name == "segformer_b5":
        return SegFormerEncoder()
    if name == "segformer_small":
        return SegFormerEncoder(
            dims=(16, 32, 64, 96),
            heads=(1, 2, 4, 8),
            depths=(1, 1, 1, 1),
            sr_ratios=(4, 2, 1, 1),
        )
    if name == "gated_unet":
        return GatedStateSpaceUNet(width=48)
    if name == "gated_unet_small":
        return GatedStateSpaceUNet(width=8)
    raise ValueError(f"unknown encoder: {name}")


def supports_adapters(module: nn.Module) -> bool:
    return isinstance(module, VisionTransformer)


def load_pretrained(module: nn.Module, path: str | Path | None) -> WeightReport:
    if path is None:
        return WeightReport(loaded=False, missing=(), unexpected=())
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"weight file not found: {source.name}")
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, dict):
        raise TypeError("weight file must hold a state dictionary")
    state = {str(key).removeprefix("encoder."): value for key, value in payload.items()}
    missing, unexpected = module.load_state_dict(state, strict=False)
    return WeightReport(
        loaded=True,
        missing=tuple(sorted(missing)),
        unexpected=tuple(sorted(unexpected)),
    )


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(
            parameter.numel() for parameter in module.parameters() if parameter.requires_grad
        )
    return parameter_count(module)
