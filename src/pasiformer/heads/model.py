"""Region-level multi-task model and aggregation, Sec. 2.3-2.5."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pasiformer.encoder.factory import build_encoder
from pasiformer.encoder.vit import EncoderOutput, VisionTransformer, parameter_count
from pasiformer.heads.decoder import MaskDecoder
from pasiformer.heads.ordinal import OrdinalHead, SignBank
from pasiformer.heads.region import RegionHead
from pasiformer.heads.severity import SeverityToken
from pasiformer.pasi.area import band_from_fraction
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS
from pasiformer.shared.config import ExperimentConfig


@dataclass(frozen=True)
class ModelFlags:
    ordinal: bool = True
    shared_severity: bool = True
    aggregator: str = "region_aware"
    use_mask: bool = True
    area_mode: str = "mask"
    tone_adversarial: bool = True
    group_dro: bool = True
    one_step: bool = False


@dataclass(frozen=True)
class RegionPrediction:
    mask_logits: Tensor | None
    rho: Tensor
    band: Tensor
    grade_probs: Tensor
    grade_expect: Tensor
    survival: Tensor
    sign_logits: Tensor
    region_logits: Tensor
    embedding: Tensor
    score: Tensor
    weight: Tensor


class MLPAggregator(nn.Module):
    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.network: nn.Sequential = nn.Sequential(
            nn.Linear(1 + 3 + 5, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, band: Tensor, grades: Tensor, region_probs: Tensor) -> Tensor:
        features = torch.cat((band.unsqueeze(1), grades, region_probs), dim=1)
        return F.softplus(self.network(features)).squeeze(1)


class PASIFormerModel(nn.Module):
    encoder: nn.Module
    decoder: MaskDecoder | None
    severity: SeverityToken
    sign_tokens: nn.ModuleList | None
    signs: SignBank
    region: RegionHead
    area: nn.Linear | None
    aggregator: MLPAggregator | None
    weight_table: Tensor
    uniform_table: Tensor

    def __init__(self, config: ExperimentConfig, flags: ModelFlags) -> None:
        super().__init__()
        self.flags = flags
        self.config = config
        self.encoder = build_encoder(config.encoder)
        if config.encoder.frozen:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            if not isinstance(self.encoder, VisionTransformer):
                raise TypeError("adapters require a vision transformer")
            self.encoder.attach_adapters(config.encoder.lora_rank, config.encoder.lora_alpha)
        self.grid = config.encoder.image_size // config.encoder.patch_size
        encoder_dim = int(
            getattr(
                self.encoder,
                "embed_dim",
                getattr(self.encoder, "out_channels", config.encoder.embed_dim),
            )
        )
        encoder_channels = getattr(self.encoder, "pyramid_channels", encoder_dim)
        if flags.use_mask:
            self.decoder = MaskDecoder(
                channels=encoder_channels,
                grid=self.grid,
                image_size=config.encoder.image_size,
                steps=config.heads.decoder_steps,
                base_dim=config.heads.decoder_dim,
            )
        else:
            self.decoder = None
        self.severity = SeverityToken(encoder_dim, config.heads.embed_dim)
        self.sign_tokens = (
            None
            if flags.shared_severity
            else nn.ModuleList(
                [
                    SeverityToken(encoder_dim, config.heads.embed_dim)
                    for _ in range(config.heads.signs)
                ]
            )
        )
        self.signs = SignBank(
            config.heads.embed_dim,
            signs=config.heads.signs,
            grades=config.heads.grades,
            ordinal=flags.ordinal,
        )
        self.region = RegionHead(config.heads.embed_dim, config.heads.region_classes)
        self.area = nn.Linear(config.heads.embed_dim, 1) if flags.area_mode == "regress" else None
        self.aggregator = MLPAggregator() if flags.aggregator == "mlp" else None
        self.register_buffer("weight_table", torch.tensor(GUIDELINE_WEIGHTS, dtype=torch.float32))
        self.register_buffer(
            "uniform_table", torch.tensor([0.25, 0.25, 0.25, 0.25, 0.0], dtype=torch.float32)
        )

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def total_parameter_count(self) -> int:
        return parameter_count(self)

    def _sign_outputs(
        self, encoded_tokens: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.sign_tokens is None:
            embedding = self.severity(encoded_tokens)
            logits = self.signs.logits(embedding)
            probabilities = self.signs.probabilities(embedding)
            expectation = self.signs.expectation(embedding)
            survival = self.signs.survival(embedding)
            return embedding, probabilities, expectation, survival, logits
        embeddings = [token(encoded_tokens) for token in self.sign_tokens]
        probabilities = torch.stack(
            [
                head.probabilities(value)
                for head, value in zip(self.signs.head_items(), embeddings, strict=True)
            ],
            dim=1,
        )
        expectation = torch.stack(
            [
                head.expectation(value)
                for head, value in zip(self.signs.head_items(), embeddings, strict=True)
            ],
            dim=1,
        )
        survival = torch.stack(
            [
                cast(OrdinalHead, head).survival(value)
                for head, value in zip(self.signs.head_items(), embeddings, strict=True)
            ],
            dim=1,
        )
        logits = torch.stack(
            [
                head.logits(value)
                for head, value in zip(self.signs.head_items(), embeddings, strict=True)
            ],
            dim=1,
        )
        return (
            torch.stack(embeddings, dim=1).mean(dim=1),
            probabilities,
            expectation,
            survival,
            logits,
        )

    def forward(self, images: Tensor) -> RegionPrediction:
        encoded = self.encoder(images)
        embedding, grade_probs, grade_expect, survival, sign_logits = self._sign_outputs(
            encoded.tokens
        )
        region_logits = self.region(embedding)
        if self.decoder is not None:
            mask_logits = cast(Tensor, self.decoder(encoded.pyramid))
            probability = torch.sigmoid(mask_logits)
            rho = probability.mean(dim=(1, 2, 3))
        else:
            mask_logits = None
            if self.area is not None:
                rho = torch.sigmoid(self.area(embedding).squeeze(1))
            else:
                rho = torch.sigmoid(region_logits[:, :1]).squeeze(1) * 0.0
        band = band_from_fraction(rho, self.config.guideline.max_band)
        probability_region = torch.softmax(region_logits, dim=-1)
        if self.flags.aggregator == "region_aware":
            weight = torch.sum(probability_region * self.weight_table.unsqueeze(0), dim=1)
        elif self.flags.aggregator == "uniform":
            uniform = self.uniform_table.to(device=images.device, dtype=images.dtype)
            weight = torch.sum(probability_region * uniform.unsqueeze(0), dim=1)
        elif self.flags.aggregator == "rule":
            choice = torch.argmax(region_logits, dim=1)
            weight = self.weight_table[choice].to(images.dtype)
        elif self.flags.aggregator == "mlp":
            weight = torch.ones_like(rho)
        else:
            raise ValueError(f"unknown aggregator: {self.flags.aggregator}")
        if self.aggregator is not None:
            score = cast(Tensor, self.aggregator(band, grade_expect, probability_region))
        else:
            score = weight * band * grade_expect.sum(dim=1)
        return RegionPrediction(
            mask_logits=mask_logits,
            rho=rho,
            band=band,
            grade_probs=grade_probs,
            grade_expect=grade_expect,
            survival=survival,
            sign_logits=sign_logits,
            region_logits=region_logits,
            embedding=embedding,
            score=score,
            weight=weight,
        )


class SessionRegressor(nn.Module):
    encoder: nn.Module
    severity: SeverityToken
    head: nn.Sequential

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = build_encoder(config.encoder)
        if config.encoder.frozen:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False
            if not isinstance(self.encoder, VisionTransformer):
                raise TypeError("adapters require a vision transformer")
            self.encoder.attach_adapters(config.encoder.lora_rank, config.encoder.lora_alpha)
        encoder_dim = int(
            getattr(
                self.encoder,
                "embed_dim",
                getattr(self.encoder, "out_channels", config.encoder.embed_dim),
            )
        )
        self.severity = SeverityToken(encoder_dim, config.heads.embed_dim)
        self.head: nn.Sequential = nn.Sequential(
            nn.LayerNorm(config.heads.embed_dim),
            nn.Linear(config.heads.embed_dim, config.heads.embed_dim),
            nn.SiLU(),
            nn.Linear(config.heads.embed_dim, 1),
        )

    def forward(self, images: Tensor, observed: Tensor) -> Tensor:
        batch, slots, channels, height, width = images.shape
        flat = images.reshape(batch * slots, channels, height, width)
        encoded = cast(EncoderOutput, self.encoder(flat))
        pooled = cast(Tensor, self.severity(encoded.tokens)).reshape(batch, slots, -1)
        mask = observed.to(pooled.dtype).unsqueeze(-1)
        averaged = (pooled * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return F.softplus(self.head(averaged)).squeeze(1)

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def total_parameter_count(self) -> int:
        return parameter_count(self)


def flags_for_variant(variant: str) -> ModelFlags:
    table = {
        "pasiformer": ModelFlags(),
        "pasiformer_unconstrained": ModelFlags(group_dro=False),
        "ablation_uniform_region_weights": ModelFlags(aggregator="uniform"),
        "ablation_nominal_heads": ModelFlags(ordinal=False),
        "ablation_regressed_area": ModelFlags(use_mask=False, area_mode="regress"),
        "ablation_private_severity": ModelFlags(shared_severity=False),
        "ablation_random_encoder": ModelFlags(),
        "ablation_single_image_sessions": ModelFlags(),
        "ablation_no_group_dro": ModelFlags(group_dro=False),
        "ablation_no_tone_adversarial": ModelFlags(tone_adversarial=False),
        "ablation_no_temperature": ModelFlags(),
        "unet_nominal_rule": ModelFlags(ordinal=False, aggregator="rule"),
        "segformer_mlp": ModelFlags(ordinal=False, aggregator="mlp"),
        "swin_nominal_uniform": ModelFlags(ordinal=False, aggregator="uniform"),
        "medsam_nominal": ModelFlags(ordinal=False),
        "dinov3_nominal_region": ModelFlags(ordinal=False),
        "dinov3_uniform_ordinal": ModelFlags(aggregator="uniform"),
        "panderm_multitask": ModelFlags(),
        "segmentation_specialist": ModelFlags(ordinal=False, aggregator="rule"),
        "one_step": ModelFlags(one_step=True),
    }
    if variant not in table:
        raise ValueError(f"unknown variant: {variant}")
    return table[variant]


def build_model(config: ExperimentConfig) -> nn.Module:
    flags = flags_for_variant(config.variant)
    if flags.one_step:
        return SessionRegressor(config)
    return PASIFormerModel(config, flags)


def aggregate_region_scores(scores: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    if scores.ndim != 2 or observed.shape != scores.shape:
        raise ValueError("scores and observed must be [sessions, regions]")
    masked = scores * observed.to(scores.dtype)
    total = masked.sum(dim=1)
    partial = observed.sum(dim=1).lt(4)
    return total, partial
