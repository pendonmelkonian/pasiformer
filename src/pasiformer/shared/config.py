"""Typed experiment configuration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def _mapping(value: object, key: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{key} must be a mapping")
    return value


def _str(value: object, key: str, default: str) -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a string")
    return value


def _int(value: object, key: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def _float(value: object, key: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} must be a real number")
    return float(value)


def _bool(value: object, key: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise TypeError(f"{key} must be a boolean")
    return value


def _floats(value: object, key: str, default: tuple[float, ...]) -> tuple[float, ...]:
    if value is None:
        return default
    if not isinstance(value, list) or not all(isinstance(item, (int, float)) for item in value):
        raise TypeError(f"{key} must be a list of numbers")
    return tuple(float(item) for item in value)


@dataclass(frozen=True)
class GuidelineConfig:
    weights: tuple[float, ...] = (0.1, 0.3, 0.2, 0.4)
    max_band: int = 6
    region_names: tuple[str, ...] = ("head", "trunk", "upper", "lower", "unknown")


@dataclass(frozen=True)
class EncoderConfig:
    name: str = "dinov3_vit_l16"
    image_size: int = 1024
    patch_size: int = 16
    embed_dim: int = 1024
    depth: int = 24
    num_heads: int = 16
    mlp_ratio: float = 4.0
    lora_rank: int = 8
    lora_alpha: float = 16.0
    frozen: bool = True
    weights: str | None = None
    drop_path: float = 0.0


@dataclass(frozen=True)
class HeadConfig:
    embed_dim: int = 256
    decoder_dim: int = 256
    decoder_steps: int = 4
    decoder_blocks: int = 3
    grades: int = 5
    signs: int = 3
    region_classes: int = 5
    dropout: float = 0.0


@dataclass(frozen=True)
class LossConfig:
    seg: float = 1.0
    ordinal: float = 1.0
    region: float = 0.4
    area: float = 0.3
    group_dro: float = 0.25
    adversarial: float = 0.1
    session: float = 1.0
    dice_weight: float = 1.0
    bce_weight: float = 1.0
    band_weight: float = 0.5
    dro_eta: float = 0.1
    tone_groups: int = 2
    tone_hidden: int = 128


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_sessions: int = 4
    grad_accum: int = 8
    world_size: int = 1
    lr: float = 2e-4
    adapter_lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    grad_clip: float = 1.0
    precision: str = "bf16"
    seed: int = 0
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    num_workers: int = 0
    log_every: int = 20
    checkpoint_every: int = 1
    output_dir: str = "runs"
    resume: str | None = None

    @property
    def effective_batch(self) -> int:
        return self.batch_sessions * self.grad_accum * self.world_size

    def validate(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.batch_sessions < 1 or self.grad_accum < 1 or self.world_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.lr <= 0.0 or self.adapter_lr <= 0.0:
            raise ValueError("learning rates must be positive")
        if self.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be fp32, fp16 or bf16")


@dataclass(frozen=True)
class CalibrationConfig:
    alpha: float = 0.10
    selective_alpha: float = 0.10
    tolerance: float = 5.0
    temperature_init: float = 1.0
    fit_temperature: bool = True
    bins: int = 15

    def validate(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")


@dataclass(frozen=True)
class BenchmarkConfig:
    table: str | None = None
    image_root: str = "."
    expected_plaques: int = 4186
    expected_sessions: int = 1164
    split_plaques: tuple[int, int, int] = (2513, 628, 1045)
    split_sessions: tuple[int, int, int] = (698, 175, 291)
    external_plaques: int = 738
    external_sessions: int = 246
    dedup_hamming: int = 6


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "main"
    guideline: GuidelineConfig = field(default_factory=GuidelineConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    heads: HeadConfig = field(default_factory=HeadConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    variant: str = "pasiformer"


def parse_guideline(raw: Mapping[str, object]) -> GuidelineConfig:
    return GuidelineConfig(
        weights=_floats(raw.get("weights"), "guideline.weights", (0.1, 0.3, 0.2, 0.4)),
        max_band=_int(raw.get("max_band"), "guideline.max_band", 6),
    )


def parse_encoder(raw: Mapping[str, object]) -> EncoderConfig:
    weights = raw.get("weights")
    return EncoderConfig(
        name=_str(raw.get("name"), "encoder.name", "dinov3_vit_l16"),
        image_size=_int(raw.get("image_size"), "encoder.image_size", 1024),
        patch_size=_int(raw.get("patch_size"), "encoder.patch_size", 16),
        embed_dim=_int(raw.get("embed_dim"), "encoder.embed_dim", 1024),
        depth=_int(raw.get("depth"), "encoder.depth", 24),
        num_heads=_int(raw.get("num_heads"), "encoder.num_heads", 16),
        mlp_ratio=_float(raw.get("mlp_ratio"), "encoder.mlp_ratio", 4.0),
        lora_rank=_int(raw.get("lora_rank"), "encoder.lora_rank", 8),
        lora_alpha=_float(raw.get("lora_alpha"), "encoder.lora_alpha", 16.0),
        frozen=_bool(raw.get("frozen"), "encoder.frozen", True),
        weights=None if weights is None else _str(weights, "encoder.weights", ""),
        drop_path=_float(raw.get("drop_path"), "encoder.drop_path", 0.0),
    )


def parse_heads(raw: Mapping[str, object]) -> HeadConfig:
    return HeadConfig(
        embed_dim=_int(raw.get("embed_dim"), "heads.embed_dim", 256),
        decoder_dim=_int(raw.get("decoder_dim"), "heads.decoder_dim", 256),
        decoder_steps=_int(raw.get("decoder_steps"), "heads.decoder_steps", 4),
        decoder_blocks=_int(raw.get("decoder_blocks"), "heads.decoder_blocks", 3),
        grades=_int(raw.get("grades"), "heads.grades", 5),
        signs=_int(raw.get("signs"), "heads.signs", 3),
        region_classes=_int(raw.get("region_classes"), "heads.region_classes", 5),
        dropout=_float(raw.get("dropout"), "heads.dropout", 0.0),
    )


def parse_loss(raw: Mapping[str, object]) -> LossConfig:
    return LossConfig(
        seg=_float(raw.get("seg"), "loss.seg", 1.0),
        ordinal=_float(raw.get("ordinal"), "loss.ordinal", 1.0),
        region=_float(raw.get("region"), "loss.region", 0.4),
        area=_float(raw.get("area"), "loss.area", 0.3),
        group_dro=_float(raw.get("group_dro"), "loss.group_dro", 0.25),
        adversarial=_float(raw.get("adversarial"), "loss.adversarial", 0.1),
        session=_float(raw.get("session"), "loss.session", 1.0),
        dice_weight=_float(raw.get("dice_weight"), "loss.dice_weight", 1.0),
        bce_weight=_float(raw.get("bce_weight"), "loss.bce_weight", 1.0),
        band_weight=_float(raw.get("band_weight"), "loss.band_weight", 0.5),
        dro_eta=_float(raw.get("dro_eta"), "loss.dro_eta", 0.1),
        tone_groups=_int(raw.get("tone_groups"), "loss.tone_groups", 2),
        tone_hidden=_int(raw.get("tone_hidden"), "loss.tone_hidden", 128),
    )


def parse_train(raw: Mapping[str, object]) -> TrainConfig:
    seeds_raw = raw.get("seeds")
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    if seeds_raw is not None:
        if not isinstance(seeds_raw, list) or not all(isinstance(item, int) for item in seeds_raw):
            raise TypeError("train.seeds must be a list of integers")
        seeds = tuple(int(item) for item in seeds_raw)
    resume = raw.get("resume")
    output_dir = _str(raw.get("output_dir"), "train.output_dir", "runs")
    config = TrainConfig(
        epochs=_int(raw.get("epochs"), "train.epochs", 30),
        batch_sessions=_int(raw.get("batch_sessions"), "train.batch_sessions", 4),
        grad_accum=_int(raw.get("grad_accum"), "train.grad_accum", 8),
        world_size=_int(raw.get("world_size"), "train.world_size", 1),
        lr=_float(raw.get("lr"), "train.lr", 2e-4),
        adapter_lr=_float(raw.get("adapter_lr"), "train.adapter_lr", 5e-4),
        weight_decay=_float(raw.get("weight_decay"), "train.weight_decay", 0.01),
        warmup_ratio=_float(raw.get("warmup_ratio"), "train.warmup_ratio", 0.05),
        grad_clip=_float(raw.get("grad_clip"), "train.grad_clip", 1.0),
        precision=_str(raw.get("precision"), "train.precision", "bf16"),
        seed=_int(raw.get("seed"), "train.seed", 0),
        seeds=seeds,
        num_workers=_int(raw.get("num_workers"), "train.num_workers", 0),
        log_every=_int(raw.get("log_every"), "train.log_every", 20),
        checkpoint_every=_int(raw.get("checkpoint_every"), "train.checkpoint_every", 1),
        output_dir=output_dir,
        resume=None if resume is None else _str(resume, "train.resume", ""),
    )
    config.validate()
    return config


def parse_calibration(raw: Mapping[str, object]) -> CalibrationConfig:
    config = CalibrationConfig(
        alpha=_float(raw.get("alpha"), "calibration.alpha", 0.10),
        selective_alpha=_float(raw.get("selective_alpha"), "calibration.selective_alpha", 0.10),
        tolerance=_float(raw.get("tolerance"), "calibration.tolerance", 5.0),
        temperature_init=_float(raw.get("temperature_init"), "calibration.temperature_init", 1.0),
        fit_temperature=_bool(raw.get("fit_temperature"), "calibration.fit_temperature", True),
        bins=_int(raw.get("bins"), "calibration.bins", 15),
    )
    config.validate()
    return config


def parse_benchmark(raw: Mapping[str, object]) -> BenchmarkConfig:
    table = raw.get("table")
    plaque = raw.get("split_plaques")
    session = raw.get("split_sessions")
    split_plaques = (
        (2513, 628, 1045) if plaque is None else _int_tuple(plaque, "benchmark.split_plaques")
    )
    split_sessions = (
        (698, 175, 291) if session is None else _int_tuple(session, "benchmark.split_sessions")
    )
    return BenchmarkConfig(
        table=None if table is None else _str(table, "benchmark.table", ""),
        image_root=_str(raw.get("image_root"), "benchmark.image_root", "."),
        expected_plaques=_int(raw.get("expected_plaques"), "benchmark.expected_plaques", 4186),
        expected_sessions=_int(raw.get("expected_sessions"), "benchmark.expected_sessions", 1164),
        split_plaques=split_plaques,
        split_sessions=split_sessions,
        external_plaques=_int(raw.get("external_plaques"), "benchmark.external_plaques", 738),
        external_sessions=_int(raw.get("external_sessions"), "benchmark.external_sessions", 246),
        dedup_hamming=_int(raw.get("dedup_hamming"), "benchmark.dedup_hamming", 6),
    )


def _int_tuple(value: object, key: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        raise TypeError(f"{key} must be a list of integers")
    if len(value) != 3:
        raise ValueError(f"{key} must hold three integers")
    return (int(value[0]), int(value[1]), int(value[2]))


def load_experiment(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, Mapping):
        raise TypeError("experiment file must contain a mapping")
    return experiment_from_mapping(raw)


def experiment_from_mapping(raw: Mapping[str, object]) -> ExperimentConfig:
    guideline = parse_guideline(_mapping(raw.get("guideline", {}), "guideline"))
    encoder = parse_encoder(_mapping(raw.get("encoder", {}), "encoder"))
    heads = parse_heads(_mapping(raw.get("heads", {}), "heads"))
    loss = parse_loss(_mapping(raw.get("loss", {}), "loss"))
    train = parse_train(_mapping(raw.get("train", {}), "train"))
    calibration = parse_calibration(_mapping(raw.get("calibration", {}), "calibration"))
    benchmark = parse_benchmark(_mapping(raw.get("benchmark", {}), "benchmark"))
    return ExperimentConfig(
        name=_str(raw.get("name"), "name", "main"),
        guideline=guideline,
        encoder=encoder,
        heads=heads,
        loss=loss,
        train=train,
        calibration=calibration,
        benchmark=benchmark,
        variant=_str(raw.get("variant"), "variant", "pasiformer"),
    )


def apply_overrides(config: ExperimentConfig, overrides: list[str]) -> ExperimentConfig:
    if not overrides:
        return config
    payload = experiment_to_mapping(config)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must be key=value: {item!r}")
        dotted, value = item.split("=", 1)
        cursor: dict[str, object] = payload
        parts = dotted.split(".")
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = yaml.safe_load(value)
    return experiment_from_mapping(payload)


def experiment_to_mapping(config: ExperimentConfig) -> dict[str, object]:
    return {
        "name": config.name,
        "variant": config.variant,
        "guideline": {
            "weights": list(config.guideline.weights),
            "max_band": config.guideline.max_band,
        },
        "encoder": {
            "name": config.encoder.name,
            "image_size": config.encoder.image_size,
            "patch_size": config.encoder.patch_size,
            "embed_dim": config.encoder.embed_dim,
            "depth": config.encoder.depth,
            "num_heads": config.encoder.num_heads,
            "mlp_ratio": config.encoder.mlp_ratio,
            "lora_rank": config.encoder.lora_rank,
            "lora_alpha": config.encoder.lora_alpha,
            "frozen": config.encoder.frozen,
            "weights": config.encoder.weights,
            "drop_path": config.encoder.drop_path,
        },
        "heads": {
            "embed_dim": config.heads.embed_dim,
            "decoder_dim": config.heads.decoder_dim,
            "decoder_steps": config.heads.decoder_steps,
            "decoder_blocks": config.heads.decoder_blocks,
            "grades": config.heads.grades,
            "signs": config.heads.signs,
            "region_classes": config.heads.region_classes,
            "dropout": config.heads.dropout,
        },
        "loss": {
            "seg": config.loss.seg,
            "ordinal": config.loss.ordinal,
            "region": config.loss.region,
            "area": config.loss.area,
            "group_dro": config.loss.group_dro,
            "adversarial": config.loss.adversarial,
            "session": config.loss.session,
            "dice_weight": config.loss.dice_weight,
            "bce_weight": config.loss.bce_weight,
            "band_weight": config.loss.band_weight,
            "dro_eta": config.loss.dro_eta,
            "tone_groups": config.loss.tone_groups,
            "tone_hidden": config.loss.tone_hidden,
        },
        "train": {
            "epochs": config.train.epochs,
            "batch_sessions": config.train.batch_sessions,
            "grad_accum": config.train.grad_accum,
            "world_size": config.train.world_size,
            "lr": config.train.lr,
            "adapter_lr": config.train.adapter_lr,
            "weight_decay": config.train.weight_decay,
            "warmup_ratio": config.train.warmup_ratio,
            "grad_clip": config.train.grad_clip,
            "precision": config.train.precision,
            "seed": config.train.seed,
            "seeds": list(config.train.seeds),
            "num_workers": config.train.num_workers,
            "log_every": config.train.log_every,
            "checkpoint_every": config.train.checkpoint_every,
            "output_dir": config.train.output_dir,
            "resume": config.train.resume,
        },
        "calibration": {
            "alpha": config.calibration.alpha,
            "selective_alpha": config.calibration.selective_alpha,
            "tolerance": config.calibration.tolerance,
            "temperature_init": config.calibration.temperature_init,
            "fit_temperature": config.calibration.fit_temperature,
            "bins": config.calibration.bins,
        },
        "benchmark": {
            "table": config.benchmark.table,
            "image_root": config.benchmark.image_root,
            "expected_plaques": config.benchmark.expected_plaques,
            "expected_sessions": config.benchmark.expected_sessions,
            "split_plaques": list(config.benchmark.split_plaques),
            "split_sessions": list(config.benchmark.split_sessions),
            "external_plaques": config.benchmark.external_plaques,
            "external_sessions": config.benchmark.external_sessions,
            "dedup_hamming": config.benchmark.dedup_hamming,
        },
    }
