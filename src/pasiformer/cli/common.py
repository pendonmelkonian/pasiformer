"""Shared command line helpers."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pasiformer.shared.config import ExperimentConfig, apply_overrides, load_experiment


def add_experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--experiment", default="configs/experiment/main.yaml", help="experiment YAML"
    )
    parser.add_argument("--cohort", default=None, help="cohort table in CSV, JSON or JSONL")
    parser.add_argument("--image-root", default=None, help="root for image and mask paths")
    parser.add_argument("--output", default="runs", help="output directory")
    parser.add_argument("overrides", nargs="*", help="dotted key=value overrides")


def load_config(arguments: argparse.Namespace) -> ExperimentConfig:
    config = load_experiment(Path(arguments.experiment))
    config = apply_overrides(config, list(arguments.overrides))
    if arguments.image_root is not None:
        object.__setattr__(config.benchmark, "image_root", arguments.image_root)
    return config


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def require_cohort(arguments: argparse.Namespace) -> str:
    if arguments.cohort is None:
        raise SystemExit("a harmonised cohort table is required: pass --cohort")
    return str(arguments.cohort)
