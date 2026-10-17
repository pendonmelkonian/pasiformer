"""Evaluate a checkpoint on the internal test split."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pasiformer.cli.common import (
    add_experiment_arguments,
    load_config,
    require_cohort,
    select_device,
)
from pasiformer.corpus.records import Split
from pasiformer.corpus.table import read_cohort
from pasiformer.eval.calibrate import apply_sign_temperature, fit_sign_temperature
from pasiformer.eval.predict import predict_sessions
from pasiformer.eval.report import evaluate_predictions
from pasiformer.heads.model import PASIFormerModel, SessionRegressor, build_model
from pasiformer.shared.io import write_json
from pasiformer.shared.logging import configure_logging
from pasiformer.shared.seeding import set_seed
from pasiformer.train.checkpoint import load_checkpoint
from pasiformer.train.data import build_session_dataset, session_loader

LOGGER = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="evaluate a trained PASIFormer checkpoint")
    add_experiment_arguments(parser)
    parser.add_argument("--checkpoint", required=True, help="checkpoint written by the trainer")
    parser.add_argument("--split", default="test", choices=["val", "test", "external"])
    arguments = parser.parse_args()
    configure_logging()
    config = load_config(arguments)
    cohort = require_cohort(arguments)
    table = read_cohort(cohort)
    set_seed(config.train.seed)
    device = select_device()
    model = build_model(config)
    load_checkpoint(arguments.checkpoint, model, map_location=device)
    if not isinstance(model, (PASIFormerModel, SessionRegressor)):
        raise TypeError("unsupported model")
    model.to(device).eval()
    split = {"val": Split.VAL, "test": Split.TEST, "external": Split.EXTERNAL}[arguments.split]
    evaluation, _ = build_session_dataset(
        table, config.benchmark.image_root, config.encoder.image_size, split
    )
    loader = session_loader(
        evaluation, config.train.batch_sessions, False, config.train.seed, config.train.num_workers
    )
    prediction = predict_sessions(model, loader, device)
    validation = None
    temperature = None
    if config.calibration.fit_temperature and split is Split.TEST:
        try:
            validation_set, _ = build_session_dataset(
                table, config.benchmark.image_root, config.encoder.image_size, Split.VAL
            )
            validation = predict_sessions(
                model,
                session_loader(
                    validation_set, config.train.batch_sessions, False, config.train.seed
                ),
                device,
            )
            fit = fit_sign_temperature(validation)
            temperature = fit.temperature
            validation = apply_sign_temperature(validation, temperature)
            prediction = apply_sign_temperature(prediction, temperature)
        except ValueError as error:
            LOGGER.warning("temperature fit skipped: %s", error)
    report = evaluate_predictions(prediction, validation, config)
    report["temperature"] = temperature
    output = Path(arguments.output) / f"{config.name}_{arguments.split}.json"
    write_json(output, report)
    LOGGER.info("wrote %s", output.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
