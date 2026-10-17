"""Train one configuration on a supplied cohort table."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pasiformer.audit.manifest import write_manifest
from pasiformer.cli.common import (
    add_experiment_arguments,
    load_config,
    require_cohort,
    select_device,
)
from pasiformer.corpus.records import Split
from pasiformer.corpus.table import read_cohort
from pasiformer.encoder.factory import load_pretrained
from pasiformer.heads.model import PASIFormerModel, SessionRegressor, build_model
from pasiformer.objectives.total import PASIObjective
from pasiformer.shared.config import experiment_to_mapping
from pasiformer.shared.io import write_json
from pasiformer.shared.logging import configure_logging
from pasiformer.shared.seeding import set_seed
from pasiformer.train.data import build_session_dataset, session_loader
from pasiformer.train.loop import Trainer

LOGGER = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="train a PASIFormer configuration")
    add_experiment_arguments(parser)
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args()
    configure_logging()
    config = load_config(arguments)
    if arguments.seed is not None:
        object.__setattr__(config.train, "seed", arguments.seed)
    cohort = require_cohort(arguments)
    table = read_cohort(cohort)
    set_seed(config.train.seed)
    device = select_device()
    sessions, _ = build_session_dataset(
        table, config.benchmark.image_root, config.encoder.image_size, Split.TRAIN
    )
    validation, _ = build_session_dataset(
        table, config.benchmark.image_root, config.encoder.image_size, Split.VAL
    )
    train_loader = session_loader(
        sessions, config.train.batch_sessions, True, config.train.seed, config.train.num_workers
    )
    validation_loader = session_loader(
        validation, config.train.batch_sessions, False, config.train.seed, config.train.num_workers
    )
    model = build_model(config)
    if isinstance(model, PASIFormerModel):
        encoder = model.encoder
        objective = PASIObjective(config, model.flags)
    elif isinstance(model, SessionRegressor):
        encoder = model.encoder
        objective = None
    else:
        raise TypeError("unsupported model")
    if config.encoder.weights is not None:
        report = load_pretrained(encoder, config.encoder.weights)
        LOGGER.info(
            "loaded encoder weights: %d missing, %d unexpected",
            len(report.missing),
            len(report.unexpected),
        )
    trainer = Trainer(model, config, device, objective)
    output = Path(arguments.output) / config.name
    history = trainer.fit(train_loader, validation_loader, output)
    summary = {
        "name": config.name,
        "variant": config.variant,
        "parameters_total": int(model.total_parameter_count()),
        "parameters_trainable": int(model.trainable_parameter_count()),
        "effective_batch": config.train.effective_batch,
        "epochs": config.train.epochs,
        "seed": config.train.seed,
        "history": [record.__dict__ for record in history],
        "cohort": table.summarise(),
        "config": experiment_to_mapping(config),
    }
    write_json(output / "run.json", summary)
    write_manifest(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
