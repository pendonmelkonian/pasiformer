"""Data loaders for sessions and plaques."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from pasiformer.corpus.dataset import PlaqueCohort, SessionCohort, collate_plaques, collate_sessions
from pasiformer.corpus.records import Split
from pasiformer.corpus.table import CohortTable
from pasiformer.shared.seeding import generator


def split_table(table: CohortTable, split: Split) -> CohortTable:
    records = [record for record in table.records if record.split is split]
    if not records:
        raise ValueError(f"no records for split {split.value}")
    return CohortTable(records)


def build_session_dataset(
    table: CohortTable,
    image_root: str | Path,
    image_size: int,
    split: Split,
) -> tuple[SessionCohort, PlaqueCohort]:
    subset = split_table(table, split)
    plaques = PlaqueCohort(subset, image_root, image_size)
    sessions = SessionCohort(plaques, subset)
    return sessions, plaques


def session_loader(
    dataset: SessionCohort,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_sessions,
        generator=generator(seed),
        drop_last=False,
    )


def plaque_loader(
    dataset: PlaqueCohort,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int = 0,
) -> DataLoader[Any]:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_plaques,
        generator=generator(seed),
        drop_last=False,
    )
