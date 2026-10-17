"""Cohort table reading and session invariants.

The release ships no cohort. The table below is a four-line parser input declared in this module:
it exercises the reader's schema, its duplicate checks and the session arithmetic, and it is
written to a temporary directory, read, and removed. It is not a dataset and nothing else in the
release consumes it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from pasiformer.corpus.splits import region_image_total, session_region_shape
from pasiformer.corpus.table import CohortTable, read_cohort

COLUMNS = [
    "plaque_id",
    "session_id",
    "source",
    "split",
    "image",
    "mask",
    "region",
    "area_fraction",
    "erythema",
    "induration",
    "desquamation",
    "fitzpatrick",
]


def _line(
    plaque: str,
    session: str,
    region: str,
    split: str = "train",
    mask: str = "",
) -> list[str]:
    return [plaque, session, "S1", split, f"{plaque}.png", mask, region, "0.25", "1", "2", "3", "2"]


def _write(path: Path, rows: list[list[str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return path


def _table() -> CohortTable:
    rows = [
        _line("p1", "s1", "head", mask="p1_mask.png"),
        _line("p2", "s1", "trunk", mask="p2_mask.png"),
        _line("p3", "s2", "upper", split="val"),
        _line("p4", "s3", "lower", split="test"),
    ]
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        return read_cohort(_write(Path(directory) / "cohort.csv", rows))


def test_reads_csv_and_summarises() -> None:
    summary = _table().summarise()
    assert summary["plaques"] == 4
    assert summary["sessions"] == 3
    assert summary["split_plaques"]["test"] == 1


def test_missing_column_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("plaque_id,session_id\np1,s1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        read_cohort(path)


def test_duplicate_identifier_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "dup.csv", [_line("p1", "s1", "head"), _line("p1", "s1", "trunk")])
    with pytest.raises(ValueError, match="duplicate"):
        read_cohort(path)


def test_duplicate_observed_region_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "dup_region.csv", [_line("p1", "s1", "head"), _line("p2", "s1", "head")]
    )
    with pytest.raises(ValueError, match="duplicate observed region"):
        read_cohort(path)


def test_session_spanning_splits_is_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "leak.csv",
        [_line("p1", "s1", "head"), _line("p2", "s1", "trunk", split="test")],
    )
    with pytest.raises(ValueError, match="several splits"):
        read_cohort(path)


def test_session_shape_and_region_total() -> None:
    table = _table()
    assert session_region_shape(table) == {"1": 2, "2": 1}
    assert region_image_total(table) == 4


def test_session_lookup() -> None:
    session = _table().session("s1")
    assert len(session.records) == 2
    assert session.split.value == "train"
