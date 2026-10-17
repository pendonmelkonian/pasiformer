"""Published split arithmetic.

The table below is the same four-line parser input declared in ``test_table.py``: it exists to
exercise the split arithmetic and is never read from disk outside a temporary directory.
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

from pasiformer.corpus.splits import (
    duplicate_split_violations,
    published_count_checks,
    region_share_checks,
    session_leakage,
    session_region_shape,
)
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


def _line(plaque: str, session: str, region: str, split: str = "train") -> list[str]:
    return [plaque, session, "S1", split, f"{plaque}.png", "", region, "0.25", "1", "2", "3", "2"]


def test_published_counts() -> None:
    checks = published_count_checks(_table(), (2, 1, 1), (1, 1, 1))
    assert all(check.status == "PASS" for check in checks)


def test_published_counts_report_a_mismatch() -> None:
    checks = published_count_checks(_table(), (99, 1, 1), (1, 1, 1))
    assert checks[0].status == "FAIL"


def test_no_session_leakage() -> None:
    assert session_leakage(_table()) == []


def test_duplicate_group_crossing_splits_is_reported() -> None:
    from pasiformer.corpus.dedup import DuplicateGroup

    groups = [DuplicateGroup(root="g", members=("p1", "p4"))]
    violations = duplicate_split_violations(_table(), groups)
    assert len(violations) == 1


def test_region_shares_are_normalised() -> None:
    shares = region_share_checks(_table())
    assert abs(sum(shares.values()) - 1.0) < 1e-6


def test_session_shape_counts_regions() -> None:
    assert session_region_shape(_table()) == {"1": 2, "2": 1}


def _table() -> CohortTable:
    rows = [
        _line("p1", "s1", "head", split="train"),
        _line("p2", "s1", "trunk", split="train"),
        _line("p3", "s2", "upper", split="val"),
        _line("p4", "s3", "lower", split="test"),
    ]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cohort.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        return read_cohort(path)
