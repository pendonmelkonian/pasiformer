"""Cohort table reader and session-level container."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from pasiformer.corpus.records import SPLIT_ORDER, PlaqueRecord, Split, record_from_row

REQUIRED_COLUMNS: tuple[str, ...] = (
    "plaque_id",
    "session_id",
    "source",
    "split",
    "image",
    "region",
    "area_fraction",
    "erythema",
    "induration",
    "desquamation",
    "fitzpatrick",
)


@dataclass(frozen=True)
class Session:
    session_id: str
    records: tuple[PlaqueRecord, ...]

    @property
    def split(self) -> Split:
        return self.records[0].split

    @property
    def regions(self) -> tuple[int, ...]:
        return tuple(int(record.region) for record in self.records)

    @property
    def tone_group(self) -> int:
        return self.records[0].tone_group

    def validate(self) -> None:
        if not self.records:
            raise ValueError("session must contain at least one plaque")
        splits = {record.split for record in self.records}
        if len(splits) != 1:
            raise ValueError(f"{self.session_id}: records span several splits")
        observed = [int(record.region) for record in self.records if int(record.region) < 4]
        if len(observed) != len(set(observed)):
            raise ValueError(f"{self.session_id}: duplicate observed region")
        if len(observed) > 4:
            raise ValueError(f"{self.session_id}: more than four observed regions")
        for record in self.records:
            if record.session_id != self.session_id:
                raise ValueError("record belongs to another session")


class CohortTable:
    def __init__(self, records: Iterable[PlaqueRecord]) -> None:
        materialised = tuple(records)
        if not materialised:
            raise ValueError("cohort table is empty")
        identifiers = [record.plaque_id for record in materialised]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("duplicate plaque_id")
        self._records = materialised
        self._sessions = self._group(materialised)

    @property
    def records(self) -> tuple[PlaqueRecord, ...]:
        return self._records

    @property
    def sessions(self) -> tuple[Session, ...]:
        return tuple(self._sessions.values())

    def session(self, session_id: str) -> Session:
        return self._sessions[session_id]

    @staticmethod
    def _group(records: tuple[PlaqueRecord, ...]) -> dict[str, Session]:
        grouped: dict[str, list[PlaqueRecord]] = {}
        for record in records:
            grouped.setdefault(record.session_id, []).append(record)
        sessions = {key: Session(key, tuple(value)) for key, value in grouped.items()}
        for session in sessions.values():
            session.validate()
        return sessions

    def split_counts(self) -> dict[str, dict[str, int]]:
        plaques = {split.value: 0 for split in SPLIT_ORDER}
        sessions = {split.value: 0 for split in SPLIT_ORDER}
        for record in self._records:
            plaques[record.split.value] += 1
        for session in self._sessions.values():
            sessions[session.split.value] += 1
        return {"plaques": plaques, "sessions": sessions}

    def source_shares(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self._records:
            if record.split is Split.EXTERNAL:
                continue
            counts[record.source] = counts.get(record.source, 0) + 1
        return counts

    def region_counts(self, split: Split) -> dict[str, int]:
        counts = {"head": 0, "trunk": 0, "upper": 0, "lower": 0, "unknown": 0}
        from pasiformer.pasi.regions import REGION_NAMES

        for record in self._records:
            if record.split is split:
                counts[REGION_NAMES[int(record.region)]] += 1
        return counts

    def tone_counts(self, split: Split) -> dict[str, int]:
        counts = {"light": 0, "dark": 0}
        for record in self._records:
            if record.split is split:
                counts["light" if record.tone_group == 0 else "dark"] += 1
        return counts

    def summarise(self) -> dict[str, object]:
        counts = self.split_counts()
        test_regions = self.region_counts(Split.TEST)
        test_total = sum(test_regions.values())
        return {
            "plaques": len(self._records),
            "sessions": len(self._sessions),
            "split_plaques": counts["plaques"],
            "split_sessions": counts["sessions"],
            "sources": self.source_shares(),
            "test_regions": test_regions,
            "test_region_shares": {
                key: (value / test_total if test_total else 0.0)
                for key, value in test_regions.items()
            },
            "test_tone": self.tone_counts(Split.TEST),
        }


def _read_rows(path: Path) -> list[dict[str, object]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON cohort must be a list of objects")
        rows: list[dict[str, object]] = []
        for item in payload:
            if not isinstance(item, Mapping):
                raise ValueError("each cohort item must be an object")
            rows.append(dict(item))
        return rows
    if suffix == ".jsonl":
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if not isinstance(item, Mapping):
                    raise ValueError("each JSONL line must be an object")
                rows.append(dict(item))
        return rows
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("CSV cohort has no header")
            missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
            if missing:
                raise ValueError("missing columns: " + ", ".join(missing))
            return [dict(row) for row in reader]
    raise ValueError("cohort must be .csv, .json or .jsonl")


def read_cohort(path: str | Path) -> CohortTable:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"cohort table not found: {source.name}")
    rows = _read_rows(source)
    records: list[PlaqueRecord] = []
    for index, row in enumerate(rows):
        try:
            records.append(record_from_row(row))
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"row {index + 2}: {error}") from error
    return CohortTable(records)
