"""Plaque records and validation for the harmonised layer, Sec. 2.1-2.2."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath

from pasiformer.corpus.consensus import consensus_grade
from pasiformer.pasi.regions import Region, parse_region


class Split(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    EXTERNAL = "external"


SPLIT_ORDER: tuple[Split, ...] = (Split.TRAIN, Split.VAL, Split.TEST, Split.EXTERNAL)


def parse_split(value: str) -> Split:
    key = value.strip().lower()
    aliases = {"validation": Split.VAL, "valid": Split.VAL, "val": Split.VAL}
    if key in aliases:
        return aliases[key]
    try:
        return Split(key)
    except ValueError as error:
        raise ValueError(f"unknown split: {value!r}") from error


@dataclass(frozen=True)
class PlaqueRecord:
    plaque_id: str
    session_id: str
    source: str
    split: Split
    image: str
    mask: str | None
    region: Region
    area_fraction: float | None
    grades: tuple[int, int, int]
    fitzpatrick: int
    adjudicated: bool = True

    def validate(self) -> None:
        if not self.plaque_id:
            raise ValueError("plaque_id must not be empty")
        if not self.session_id:
            raise ValueError(f"{self.plaque_id}: session_id must not be empty")
        if self.source not in {"S1", "S2", "S3"}:
            raise ValueError(f"{self.plaque_id}: source must be S1, S2 or S3")
        _validate_relative(self.image, "image")
        if self.mask is not None:
            _validate_relative(self.mask, "mask")
        if self.split is Split.EXTERNAL and self.source != "S3":
            raise ValueError(f"{self.plaque_id}: external records come from S3")
        if len(self.grades) != 3:
            raise ValueError(f"{self.plaque_id}: three sign grades are required")
        for grade in self.grades:
            if not 0 <= grade <= 4:
                raise ValueError(f"{self.plaque_id}: grade outside 0-4")
        if self.area_fraction is not None and not 0.0 <= self.area_fraction <= 1.0:
            raise ValueError(f"{self.plaque_id}: area fraction outside [0, 1]")
        if not 1 <= self.fitzpatrick <= 6:
            raise ValueError(f"{self.plaque_id}: Fitzpatrick type outside 1-6")

    @property
    def tone_group(self) -> int:
        return 0 if self.fitzpatrick <= 3 else 1

    @property
    def has_area(self) -> bool:
        return self.area_fraction is not None


def _validate_relative(value: str, field: str) -> None:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} must be a relative path inside the image root")


def resolve_under(root: str | Path, relative: str) -> Path:
    base = Path(root).resolve()
    target = (base / relative).resolve()
    if base != target and base not in target.parents:
        raise ValueError("resolved path escapes the image root")
    return target


UNKNOWN_TOKENS = {"", "na", "n/a", "none", "null", "nan", "unknown", "-"}


def optional_float(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in UNKNOWN_TOKENS:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number or unknown")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(value)
    raise ValueError(f"{field} must be a number or unknown")


def required_int(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        return int(float(value))
    raise ValueError(f"{field} must be an integer")


def required_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def optional_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.lower() in UNKNOWN_TOKENS:
            return None
        return stripped
    raise ValueError("expected a string or unknown")


def _votes(row: dict[str, object], sign: str) -> tuple[int, ...] | None:
    raw = row.get(f"{sign}_votes")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"{sign}_votes must be a comma-separated string")
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    return tuple(required_int(part, f"{sign}_votes") for part in parts)


def record_from_row(row: dict[str, object]) -> PlaqueRecord:
    region = parse_region(required_str(row.get("region"), "region"))
    area = optional_float(row.get("area_fraction"), "area_fraction")
    elected = []
    for sign in ("erythema", "induration", "desquamation"):
        votes = _votes(row, sign)
        if votes is None:
            elected.append(required_int(row.get(sign), sign))
        else:
            adjudicated = row.get(f"{sign}_adjudicated")
            elected.append(
                consensus_grade(
                    votes,
                    (
                        None
                        if adjudicated is None
                        else required_int(adjudicated, f"{sign}_adjudicated")
                    ),
                )
            )
    grades = (elected[0], elected[1], elected[2])
    adjudicated = row.get("adjudicated", True)
    if isinstance(adjudicated, str):
        adjudicated = adjudicated.strip().lower() not in {"false", "0", "no"}
    record = PlaqueRecord(
        plaque_id=required_str(row.get("plaque_id"), "plaque_id"),
        session_id=required_str(row.get("session_id"), "session_id"),
        source=required_str(row.get("source"), "source").upper(),
        split=parse_split(required_str(row.get("split"), "split")),
        image=required_str(row.get("image"), "image"),
        mask=optional_str(row.get("mask")),
        region=region,
        area_fraction=area,
        grades=grades,
        fitzpatrick=required_int(row.get("fitzpatrick"), "fitzpatrick"),
        adjudicated=adjudicated if isinstance(adjudicated, bool) else True,
    )
    record.validate()
    return record
