"""Cohort record validation."""

from __future__ import annotations

import pytest

from pasiformer.corpus.records import PlaqueRecord, Split, parse_split, record_from_row


def _row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "plaque_id": "p1",
        "session_id": "s1",
        "source": "S1",
        "split": "train",
        "image": "a.png",
        "mask": None,
        "region": "head",
        "area_fraction": 0.2,
        "erythema": 1,
        "induration": 2,
        "desquamation": 3,
        "fitzpatrick": 2,
    }
    base.update(overrides)
    return base


def test_accepts_a_valid_row() -> None:
    record = record_from_row(_row())
    assert record.region.value == 0
    assert record.tone_group == 0
    assert record.has_area


def test_rejects_absolute_image_path() -> None:
    with pytest.raises(ValueError):
        record_from_row(_row(image="/tmp/a.png"))


def test_rejects_parent_traversal() -> None:
    with pytest.raises(ValueError):
        record_from_row(_row(mask="../a.png"))


def test_rejects_out_of_range_grade() -> None:
    with pytest.raises(ValueError):
        record_from_row(_row(erythema=7))


def test_rejects_external_non_s3() -> None:
    with pytest.raises(ValueError):
        record_from_row(_row(split="external", source="S1"))


def test_unknown_area_is_allowed() -> None:
    record = record_from_row(_row(area_fraction="unknown"))
    assert record.area_fraction is None
    assert not record.has_area


def test_dark_tone_group() -> None:
    record = record_from_row(_row(fitzpatrick=5))
    assert record.tone_group == 1


def test_parse_split_alias() -> None:
    assert parse_split("validation") is Split.VAL
    with pytest.raises(ValueError):
        parse_split("holdout")


def test_validate_rejects_empty_identifier() -> None:
    with pytest.raises(ValueError):
        PlaqueRecord("", "s", "S1", Split.TRAIN, "a.png", None, 0, 0.2, (1, 1, 1), 2).validate()


def test_consensus_votes_are_used_when_present() -> None:
    row = _row()
    row.pop("erythema")
    row["erythema_votes"] = "1,1,4"
    record = record_from_row(row)
    assert record.grades[0] == 1


def test_adjudication_overrides_votes() -> None:
    row = _row()
    row.pop("erythema")
    row["erythema_votes"] = "1,3,4"
    row["erythema_adjudicated"] = 2
    assert record_from_row(row).grades[0] == 2


def test_votes_without_majority_are_rejected() -> None:
    row = _row()
    row.pop("erythema")
    row["erythema_votes"] = "0,2,4"
    with pytest.raises(ValueError):
        record_from_row(row)
