"""Manuscript arithmetic checks record the discrepancies."""

from __future__ import annotations

from pasiformer.audit.manuscript import checks


def _by_id() -> dict[str, object]:
    return {check.identifier: check for check in checks()}


def test_source_counts_close() -> None:
    result = _by_id()
    assert result["source.image_total"].status == "PASS"
    assert result["split.plaque_total"].status == "PASS"
    assert result["split.session_total"].status == "PASS"


def test_session_composition_gap_is_flagged() -> None:
    check = _by_id()["split.region_image_total"]
    assert check.status == "FAIL"
    assert check.observed == 4472
    assert check.expected == 4186


def test_table3_reconstruction_is_flagged() -> None:
    assert _by_id()["table3.budget_reconstruction"].status == "FAIL"
    assert _by_id()["table3.total_area_mae"].status == "FAIL"
    assert _by_id()["table3.total_sign_mae"].status == "FAIL"


def test_temperature_row_is_flagged() -> None:
    assert _by_id()["table2.temperature_monotone"].status == "FAIL"


def test_ordinal_gain_is_flagged() -> None:
    assert _by_id()["table1.ordinal_gain"].status == "FAIL"


def test_parameter_ratio_is_flagged() -> None:
    assert _by_id()["scaling.parameter_ratio"].status == "FAIL"


def test_minimum_component_cost_is_flagged() -> None:
    assert _by_id()["table2.minimum_component_cost"].status == "FAIL"


def test_table4_arithmetic_closes() -> None:
    result = _by_id()
    assert result["table4.unconstrained_weighted"].status == "PASS"
    assert result["table4.constrained_weighted"].status == "PASS"
    assert result["table4.pasi_gap_reduction"].status == "PASS"


def test_unverifiable_claims_are_not_run() -> None:
    result = _by_id()
    assert result["text.within_two"].status == "NOT_RUN"
    assert result["runtime.inference_rate"].status == "NOT_RUN"


def test_every_check_has_a_valid_status() -> None:
    statuses = {check.status for check in checks()}
    assert statuses <= {"PASS", "FAIL", "NOT_RUN", "BLOCKED"}
