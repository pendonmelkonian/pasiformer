"""Published split arithmetic and leakage guards, Sec. 2.1."""

from __future__ import annotations

from dataclasses import dataclass

from pasiformer.corpus.dedup import DuplicateGroup, group_labels
from pasiformer.corpus.records import Split
from pasiformer.corpus.table import CohortTable
from pasiformer.pasi.regions import REGION_NAMES


@dataclass(frozen=True)
class CountCheck:
    name: str
    observed: int
    expected: int

    @property
    def status(self) -> str:
        return "PASS" if self.observed == self.expected else "FAIL"


def published_count_checks(
    table: CohortTable,
    expected_plaques: tuple[int, int, int],
    expected_sessions: tuple[int, int, int],
) -> list[CountCheck]:
    counts = table.split_counts()
    checks: list[CountCheck] = []
    for index, split in enumerate((Split.TRAIN, Split.VAL, Split.TEST)):
        checks.append(
            CountCheck(
                name=f"plaques_{split.value}",
                observed=counts["plaques"][split.value],
                expected=expected_plaques[index],
            )
        )
        checks.append(
            CountCheck(
                name=f"sessions_{split.value}",
                observed=counts["sessions"][split.value],
                expected=expected_sessions[index],
            )
        )
    return checks


def session_region_shape(table: CohortTable) -> dict[str, int]:
    composition = {1: 0, 2: 0, 3: 0, 4: 0}
    for session in table.sessions:
        observed = sum(1 for record in session.records if int(record.region) < 4)
        composition[observed] = composition.get(observed, 0) + 1
    return {str(key): value for key, value in sorted(composition.items()) if value > 0}


def region_image_total(table: CohortTable) -> int:
    total = 0
    for session in table.sessions:
        total += sum(1 for record in session.records if int(record.region) < 4)
    return total


def region_share_vector(table: CohortTable, split: Split = Split.TEST) -> dict[str, float]:
    counts = table.region_counts(split)
    total = sum(counts.values())
    return {name: (counts[name] / total if total else 0.0) for name in REGION_NAMES}


def split_labels(table: CohortTable) -> dict[str, str]:
    labels: dict[str, str] = {}
    for record in table.records:
        labels[record.plaque_id] = record.split.value
    return labels


def duplicate_split_violations(table: CohortTable, groups: list[DuplicateGroup]) -> list[str]:
    labels = group_labels(groups)
    split_of = split_labels(table)
    violations: list[str] = []
    buckets: dict[int, set[str]] = {}
    for plaque_id, group in labels.items():
        if plaque_id in split_of:
            buckets.setdefault(group, set()).add(split_of[plaque_id])
    for group, splits in buckets.items():
        if len(splits) > 1:
            violations.append(f"group {group}: splits {sorted(splits)}")
    return sorted(violations)


def session_leakage(table: CohortTable) -> list[str]:
    seen: dict[str, str] = {}
    leaks: list[str] = []
    for session in table.sessions:
        split = session.split.value
        if session.session_id in seen and seen[session.session_id] != split:
            leaks.append(session.session_id)
        seen[session.session_id] = split
    return sorted(set(leaks))


def region_share_checks(table: CohortTable) -> dict[str, float]:
    shares = region_share_vector(table)
    return {name: round(value, 3) for name, value in shares.items()}
