"""Consensus grading and area harmonisation, Sec. 2.2."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image

from pasiformer.corpus.transforms import resize_mask


def consensus_grade(votes: Sequence[int], adjudicated: int | None = None) -> int:
    if adjudicated is not None:
        if not 0 <= adjudicated <= 4:
            raise ValueError("adjudicated grade outside 0-4")
        return adjudicated
    if len(votes) != 3:
        raise ValueError("three annotator votes are required")
    for vote in votes:
        if not 0 <= vote <= 4:
            raise ValueError("vote outside 0-4")
    tally = Counter(votes)
    grade, count = tally.most_common(1)[0]
    if count < 2:
        raise ValueError("no consensus and no adjudication")
    return grade


def pairwise_agreement(left: Sequence[int], right: Sequence[int]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("agreement needs two non-empty grade vectors")
    matches = sum(1 for a, b in zip(left, right, strict=True) if a == b)
    return matches / len(left)


def area_from_mask(path: str, threshold: int = 127) -> float:
    with Image.open(path) as handle:
        mask = resize_mask(handle, 256)
    array = np.asarray(mask, dtype=np.uint8)
    return float(np.count_nonzero(array > threshold) / float(array.size))


def harmonise_row(
    row: Mapping[str, object],
    votes: Mapping[str, Sequence[int]],
    adjudication: Mapping[str, int] | None = None,
) -> dict[str, object]:
    out = dict(row)
    for sign in ("erythema", "induration", "desquamation"):
        votes_for_sign = votes[sign]
        adjudicated = None if adjudication is None else adjudication.get(sign)
        out[sign] = consensus_grade(votes_for_sign, adjudicated)
    return out
