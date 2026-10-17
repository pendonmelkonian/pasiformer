"""Perceptual hash grouping."""

from __future__ import annotations

import numpy as np

from pasiformer.corpus.dedup import dhash, group_duplicates, hamming, unsigned_codes


def test_hamming_counts_bits() -> None:
    assert hamming(0, 0) == 0
    assert hamming(0b1010, 0b0011) == 2


def test_codes_are_unsigned_64_bit() -> None:
    codes = unsigned_codes([2**63, 2**64 - 1])
    assert codes.dtype == np.uint64
    assert int(codes[1]) == 2**64 - 1


def test_grouping_is_transitive() -> None:
    codes = [0b0000, 0b0111, 0b1111, (1 << 32) - 1]
    groups = group_duplicates([f"p{i}" for i in range(4)], codes, max_distance=4)
    sizes = sorted(len(group.members) for group in groups)
    assert sizes == [1, 3]


def test_distance_zero_groups_identical_codes() -> None:
    groups = group_duplicates(["a", "b", "c"], [5, 5, 9], max_distance=0)
    assert sorted(len(group.members) for group in groups) == [1, 2]


def test_dhash_is_stable_for_a_gradient() -> None:
    from PIL import Image

    gradient = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    image = Image.fromarray(gradient, mode="L")
    assert dhash(image) == dhash(image)
    assert 0 <= dhash(image) < 2**64
