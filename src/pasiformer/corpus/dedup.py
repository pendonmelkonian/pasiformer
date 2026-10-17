"""Perceptual-hash near-duplicate control, Sec. 2.1."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image


def dhash(image: Image.Image, size: int = 8) -> int:
    grey = image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    pixels = np.asarray(grey, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).reshape(-1)
    code = 0
    for bit in bits:
        code = (code << 1) | int(bit)
    return code


def hamming(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def unsigned_codes(values: Iterable[int]) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.uint64)
    if array.ndim != 1:
        raise ValueError("codes must be one-dimensional")
    return array


@dataclass(frozen=True)
class DuplicateGroup:
    root: str
    members: tuple[str, ...]


class UnionFind:
    def __init__(self, keys: Sequence[str]) -> None:
        self._parent = {key: key for key in keys}
        self._rank = dict.fromkeys(keys, 0)

    def find(self, key: str) -> str:
        parent = self._parent[key]
        if parent != key:
            self._parent[key] = self.find(parent)
        return self._parent[key]

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self._rank[root_left] < self._rank[root_right]:
            root_left, root_right = root_right, root_left
        self._parent[root_right] = root_left
        if self._rank[root_left] == self._rank[root_right]:
            self._rank[root_left] += 1

    def groups(self) -> dict[str, tuple[str, ...]]:
        buckets: dict[str, list[str]] = {}
        for key in self._parent:
            buckets.setdefault(self.find(key), []).append(key)
        return {root: tuple(sorted(members)) for root, members in buckets.items()}


def group_duplicates(
    keys: Sequence[str], codes: Sequence[int], max_distance: int = 6
) -> list[DuplicateGroup]:
    if len(keys) != len(codes):
        raise ValueError("keys and codes must have equal length")
    if len(set(keys)) != len(keys):
        raise ValueError("keys must be unique")
    if max_distance < 0 or max_distance > 64:
        raise ValueError("max_distance must lie in 0-64")
    forest = UnionFind(keys)
    for left in range(len(keys)):
        for right in range(left + 1, len(keys)):
            if hamming(int(codes[left]), int(codes[right])) <= max_distance:
                forest.union(keys[left], keys[right])
    grouped = forest.groups()
    return [DuplicateGroup(root=root, members=members) for root, members in sorted(grouped.items())]


def group_labels(groups: Sequence[DuplicateGroup]) -> dict[str, int]:
    labels: dict[str, int] = {}
    for index, group in enumerate(groups):
        for member in group.members:
            labels[member] = index
    return labels
