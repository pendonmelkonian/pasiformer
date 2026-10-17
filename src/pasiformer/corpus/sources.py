"""Canonical source registry for the harmonised benchmark, Sec. 2.1."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    key: str
    name: str
    role: str
    url: str
    licence: str
    modality: str
    contributes_ordinal_layer: bool


SOURCES: tuple[Source, ...] = (
    Source(
        key="S1",
        name="Skin Condition Image Network",
        role="ordinal annotation layer",
        url="https://github.com/google-research-datasets/scin",
        licence="CC BY 4.0",
        modality="clinical photograph",
        contributes_ordinal_layer=True,
    ),
    Source(
        key="S2",
        name="Dermatologist-bordered psoriasis area collection",
        role="guideline area reference",
        url="",
        licence="not stated in the manuscript",
        modality="clinical photograph with borders",
        contributes_ordinal_layer=False,
    ),
    Source(
        key="S3",
        name="Fitzpatrick17k psoriasis class",
        role="external tone span and transfer probe",
        url="https://github.com/mattgroh/fitzpatrick17k",
        licence="CC BY-NC 4.0",
        modality="clinical photograph",
        contributes_ordinal_layer=False,
    ),
    Source(
        key="P1",
        name="ISIC 2018 boundary set",
        role="mask-level transfer probe",
        url="https://challenge.isic-archive.com/data/",
        licence="CC BY-NC 4.0",
        modality="dermoscopy",
        contributes_ordinal_layer=False,
    ),
    Source(
        key="P2",
        name="PH2",
        role="mask-level transfer probe",
        url="https://www.fc.up.pt/addi/ph2%20database.html",
        licence="CC BY-NC-SA 4.0",
        modality="dermoscopy",
        contributes_ordinal_layer=False,
    ),
    Source(
        key="P3",
        name="HAM10000",
        role="source collection behind the ISIC boundary set",
        url="",
        licence="CC BY-NC 4.0",
        modality="dermoscopy",
        contributes_ordinal_layer=False,
    ),
)


def source_by_key(key: str) -> Source:
    for source in SOURCES:
        if source.key == key:
            return source
    raise KeyError(f"unknown source: {key!r}")


def benchmark_sources() -> tuple[Source, ...]:
    return tuple(source for source in SOURCES if source.key.startswith("S"))


def probe_sources() -> tuple[Source, ...]:
    return tuple(source for source in SOURCES if source.key.startswith("P"))
