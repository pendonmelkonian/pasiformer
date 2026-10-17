"""Plaque and session datasets over a supplied cohort table."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from pasiformer.corpus.records import PlaqueRecord, resolve_under
from pasiformer.corpus.table import CohortTable, Session
from pasiformer.corpus.transforms import image_to_tensor, mask_to_tensor, resize_image, resize_mask


class PlaqueItem(TypedDict):
    image: Tensor
    mask: Tensor
    has_mask: bool
    grades: Tensor
    region: Tensor
    area_fraction: Tensor
    has_area: bool
    fitzpatrick: Tensor
    tone_group: Tensor
    plaque_id: str
    session_id: str


class SessionItem(TypedDict):
    plaques: list[PlaqueItem]
    session_id: str


@dataclass(frozen=True)
class SessionBatch:
    images: Tensor
    masks: Tensor
    has_mask: Tensor
    grades: Tensor
    regions: Tensor
    observed: Tensor
    area_fraction: Tensor
    has_area: Tensor
    tone_group: Tensor
    session_ids: tuple[str, ...]

    @property
    def batch_size(self) -> int:
        return int(self.images.shape[0])

    @property
    def region_slots(self) -> int:
        return int(self.images.shape[1])


class PlaqueCohort(Dataset[PlaqueItem]):
    def __init__(
        self,
        table: CohortTable,
        image_root: str | Path,
        image_size: int = 1024,
        records: Sequence[PlaqueRecord] | None = None,
    ) -> None:
        self._root = Path(image_root)
        self._image_size = image_size
        source = table.records if records is None else tuple(records)
        self._records = tuple(source)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def records(self) -> tuple[PlaqueRecord, ...]:
        return self._records

    def __getitem__(self, index: int) -> PlaqueItem:
        record = self._records[index]
        image_path = resolve_under(self._root, record.image)
        with Image.open(image_path) as handle:
            image = resize_image(handle, self._image_size)
        mask_tensor = torch.zeros(1, self._image_size, self._image_size, dtype=torch.float32)
        has_mask = False
        if record.mask is not None:
            mask_path = resolve_under(self._root, record.mask)
            if mask_path.is_file():
                with Image.open(mask_path) as handle:
                    mask_tensor = mask_to_tensor(resize_mask(handle, self._image_size))
                has_mask = True
        return {
            "image": image_to_tensor(image),
            "mask": mask_tensor,
            "has_mask": has_mask,
            "grades": torch.tensor(record.grades, dtype=torch.long),
            "region": torch.tensor(int(record.region), dtype=torch.long),
            "area_fraction": torch.tensor(
                0.0 if record.area_fraction is None else record.area_fraction, dtype=torch.float32
            ),
            "has_area": record.has_area,
            "fitzpatrick": torch.tensor(record.fitzpatrick, dtype=torch.long),
            "tone_group": torch.tensor(record.tone_group, dtype=torch.long),
            "plaque_id": record.plaque_id,
            "session_id": record.session_id,
        }


class SessionCohort(Dataset[SessionItem]):
    def __init__(self, plaque_dataset: PlaqueCohort, table: CohortTable) -> None:
        self._plaques = plaque_dataset
        self._sessions = table.sessions
        index = {
            record.plaque_id: position for position, record in enumerate(plaque_dataset.records)
        }
        self._positions = {
            session.session_id: tuple(index[record.plaque_id] for record in session.records)
            for session in self._sessions
        }

    def __len__(self) -> int:
        return len(self._sessions)

    @property
    def sessions(self) -> tuple[Session, ...]:
        return self._sessions

    def __getitem__(self, index: int) -> SessionItem:
        session = self._sessions[index]
        items = [self._plaques[position] for position in self._positions[session.session_id]]
        return {"plaques": items, "session_id": session.session_id}


def _pad(
    items: Sequence[PlaqueItem], getter: Callable[[PlaqueItem], Tensor], dtype: torch.dtype
) -> Tensor:
    rows = [getter(item).to(dtype) for item in items]
    if not rows:
        raise ValueError("empty plaque batch")
    return torch.stack(rows, dim=0)


def collate_plaques(items: Sequence[PlaqueItem]) -> dict[str, Tensor | list[str]]:
    if not items:
        raise ValueError("empty plaque batch")
    return {
        "image": _pad(items, lambda item: item["image"], torch.float32),
        "mask": _pad(items, lambda item: item["mask"], torch.float32),
        "has_mask": torch.tensor([item["has_mask"] for item in items], dtype=torch.bool),
        "grades": _pad(items, lambda item: item["grades"], torch.long),
        "region": _pad(items, lambda item: item["region"], torch.long),
        "area_fraction": _pad(items, lambda item: item["area_fraction"], torch.float32),
        "has_area": torch.tensor([item["has_area"] for item in items], dtype=torch.bool),
        "fitzpatrick": _pad(items, lambda item: item["fitzpatrick"], torch.long),
        "tone_group": _pad(items, lambda item: item["tone_group"], torch.long),
        "plaque_id": [item["plaque_id"] for item in items],
        "session_id": [item["session_id"] for item in items],
    }


def collate_sessions(items: Sequence[SessionItem]) -> SessionBatch:
    if not items:
        raise ValueError("empty session batch")
    slots = max(len(item["plaques"]) for item in items)
    if slots > 4:
        raise ValueError("a session holds at most four observed regions")
    images: list[Tensor] = []
    masks: list[Tensor] = []
    grades: list[Tensor] = []
    regions: list[Tensor] = []
    observed: list[Tensor] = []
    fractions: list[Tensor] = []
    has_area: list[Tensor] = []
    for item in items:
        plaque_rows = item["plaques"]
        height = plaque_rows[0]["image"].shape[1]
        width = plaque_rows[0]["image"].shape[2]
        image_slots = torch.zeros(slots, 3, height, width, dtype=torch.float32)
        mask_slots = torch.zeros(slots, 1, height, width, dtype=torch.float32)
        grade_slots = torch.zeros(slots, 3, dtype=torch.long)
        region_slots = torch.full((slots,), 4, dtype=torch.long)
        observed_slots = torch.zeros(slots, dtype=torch.bool)
        fraction_slots = torch.zeros(slots, dtype=torch.float32)
        area_slots = torch.zeros(slots, dtype=torch.bool)
        for position, plaque in enumerate(plaque_rows):
            image_slots[position] = plaque["image"]
            mask_slots[position] = plaque["mask"]
            grade_slots[position] = plaque["grades"]
            region_slots[position] = plaque["region"]
            observed_slots[position] = int(plaque["region"]) < 4
            fraction_slots[position] = plaque["area_fraction"]
            area_slots[position] = plaque["has_area"]
        images.append(image_slots)
        masks.append(mask_slots)
        grades.append(grade_slots)
        regions.append(region_slots)
        observed.append(observed_slots)
        fractions.append(fraction_slots)
        has_area.append(area_slots)
    has_mask_rows = torch.zeros(len(items), slots, dtype=torch.bool)
    for row_index, item in enumerate(items):
        for position, plaque in enumerate(item["plaques"]):
            has_mask_rows[row_index, position] = bool(plaque["has_mask"])
    return SessionBatch(
        images=torch.stack(images),
        masks=torch.stack(masks),
        has_mask=has_mask_rows,
        grades=torch.stack(grades),
        regions=torch.stack(regions),
        observed=torch.stack(observed),
        area_fraction=torch.stack(fractions),
        has_area=torch.stack(has_area),
        tone_group=torch.tensor(
            [int(item["plaques"][0]["tone_group"]) for item in items], dtype=torch.long
        ),
        session_ids=tuple(item["session_id"] for item in items),
    )
