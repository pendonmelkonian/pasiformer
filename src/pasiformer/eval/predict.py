"""Session inference and component collection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from pasiformer.corpus.dataset import SessionBatch
from pasiformer.heads.model import PASIFormerModel, SessionRegressor
from pasiformer.measure.segmentation import boundary_f1, dice_score, hausdorff_95, iou_score
from pasiformer.train.loop import reference_session_target


@dataclass(frozen=True)
class SessionPrediction:
    session_ids: tuple[str, ...]
    predicted: NDArray[np.float64]
    reference: NDArray[np.float64]
    partial: NDArray[np.bool_]
    tone_group: NDArray[np.int64]
    predicted_band: NDArray[np.float64]
    reference_band: NDArray[np.float64]
    predicted_grades: NDArray[np.float64]
    predicted_labels: NDArray[np.int64]
    reference_grades: NDArray[np.int64]
    grade_probabilities: NDArray[np.float64]
    regions: NDArray[np.int64]
    observed: NDArray[np.bool_]
    area_valid: NDArray[np.bool_]
    region_valid: NDArray[np.bool_]
    plaque_session: NDArray[np.int64]
    dice: NDArray[np.float64]
    iou: NDArray[np.float64]
    boundary: NDArray[np.float64]
    hausdorff: NDArray[np.float64]


def _reference_band(fraction: float, has_area: bool) -> float:
    if not has_area:
        return 0.0
    return float(min(6, int(np.ceil(fraction * 6.0))))


@torch.no_grad()
def predict_sessions(
    model: PASIFormerModel | SessionRegressor,
    loader: DataLoader[object],
    device: torch.device,
    compute_segmentation: bool = True,
) -> SessionPrediction:
    model.eval()
    session_ids: list[str] = []
    predicted: list[float] = []
    reference: list[float] = []
    partial: list[bool] = []
    tone: list[int] = []
    predicted_band: list[float] = []
    reference_band: list[float] = []
    predicted_grades: list[NDArray[np.float64]] = []
    predicted_labels: list[NDArray[np.int64]] = []
    reference_grades: list[NDArray[np.int64]] = []
    grade_probs: list[NDArray[np.float64]] = []
    regions_all: list[int] = []
    observed_all: list[bool] = []
    area_valid: list[bool] = []
    region_valid: list[bool] = []
    plaque_session: list[int] = []
    dice_all: list[float] = []
    iou_all: list[float] = []
    boundary_all: list[float] = []
    hausdorff_all: list[float] = []
    for raw in loader:
        if not isinstance(raw, SessionBatch):
            raise TypeError("loader must yield SessionBatch")
        batch = raw
        images = batch.images.to(device)
        observed = batch.observed
        target = reference_session_target(batch).cpu().numpy().astype(np.float64)
        if isinstance(model, SessionRegressor):
            score = model(images, observed.to(device)).cpu().numpy().astype(np.float64)
            for index, session_id in enumerate(batch.session_ids):
                session_ids.append(session_id)
                predicted.append(float(score[index]))
                reference.append(float(target[index]))
                partial.append(bool(observed[index].sum().item() < 4))
                tone.append(int(batch.tone_group[index]))
            continue
        slots = batch.regions.shape[1]
        flat = images.reshape(-1, *images.shape[2:])
        output = model(flat)
        score = output.score.reshape(-1, slots).sum(dim=1).cpu().numpy().astype(np.float64)
        bands = output.band.reshape(-1, slots).cpu().numpy().astype(np.float64)
        probs = output.grade_probs.reshape(-1, slots, 3, 5).cpu().numpy().astype(np.float64)
        expected = output.grade_expect.reshape(-1, slots, 3).cpu().numpy().astype(np.float64)
        for index, session_id in enumerate(batch.session_ids):
            session_index = len(session_ids)
            session_ids.append(session_id)
            predicted.append(float(score[index]))
            reference.append(float(target[index]))
            partial.append(bool(observed[index].sum().item() < 4))
            tone.append(int(batch.tone_group[index]))
            session_mask = observed[index].numpy()
            for slot in range(slots):
                regions_all.append(int(batch.regions[index, slot]))
                observed_all.append(bool(session_mask[slot]))
                area_valid.append(bool(batch.has_area[index, slot]))
                region_valid.append(int(batch.regions[index, slot]) < 4)
                plaque_session.append(session_index)
                predicted_band.append(float(bands[index, slot]))
                fraction = float(batch.area_fraction[index, slot])
                has_area = bool(batch.has_area[index, slot])
                reference_band.append(_reference_band(fraction, has_area))
                predicted_grades.append(expected[index, slot])
                predicted_labels.append(np.argmax(probs[index, slot], axis=-1).astype(np.int64))
                reference_grades.append(batch.grades[index, slot].numpy().astype(np.int64))
                grade_probs.append(probs[index, slot])
                if compute_segmentation and bool(session_mask[slot]):
                    logits = output.mask_logits
                    if logits is None:
                        dice_all.append(float("nan"))
                        iou_all.append(float("nan"))
                        boundary_all.append(float("nan"))
                        hausdorff_all.append(float("nan"))
                    else:
                        position = index * slots + slot
                        prediction_mask = (torch.sigmoid(logits[position, 0]) > 0.5).cpu()
                        target_mask = batch.masks[index, slot, 0] > 0.5
                        dice_all.append(dice_score(prediction_mask.numpy(), target_mask.numpy()))
                        iou_all.append(iou_score(prediction_mask.numpy(), target_mask.numpy()))
                        boundary_all.append(boundary_f1(prediction_mask, target_mask))
                        hausdorff_all.append(hausdorff_95(prediction_mask, target_mask))
    return SessionPrediction(
        session_ids=tuple(session_ids),
        predicted=np.asarray(predicted, dtype=np.float64),
        reference=np.asarray(reference, dtype=np.float64),
        partial=np.asarray(partial, dtype=bool),
        tone_group=np.asarray(tone, dtype=np.int64),
        predicted_band=np.asarray(predicted_band, dtype=np.float64),
        reference_band=np.asarray(reference_band, dtype=np.float64),
        predicted_grades=(
            np.asarray(predicted_grades, dtype=np.float64).reshape(-1, 3)
            if predicted_grades
            else np.zeros((0, 3), dtype=np.float64)
        ),
        predicted_labels=(
            np.asarray(predicted_labels, dtype=np.int64).reshape(-1, 3)
            if predicted_labels
            else np.zeros((0, 3), dtype=np.int64)
        ),
        reference_grades=(
            np.asarray(reference_grades, dtype=np.int64).reshape(-1, 3)
            if reference_grades
            else np.zeros((0, 3), dtype=np.int64)
        ),
        grade_probabilities=(
            np.asarray(grade_probs, dtype=np.float64)
            if grade_probs
            else np.zeros((0, 3, 5), dtype=np.float64)
        ),
        regions=np.asarray(regions_all, dtype=np.int64),
        observed=np.asarray(observed_all, dtype=bool),
        area_valid=np.asarray(area_valid, dtype=bool),
        region_valid=np.asarray(region_valid, dtype=bool),
        plaque_session=np.asarray(plaque_session, dtype=np.int64),
        dice=np.asarray(dice_all, dtype=np.float64),
        iou=np.asarray(iou_all, dtype=np.float64),
        boundary=np.asarray(boundary_all, dtype=np.float64),
        hausdorff=np.asarray(hausdorff_all, dtype=np.float64),
    )
