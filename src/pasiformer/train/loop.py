"""Session-level training loop for Eq. (2) and the comparison ladder."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from pasiformer.corpus.dataset import SessionBatch
from pasiformer.heads.model import PASIFormerModel, SessionRegressor
from pasiformer.objectives.total import PASIObjective, RegionTargets
from pasiformer.pasi.area import hard_band
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS
from pasiformer.shared.config import ExperimentConfig, experiment_to_mapping
from pasiformer.shared.seeding import set_seed
from pasiformer.train.amp import build_scaler, precision_context
from pasiformer.train.checkpoint import load_checkpoint, save_checkpoint
from pasiformer.train.optim import build_optimizer
from pasiformer.train.schedule import cosine_with_warmup

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train_loss: float
    validation_loss: float | None
    learning_rate: float


def reference_session_target(
    batch: SessionBatch, weights: tuple[float, ...] = GUIDELINE_WEIGHTS
) -> Tensor:
    table = torch.tensor(
        weights, dtype=batch.area_fraction.dtype, device=batch.area_fraction.device
    )
    band = hard_band(batch.area_fraction, 6)
    contribution = table[batch.regions] * band * batch.grades.sum(dim=-1)
    valid = batch.observed & batch.has_area
    return (contribution * valid.to(contribution.dtype)).sum(dim=1)


def _flatten_targets(batch: SessionBatch) -> RegionTargets:
    regions = batch.regions.reshape(-1)
    return RegionTargets(
        mask=batch.masks.reshape(-1, *batch.masks.shape[2:]),
        has_mask=batch.has_mask.reshape(-1),
        grades=batch.grades.reshape(-1, 3),
        region=regions,
        area_fraction=batch.area_fraction.reshape(-1),
        has_area=batch.has_area.reshape(-1),
        observed=batch.observed.reshape(-1),
    )


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        config: ExperimentConfig,
        device: torch.device,
        objective: PASIObjective | None = None,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.objective = objective.to(device) if objective is not None else None
        extra = [] if self.objective is None else list(self.objective.parameters())
        self.optimizer = build_optimizer(self.model, config.train, extra)
        self.scaler = build_scaler(config.train.precision, device)
        self.scheduler: LRScheduler | None = None
        self.single_image = config.variant == "ablation_single_image_sessions"
        self.history: list[EpochRecord] = []

    def _loss(self, batch: SessionBatch) -> tuple[Tensor, dict[str, float]]:
        batch = SessionBatch(
            images=batch.images.to(self.device, non_blocking=True),
            masks=batch.masks.to(self.device, non_blocking=True),
            has_mask=batch.has_mask.to(self.device),
            grades=batch.grades.to(self.device),
            regions=batch.regions.to(self.device),
            observed=batch.observed.to(self.device),
            area_fraction=batch.area_fraction.to(self.device),
            has_area=batch.has_area.to(self.device),
            tone_group=batch.tone_group.to(self.device),
            session_ids=batch.session_ids,
        )
        target_score = reference_session_target(batch)
        if isinstance(self.model, SessionRegressor):
            score = self.model(batch.images, batch.observed)
            total = F.l1_loss(score, target_score)
            return total, {"total": float(total.detach()), "session": float(total.detach())}
        model = self.model
        if not isinstance(model, PASIFormerModel):
            raise TypeError("unsupported model")
        slots = batch.regions.shape[1]
        flat_images = batch.images.reshape(-1, *batch.images.shape[2:])
        prediction = model(flat_images)
        if self.objective is None:
            raise ValueError("PASIFormer training needs an objective")
        if self.single_image:
            table = torch.tensor(
                GUIDELINE_WEIGHTS, dtype=prediction.band.dtype, device=prediction.band.device
            )
            flat_regions = batch.regions.reshape(-1)
            flat_band = hard_band(batch.area_fraction.reshape(-1), 6)
            flat_grades = batch.grades.reshape(-1, 3).sum(dim=-1)
            valid = batch.observed.reshape(-1) & batch.has_area.reshape(-1)
            region_target = (
                table[flat_regions] * flat_band * flat_grades * valid.to(prediction.band.dtype)
            )
            terms = self.objective(
                prediction,
                _flatten_targets(batch),
                prediction.score.shape[0],
                region_target,
                batch.tone_group.repeat_interleave(slots),
            )
            return terms.total, terms.detached()
        terms = self.objective(
            prediction,
            _flatten_targets(batch),
            batch.regions.shape[0],
            target_score,
            batch.tone_group,
        )
        if slots < 1:
            raise ValueError("empty session batch")
        return terms.total, terms.detached()

    def train_epoch(self, loader: DataLoader[object], epoch: int) -> float:
        self.model.train()
        if self.objective is not None:
            self.objective.train()
        set_seed(self.config.train.seed + epoch)
        if hasattr(loader.sampler, "generator"):
            sampler_generator = loader.sampler.generator
            if sampler_generator is not None:
                sampler_generator.manual_seed(self.config.train.seed + epoch)
        self.optimizer.zero_grad(set_to_none=True)
        accumulated = 0.0
        count = 0
        for step, raw in enumerate(loader):
            batch = raw
            if not isinstance(batch, SessionBatch):
                raise TypeError("loader must yield SessionBatch")
            with precision_context(self.config.train.precision, self.device):
                total, terms = self._loss(batch)
                scaled = total / self.config.train.grad_accum
            torch.autograd.backward(self.scaler.scale(scaled))
            accumulated += terms["total"]
            count += 1
            if (step + 1) % self.config.train.grad_accum == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip)
                if self.objective is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.objective.parameters(), self.config.train.grad_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()
                if (
                    self.config.train.log_every > 0
                    and (step + 1) % (self.config.train.log_every * self.config.train.grad_accum)
                    == 0
                ):
                    LOGGER.info(
                        "epoch %d step %d loss %.4f", epoch, step + 1, accumulated / max(count, 1)
                    )
        if len(loader) % self.config.train.grad_accum != 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip)
            if self.objective is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.objective.parameters(), self.config.train.grad_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            if self.scheduler is not None:
                self.scheduler.step()
        return accumulated / max(count, 1)

    @torch.no_grad()
    def validate(self, loader: DataLoader[object]) -> float:
        self.model.eval()
        if self.objective is not None:
            self.objective.eval()
        losses: list[float] = []
        for raw in loader:
            batch = raw
            if not isinstance(batch, SessionBatch):
                raise TypeError("loader must yield SessionBatch")
            _, terms = self._loss(batch)
            losses.append(terms["total"])
        return sum(losses) / max(len(losses), 1)

    def fit(
        self,
        train_loader: DataLoader[object],
        validation_loader: DataLoader[object] | None = None,
        output_dir: str | Path | None = None,
    ) -> list[EpochRecord]:
        steps_per_epoch = max(
            1,
            (len(train_loader) + self.config.train.grad_accum - 1) // self.config.train.grad_accum,
        )
        total_steps = steps_per_epoch * self.config.train.epochs
        self.scheduler = cosine_with_warmup(
            self.optimizer, total_steps, self.config.train.warmup_ratio
        )
        start_epoch = 0
        if self.config.train.resume is not None:
            state = load_checkpoint(
                self.config.train.resume,
                self.model,
                self.optimizer,
                self.scheduler,
                self.objective,
                self.device,
            )
            start_epoch = state.epoch + 1
            if state.dro_weights and self.objective is not None:
                self.objective.dro.weights = torch.tensor(state.dro_weights, dtype=torch.float32)
            LOGGER.info("resumed at epoch %d", start_epoch)
        for epoch in range(start_epoch, self.config.train.epochs):
            train_loss = self.train_epoch(train_loader, epoch)
            validation = None if validation_loader is None else self.validate(validation_loader)
            learning_rate = float(self.optimizer.param_groups[0]["lr"])
            record = EpochRecord(epoch, train_loss, validation, learning_rate)
            self.history.append(record)
            LOGGER.info(
                "epoch %d train %.4f validation %s",
                epoch,
                train_loss,
                "n/a" if validation is None else f"{validation:.4f}",
            )
            if (
                output_dir is not None
                and self.config.train.checkpoint_every > 0
                and (epoch + 1) % self.config.train.checkpoint_every == 0
            ):
                dro = [] if self.objective is None else self.objective.dro.state()
                save_checkpoint(
                    Path(output_dir) / f"epoch_{epoch:04d}.pt",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    self.objective,
                    epoch,
                    self.config.train.seed,
                    experiment_to_mapping(self.config),
                    dro,
                )
        return self.history
