"""Joint objective of Eq. (2) plus the session agreement term."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pasiformer.heads.model import ModelFlags, RegionPrediction
from pasiformer.heads.ordinal import nominal_loss, ordinal_loss
from pasiformer.objectives.adversarial import ToneClassifier, adversarial_loss
from pasiformer.objectives.area import area_loss
from pasiformer.objectives.dro import GroupDRO
from pasiformer.objectives.region import region_loss
from pasiformer.objectives.segmentation import segmentation_loss
from pasiformer.shared.config import ExperimentConfig


@dataclass(frozen=True)
class RegionTargets:
    mask: Tensor
    has_mask: Tensor
    grades: Tensor
    region: Tensor
    area_fraction: Tensor
    has_area: Tensor
    observed: Tensor


@dataclass(frozen=True)
class LossTerms:
    total: Tensor
    seg: Tensor
    ordinal: Tensor
    region: Tensor
    area: Tensor
    session: Tensor
    dro: Tensor
    adversarial: Tensor

    def detached(self) -> dict[str, float]:
        return {
            "total": float(self.total.detach()),
            "seg": float(self.seg.detach()),
            "ordinal": float(self.ordinal.detach()),
            "region": float(self.region.detach()),
            "area": float(self.area.detach()),
            "session": float(self.session.detach()),
            "dro": float(self.dro.detach()),
            "adversarial": float(self.adversarial.detach()),
        }


class PASIObjective(nn.Module):
    def __init__(self, config: ExperimentConfig, flags: ModelFlags) -> None:
        super().__init__()
        self.config = config
        self.flags = flags
        self.dro = GroupDRO(config.loss.tone_groups, config.loss.dro_eta)
        self.tone_classifier = ToneClassifier(
            config.heads.embed_dim, groups=config.loss.tone_groups
        )

    def forward(
        self,
        prediction: RegionPrediction,
        targets: RegionTargets,
        sessions: int,
        session_target: Tensor,
        tone_group: Tensor,
    ) -> LossTerms:
        loss_config = self.config.loss
        observed = targets.observed
        seg_valid = observed & targets.has_mask
        if prediction.mask_logits is None:
            seg_total = prediction.score.sum() * 0.0
            seg_dice = seg_total
            seg_bce = seg_total
        else:
            seg_total, seg_dice, seg_bce = segmentation_loss(
                prediction.mask_logits,
                targets.mask,
                seg_valid,
                loss_config.dice_weight,
                loss_config.bce_weight,
            )
        if self.flags.ordinal:
            ordinal_terms = []
            for index in range(prediction.survival.shape[1]):
                ordinal_terms.append(
                    ordinal_loss(
                        prediction.sign_logits[:, index, :],
                        targets.grades[:, index],
                        observed,
                    )
                )
            ordinal_total = torch.stack(ordinal_terms).mean()
        else:
            nominal_terms = []
            for index in range(prediction.grade_probs.shape[1]):
                nominal_terms.append(
                    nominal_loss(
                        prediction.sign_logits[:, index, :],
                        targets.grades[:, index],
                        observed,
                    )
                )
            ordinal_total = torch.stack(nominal_terms).mean()
        region_valid = observed & targets.region.ne(4)
        region_total = region_loss(prediction.region_logits, targets.region, region_valid)
        area_valid = observed & targets.has_area
        area_total, _, _ = area_loss(
            prediction.rho,
            prediction.band,
            targets.area_fraction,
            area_valid,
            loss_config.band_weight,
            self.config.guideline.max_band,
        )
        region_scores = prediction.score.reshape(sessions, -1).sum(dim=1)
        session_total = F.l1_loss(region_scores, session_target)
        if self.flags.group_dro:
            dro_total = self.dro.loss(
                F.l1_loss(region_scores, session_target, reduction="none"), tone_group
            )
        else:
            dro_total = session_total * 0.0
        if self.flags.tone_adversarial:
            tone_per_region = tone_group.repeat_interleave(prediction.score.shape[0] // sessions)
            adversarial = adversarial_loss(
                self.tone_classifier,
                prediction.embedding,
                tone_per_region,
                observed,
            )
        else:
            adversarial = session_total * 0.0
        total = (
            seg_total
            + loss_config.ordinal * ordinal_total
            + loss_config.region * region_total
            + loss_config.area * area_total
            + loss_config.group_dro * dro_total
            + loss_config.adversarial * adversarial
            + loss_config.session * session_total
        )
        return LossTerms(
            total=total,
            seg=seg_total,
            ordinal=ordinal_total,
            region=region_total,
            area=area_total,
            session=session_total,
            dro=dro_total,
            adversarial=adversarial,
        )
