"""Claim-to-code index for the manuscript."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    identifier: str
    paper_reference: str
    statement: str
    files: tuple[str, ...]
    checks: tuple[str, ...]
    manuscript_checks: tuple[str, ...] = ()


CLAIMS: tuple[Claim, ...] = (
    Claim(
        "EQ1",
        "Sec. 1 Eq. (1); Sec. 2.3",
        "Whole-patient PASI is the region-weighted sum of area band times the three sign grades.",
        (
            "src/pasiformer/pasi/aggregate.py",
            "src/pasiformer/pasi/regions.py",
            "src/pasiformer/pasi/area.py",
        ),
        ("C02", "C03", "C27"),
    ),
    Claim(
        "EQ2",
        "Sec. 2.5 Eq. (2)",
        "The objective combines segmentation, ordinal, region, area, group-robust and adversarial terms with lambda 1.0/0.4/0.3/0.25/0.1.",
        (
            "src/pasiformer/objectives/total.py",
            "src/pasiformer/objectives/segmentation.py",
            "src/pasiformer/objectives/area.py",
            "src/pasiformer/objectives/region.py",
        ),
        ("C01", "C06"),
    ),
    Claim(
        "ALG1",
        "Sec. 2.5 Algorithm 1",
        "Training iterates over sessions and observed regions, back-propagates the joint objective, then calibrates temperature and a conformal quantile.",
        (
            "src/pasiformer/train/loop.py",
            "src/pasiformer/conformal/split.py",
            "src/pasiformer/conformal/temperature.py",
        ),
        ("C05", "C06", "C09", "C12", "C13"),
    ),
    Claim(
        "DATA1",
        "Sec. 2.1 ¶1-6",
        "Three open collections form a four-region benchmark with a consensus ordinal layer and near-duplicate grouping at Hamming distance six.",
        (
            "src/pasiformer/corpus/sources.py",
            "src/pasiformer/corpus/dedup.py",
            "src/pasiformer/corpus/table.py",
            "src/pasiformer/corpus/splits.py",
        ),
        ("C15", "C16", "C23"),
    ),
    Claim(
        "DATA2",
        "Sec. 2.1 ¶8",
        "The benchmark holds 3,942 images, 4,186 plaques and 1,164 sessions split 2,513/628/1,045 plaques and 698/175/291 sessions.",
        ("src/pasiformer/corpus/table.py", "src/pasiformer/corpus/splits.py"),
        ("K01", "K02"),
        ("split.plaque_total", "split.session_total", "split.region_image_total"),
    ),
    Claim(
        "DATA3",
        "Sec. 2.2",
        "Three dermatologists provide ordinal grades; consensus is majority with adjudication; unknown area and region labels are masked from their own losses.",
        (
            "src/pasiformer/corpus/consensus.py",
            "src/pasiformer/corpus/records.py",
            "src/pasiformer/objectives/area.py",
            "src/pasiformer/objectives/region.py",
        ),
        ("C16",),
    ),
    Claim(
        "ARCH1",
        "Sec. 2.4 ¶1-2",
        "A frozen DINOv3 ViT-L/16 encoder with low-rank adapters feeds a four-step mask decoder and a shared 256-dimensional severity token.",
        (
            "src/pasiformer/encoder/vit.py",
            "src/pasiformer/encoder/lora.py",
            "src/pasiformer/heads/decoder.py",
            "src/pasiformer/heads/severity.py",
        ),
        ("C05", "C06"),
    ),
    Claim(
        "ARCH2",
        "Sec. 2.4 ¶2; Sec. 2.3",
        "Three ordinal sign heads share four monotone thresholds each and the area band is min(6, ceil(6 rho)) with a straight-through bin.",
        (
            "src/pasiformer/heads/ordinal.py",
            "src/pasiformer/pasi/area.py",
        ),
        ("C03", "C04"),
    ),
    Claim(
        "FAIR1",
        "Sec. 2.5; Sec. 3.5",
        "A skin-tone group-distributionally-robust term and a gradient-reversed tone adversary constrain the shared embedding.",
        (
            "src/pasiformer/objectives/dro.py",
            "src/pasiformer/objectives/adversarial.py",
        ),
        ("C10", "C11"),
    ),
    Claim(
        "CONF1",
        "Sec. 2.6",
        "Temperature scaling is fitted on 175 validation sessions and a split conformal interval at 1-alpha = 0.90 supports abstention above a 5.0-point width.",
        (
            "src/pasiformer/conformal/temperature.py",
            "src/pasiformer/conformal/split.py",
            "src/pasiformer/conformal/selective.py",
        ),
        ("C12", "C13"),
    ),
    Claim(
        "METRIC1",
        "Sec. 2.9",
        "Agreement uses MAE, RMSE, CCC, ICC(2,1), within-one and within-two rates, Bland-Altman limits, Dice, IoU, boundary F1 and HD95.",
        (
            "src/pasiformer/measure/agreement.py",
            "src/pasiformer/measure/segmentation.py",
        ),
        ("C14",),
    ),
    Claim(
        "METRIC2",
        "Sec. 2.9; Table A1",
        "Sign quality uses grade MAE, quadratic weighted kappa, within-one accuracy and per-grade recall from the 5x5 confusion matrix.",
        ("src/pasiformer/measure/ordinal.py",),
        ("C14",),
    ),
    Claim(
        "TABLE1",
        "Table 1; Sec. 2.8",
        "The comparison ladder spans one-step regressors, component-wise assemblies, multi-task Swin/PanDerm variants and the proposed model.",
        (
            "src/pasiformer/eval/ladder.py",
            "src/pasiformer/encoder/factory.py",
            "src/pasiformer/heads/model.py",
        ),
        ("C18",),
        ("table1.ordinal_gain", "table1.ci_contains"),
    ),
    Claim(
        "TABLE2",
        "Table 2; Sec. 3.7",
        "Nine single-element ablations are retrained under the same protocol.",
        (
            "configs/experiment/ablation_uniform_region_weights.yaml",
            "configs/experiment/ablation_nominal_heads.yaml",
            "configs/experiment/ablation_regressed_area.yaml",
            "configs/experiment/ablation_private_severity.yaml",
            "configs/experiment/ablation_no_tone_adversarial.yaml",
            "configs/experiment/ablation_no_group_dro.yaml",
            "configs/experiment/ablation_no_temperature.yaml",
            "configs/experiment/ablation_random_encoder.yaml",
            "configs/experiment/ablation_single_image_sessions.yaml",
        ),
        ("C24",),
        ("table2.deltas", "table2.minimum_component_cost", "table2.temperature_monotone"),
    ),
    Claim(
        "TABLE3",
        "Table 3; Sec. 3.4",
        "The whole-patient error decomposes into four region contributions, with the lower limb carrying 39.7% of the error.",
        ("src/pasiformer/measure/decomposition.py",),
        ("C25",),
        (
            "table3.contribution_total",
            "table3.budget_reconstruction",
            "table3.lower_share",
            "table3.total_area_mae",
            "table3.total_sign_mae",
        ),
    ),
    Claim(
        "TABLE4",
        "Table 4; Sec. 3.5",
        "Skin-tone strata are compared before and after the group-robust constraint, including the 0.58 to 0.23 gap reduction.",
        ("src/pasiformer/measure/subgroup.py",),
        ("C26",),
        (
            "table4.unconstrained_weighted",
            "table4.constrained_weighted",
            "table4.pasi_gap_reduction",
            "table4.aggregate_cost",
        ),
    ),
    Claim(
        "TABLEA2",
        "Table A2; Sec. 2.6",
        "Five calibration families are compared on ECE, NLL, Brier score, interval width and selective risk.",
        (
            "src/pasiformer/conformal/temperature.py",
            "src/pasiformer/conformal/split.py",
            "src/pasiformer/conformal/selective.py",
        ),
        ("C12", "C13"),
        ("tableA2.family_count", "tableA2.abstention_consistency"),
    ),
    Claim(
        "COMPUTE",
        "Sec. 2.4-2.5",
        "Inputs are 1024x1024, producing a 64x64 patch grid; training fits on one device with reported 42.6 images per second and 11.8 GB peak memory.",
        (
            "configs/model/encoder.yaml",
            "src/pasiformer/encoder/vit.py",
        ),
        ("C01", "C05"),
        ("architecture.patch_grid", "runtime.inference_rate"),
    ),
)
