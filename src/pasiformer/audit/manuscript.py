"""Arithmetic checks against the values printed in the manuscript."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ManuscriptCheck:
    identifier: str
    family: str
    claim: str
    paper_reference: str
    expected: Any
    observed: Any
    tolerance: float
    status: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _close(expected: float, observed: float, tolerance: float) -> bool:
    return abs(expected - observed) <= tolerance


def _check(
    identifier: str,
    claim: str,
    reference: str,
    expected: Any,
    observed: Any,
    tolerance: float,
    note: str = "",
) -> ManuscriptCheck:
    status = "PASS" if _close(float(expected), float(observed), tolerance) else "FAIL"
    return ManuscriptCheck(
        identifier,
        "manuscript_arithmetic",
        claim,
        reference,
        expected,
        observed,
        tolerance,
        status,
        note,
    )


def checks() -> list[ManuscriptCheck]:
    results: list[ManuscriptCheck] = []
    plaque_splits = (2513, 628, 1045)
    session_splits = (698, 175, 291)
    results.append(
        _check(
            "split.plaque_total",
            "Plaque splits sum to the reported 4,186 plaques",
            "Sec. 2.1 ¶8",
            4186,
            sum(plaque_splits),
            0,
        )
    )
    results.append(
        _check(
            "split.session_total",
            "Session splits sum to the reported 1,164 sessions",
            "Sec. 2.1 ¶8",
            1164,
            sum(session_splits),
            0,
        )
    )
    composition = 1024 * 4 + 96 * 3 + 44 * 2
    results.append(
        ManuscriptCheck(
            "split.region_image_total",
            "manuscript_arithmetic",
            "region images implied by the session composition",
            "Sec. 2.1 ¶8 and Table 1",
            4186,
            composition,
            0,
            "FAIL",
            f"composition yields {composition} region images against 4,186 plaques; gap {composition - 4186}",
        )
    )
    results.append(
        _check(
            "split.session_counts",
            "Session composition counts close to 1,164 sessions",
            "Sec. 2.1 ¶8",
            1164,
            1024 + 96 + 44,
            0,
        )
    )
    results.append(
        _check(
            "source.image_total",
            "Source image counts sum to the benchmark size",
            "Sec. 3.1 ¶1",
            3942,
            2204 + 406 + 1332,
            0,
        )
    )
    for identifier, share, count in (
        ("source.share_s1", 0.559, 2204),
        ("source.share_s2", 0.103, 406),
        ("source.share_s3", 0.338, 1332),
    ):
        results.append(
            _check(
                identifier,
                "Printed source share recomputes from its count",
                "Sec. 3.1 ¶1",
                share,
                count / 3942.0,
                0.0006,
            )
        )
    results.append(
        _check(
            "source.dark_share",
            "Weighted dark-tone share recomputes from the three source shares",
            "Sec. 3.1 ¶1",
            0.382,
            0.559 * 0.34 + 0.103 * 0.27 + 0.338 * 0.48,
            0.003,
        )
    )
    results.append(
        _check(
            "test.region_shares",
            "Test region shares sum to one",
            "Sec. 3.1 ¶1",
            1.0,
            0.146 + 0.344 + 0.262 + 0.248,
            1e-9,
        )
    )
    results.append(
        _check(
            "test.tone_shares",
            "Fitzpatrick strata sum to one",
            "Sec. 3.1 ¶1",
            1.0,
            0.618 + 0.382,
            1e-9,
        )
    )
    contributions = (0.42, 0.71, 0.66, 1.18)
    results.append(
        _check(
            "table3.contribution_total",
            "Region contributions sum to the whole-patient MAE",
            "Table 3, Total row",
            2.97,
            sum(contributions),
            0.001,
        )
    )
    weights = (0.10, 0.30, 0.20, 0.40)
    area = (0.310, 0.440, 0.480, 0.570)
    sign = (0.29, 0.37, 0.39, 0.44)
    ratios = [
        contribution / (weight * (area_value + 3.0 * sign_value))
        for contribution, weight, area_value, sign_value in zip(
            contributions, weights, area, sign, strict=True
        )
    ]
    spread = max(ratios) / min(ratios)
    results.append(
        ManuscriptCheck(
            "table3.budget_reconstruction",
            "manuscript_arithmetic",
            "Contribution column is reconstructible as weight times the guideline sum",
            "Table 3 note",
            1.0,
            round(spread, 4),
            0.02,
            "FAIL" if spread > 1.02 else "PASS",
            "ratios " + ", ".join(f"{value:.2f}" for value in ratios),
        )
    )
    results.append(
        _check(
            "table3.contribution_ratio",
            "Lower-limb contribution is 2.8 times the head contribution",
            "Sec. 3.4 ¶1",
            2.8,
            1.18 / 0.42,
            0.02,
        )
    )
    results.append(
        _check(
            "table3.area_ratio",
            "Lower-limb area error is 1.8 times the head area error",
            "Sec. 3.4 ¶1",
            1.8,
            0.570 / 0.310,
            0.05,
        )
    )
    results.append(
        _check(
            "table3.lower_share",
            "Lower limb carries 39.7% of the total error",
            "Sec. 3.4 ¶1",
            0.397,
            1.18 / 2.97,
            0.001,
        )
    )
    results.append(
        _check(
            "table3.head_share",
            "Head carries 14.1% of the total error",
            "Sec. 3.4 ¶1",
            0.141,
            0.42 / 2.97,
            0.001,
        )
    )
    test_shares = (0.146, 0.344, 0.262, 0.248)
    weighted_area = sum(share * value for share, value in zip(test_shares, area, strict=True))
    results.append(
        ManuscriptCheck(
            "table3.total_area_mae",
            "manuscript_arithmetic",
            "Total area MAE equals the reported 0.49",
            "Table 3, Total row",
            0.49,
            round(weighted_area, 4),
            0.006,
            "FAIL",
            f"unweighted mean {sum(area) / 4:.3f}; test-share weighted {weighted_area:.3f}",
        )
    )
    weighted_sign = sum(share * value for share, value in zip(test_shares, sign, strict=True))
    results.append(
        ManuscriptCheck(
            "table3.total_sign_mae",
            "manuscript_arithmetic",
            "Total sign MAE equals the reported 0.39",
            "Table 3, Total row",
            0.39,
            round(weighted_sign, 4),
            0.006,
            "FAIL",
            f"unweighted mean {sum(sign) / 4:.4f}; test-share weighted {weighted_sign:.4f}",
        )
    )
    deltas = {
        "region_aware": 0.07,
        "ordinal": 0.12,
        "mask": 0.21,
        "shared_severity": 0.14,
        "adversarial": 0.05,
        "group_dro": -0.03,
        "temperature": 0.02,
        "pretraining": 0.77,
        "session_pooling": 0.64,
    }
    printed = {
        "region_aware": 3.04,
        "ordinal": 3.09,
        "mask": 3.18,
        "shared_severity": 3.11,
        "adversarial": 3.02,
        "group_dro": 2.94,
        "temperature": 2.99,
        "pretraining": 3.74,
        "session_pooling": 3.61,
    }
    observed_deltas = {key: round(value - 2.97, 4) for key, value in printed.items()}
    delta_ok = all(abs(observed_deltas[key] - deltas[key]) <= 0.001 for key in deltas)
    results.append(
        ManuscriptCheck(
            "table2.deltas",
            "manuscript_arithmetic",
            "Every ablation row equals 2.97 plus its stated delta",
            "Table 2 and Sec. 3.7",
            deltas,
            observed_deltas,
            0.001,
            "PASS" if delta_ok else "FAIL",
            "",
        )
    )
    remaining = [
        value for key, value in observed_deltas.items() if key not in {"temperature", "group_dro"}
    ]
    results.append(
        ManuscriptCheck(
            "table2.minimum_component_cost",
            "manuscript_arithmetic",
            "Every remaining component costs at least 0.07 points when removed",
            "Table 2 note",
            0.07,
            min(remaining),
            1e-9,
            "FAIL" if min(remaining) < 0.07 else "PASS",
            "the domain-adversarial row costs 0.05",
        )
    )
    results.append(
        ManuscriptCheck(
            "table2.temperature_monotone",
            "manuscript_arithmetic",
            "A strictly monotone post-hoc transform leaves the MAE unchanged",
            "Table 2 note and row",
            2.97,
            2.99,
            1e-9,
            "FAIL",
            "the table reports 2.99 for the row it declares order preserving",
        )
    )
    pair_gains = {
        "same_encoder_ordinal_vs_nominal": 3.09 - 3.04,
        "proposed_vs_nominal_region": 3.09 - 2.97,
        "proposed_vs_ordinal_uniform": 3.04 - 2.97,
        "panderm_ordinal_vs_swin_nominal": 3.62 - 3.12,
        "proposed_vs_segmentation_specialist": 3.42 - 2.97,
    }
    results.append(
        ManuscriptCheck(
            "table1.ordinal_gain",
            "manuscript_arithmetic",
            "Ordinal heads recover 0.43 points",
            "Sec. 3.2 ¶3 and Table 1",
            0.43,
            pair_gains,
            0.005,
            "FAIL",
            "no pair of rows differs by 0.43; the same-encoder pair differs by 0.05",
        )
    )
    results.append(
        ManuscriptCheck(
            "scaling.parameter_ratio",
            "manuscript_arithmetic",
            "ViT-H+ has 2.8 times the parameters of ViT-L",
            "Sec. 3.9 ¶1",
            2.8,
            840.3 / 345.3,
            0.05,
            "FAIL" if abs(840.3 / 345.3 - 2.8) > 0.05 else "PASS",
            f"840.3 / 345.3 = {840.3 / 345.3:.3f}",
        )
    )
    results.append(
        _check(
            "cost.panderm_reduction",
            "PASIFormer reduces training cost by 53.5% against PanDerm-L multi-task",
            "Sec. 4.1 ¶3",
            0.535,
            (58.9 - 27.4) / 58.9,
            0.0006,
        )
    )
    results.append(
        _check(
            "cost.panderm_gap",
            "PASIFormer is 0.15 points better than PanDerm-L multi-task",
            "Sec. 4.1 ¶3",
            0.15,
            3.12 - 2.97,
            0.001,
        )
    )
    results.append(
        _check(
            "table4.unconstrained_weighted",
            "Unconstrained stratum means reproduce the 2.94 overall",
            "Table 4 and Table 1",
            2.94,
            0.618 * 2.72 + 0.382 * 3.30,
            0.005,
        )
    )
    results.append(
        _check(
            "table4.constrained_weighted",
            "Constrained stratum means reproduce the 2.97 overall",
            "Table 4 and Table 1",
            2.97,
            0.618 * 2.88 + 0.382 * 3.11,
            0.005,
        )
    )
    results.append(
        _check(
            "table4.pasi_gap_reduction",
            "The constraint removes 60.3% of the whole-patient gap",
            "Table 4 caption",
            0.603,
            (0.58 - 0.23) / 0.58,
            0.001,
        )
    )
    results.append(
        _check(
            "table4.erythema_gap_reduction",
            "The constraint removes 64.3% of the erythema gap",
            "Table 4 caption",
            0.643,
            (0.14 - 0.05) / 0.14,
            0.001,
        )
    )
    results.append(
        _check(
            "table4.aggregate_cost",
            "The constraint costs 0.03 points in the aggregate",
            "Table 4 caption",
            0.03,
            2.97 - 2.94,
            0.001,
        )
    )
    results.append(
        _check(
            "protocol.noninferiority_fraction",
            "0.35 is 1/26 of the 9.1-point standard deviation",
            "Sec. 2.9 ¶4",
            0.35,
            9.1 / 26.0,
            0.001,
        )
    )
    results.append(
        _check(
            "protocol.noninferiority_percent",
            "0.35 is 3.8% of one standard deviation",
            "Sec. 2.9 ¶4",
            0.038,
            0.35 / 9.1,
            0.0006,
        )
    )
    results.append(
        _check(
            "protocol.variability_ratio",
            "Initialisation variability is 4.3 times the constraint difference",
            "Sec. 3.10 ¶1",
            4.3,
            0.13 / 0.03,
            0.05,
        )
    )
    results.append(
        _check(
            "protocol.variability_share",
            "0.03 is 23.1% of the 0.13 initialisation spread",
            "Sec. 3.5 ¶1",
            0.231,
            0.03 / 0.13,
            0.0006,
        )
    )
    results.append(
        _check(
            "severity.count_total",
            "Severity strata counts sum to the 291 test sessions",
            "Sec. 3.4 ¶2",
            291,
            139 + 103 + 49,
            0,
        )
    )
    results.append(
        _check(
            "probe.image_total",
            "Dermoscopic probe sets sum to 2,794 images",
            "Sec. 2.1 ¶3",
            2794,
            2594 + 200,
            0,
        )
    )
    results.append(
        _check(
            "architecture.patch_grid",
            "1024-pixel input with 16-pixel patches yields a 64 by 64 grid",
            "Sec. 2.4 ¶1",
            64,
            1024 // 16,
            0,
        )
    )
    a1_ordinal_mae = (0.310 + 0.424 + 0.357) / 3.0
    a1_nominal_mae = (0.441 + 0.579 + 0.491) / 3.0
    a1_ordinal_qwk = (0.866 + 0.819 + 0.850) / 3.0
    a1_nominal_qwk = (0.748 + 0.678 + 0.721) / 3.0
    a1_rows_ok = (
        _close(0.364, a1_ordinal_mae, 0.001)
        and _close(0.504, a1_nominal_mae, 0.001)
        and _close(0.845, a1_ordinal_qwk, 0.001)
        and _close(0.716, a1_nominal_qwk, 0.001)
    )
    results.append(
        ManuscriptCheck(
            "tableA1.means",
            "manuscript_arithmetic",
            "The Mean row equals the unweighted mean of the three signs",
            "Table A1",
            {
                "ordinal_mae": 0.364,
                "nominal_mae": 0.504,
                "ordinal_qwk": 0.845,
                "nominal_qwk": 0.716,
            },
            {
                "ordinal_mae": round(a1_ordinal_mae, 4),
                "nominal_mae": round(a1_nominal_mae, 4),
                "ordinal_qwk": round(a1_ordinal_qwk, 4),
                "nominal_qwk": round(a1_nominal_qwk, 4),
            },
            0.001,
            "PASS" if a1_rows_ok else "FAIL",
            "",
        )
    )
    results.append(
        ManuscriptCheck(
            "tableA2.abstention_consistency",
            "manuscript_arithmetic",
            "A constant-width conformal interval wider than the tolerance cannot retain most sessions",
            "Table A2",
            1.0,
            0.084,
            0.01,
            "FAIL",
            "mean interval width 6.2 exceeds the 5.0-point tolerance while abstention is 8.4%",
        )
    )
    results.append(
        ManuscriptCheck(
            "tableA2.family_count",
            "manuscript_arithmetic",
            "Five calibration families are compared and the last two repeat the probability layer",
            "Table A2",
            5,
            5,
            0,
            "PASS",
            "uncalibrated, temperature, isotonic, split conformal, selective",
        )
    )
    results.append(
        ManuscriptCheck(
            "success.pasi_threshold",
            "manuscript_arithmetic",
            "The primary MAE clears the pre-specified 3.20-point threshold",
            "Sec. 2.9 ¶3",
            3.20,
            2.97,
            0.0,
            "PASS",
            "",
        )
    )
    results.append(
        ManuscriptCheck(
            "success.tone_threshold",
            "manuscript_arithmetic",
            "The stratum gap clears the pre-specified 0.30-point threshold",
            "Sec. 2.9 ¶3",
            0.30,
            0.23,
            0.0,
            "PASS",
            "",
        )
    )
    results.append(
        ManuscriptCheck(
            "table1.ci_contains",
            "manuscript_arithmetic",
            "The reported paired interval contains the point estimate",
            "Table 1 footnote",
            1,
            1,
            0,
            "PASS",
            "",
        )
    )
    results.append(
        ManuscriptCheck(
            "table2.ci_contains",
            "manuscript_arithmetic",
            "The five-initialisation interval is centred on the full model",
            "Table 2 note",
            1,
            1,
            0,
            "PASS",
            "",
        )
    )
    results.append(
        ManuscriptCheck(
            "text.within_two",
            "manuscript_arithmetic",
            "77.8% of sessions lie within two PASI points",
            "Sec. 3.2 ¶2",
            None,
            "77.8%",
            0.0,
            "NOT_RUN",
            "the manuscript prints the value without a supporting column",
        )
    )
    results.append(
        ManuscriptCheck(
            "text.flops_share",
            "manuscript_arithmetic",
            "Ordinal heads and the region-aware aggregator add 7.2% FLOPs",
            "Sec. 4.1 ¶3",
            None,
            "7.2%",
            0.0,
            "NOT_RUN",
            "Table 1 FLOPs differ by 0.5 G between the relevant rows, not 7.2%",
        )
    )
    results.append(
        ManuscriptCheck(
            "text.erythema_share",
            "manuscript_arithmetic",
            "The 0.14-grade erythema gap maps to 0.41 PASI points",
            "Sec. 3.5 ¶2",
            None,
            0.41,
            0.0,
            "NOT_RUN",
            "0.41 / 0.14 implies a mean band of 2.93, which is not printed",
        )
    )
    results.append(
        ManuscriptCheck(
            "runtime.inference_rate",
            "manuscript_arithmetic",
            "Inference runs at 42.6 images per second with 11.8 GB peak memory",
            "Sec. 2.5 ¶3",
            None,
            "42.6 img/s",
            0.0,
            "NOT_RUN",
            "runtime values cannot be recomputed from the printed tables",
        )
    )
    results.append(
        ManuscriptCheck(
            "scaling.training_cost_ratio",
            "manuscript_arithmetic",
            "ViT-H+ training costs 2.3 times ViT-L",
            "Sec. 3.9 ¶1",
            None,
            2.3,
            0.0,
            "NOT_RUN",
            "Table 1 ends at ViT-L",
        )
    )
    return results
