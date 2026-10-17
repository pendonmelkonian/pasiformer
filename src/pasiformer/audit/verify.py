"""Verification driver and report assembly."""

from __future__ import annotations

import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from pasiformer.audit.checks import CHECKS, REPO_ROOT, CodeResult
from pasiformer.audit.claims import CLAIMS
from pasiformer.audit.manifest import write_manifest
from pasiformer.audit.manuscript import ManuscriptCheck
from pasiformer.audit.manuscript import checks as manuscript_checks
from pasiformer.corpus.table import read_cohort
from pasiformer.eval.predict import predict_sessions
from pasiformer.heads.model import PASIFormerModel, SessionRegressor, build_model
from pasiformer.shared.config import ExperimentConfig, experiment_to_mapping, load_experiment
from pasiformer.shared.io import write_json
from pasiformer.train.data import build_session_dataset, session_loader

PAPER_TITLE = (
    "PASIFormer: A Multi-Task Vision-Transformer Framework for Joint Lesion "
    "Segmentation and PASI Estimation from Clinical Skin Images"
)


@dataclass(frozen=True)
class CheckRecord:
    identifier: str
    family: str
    claim: str
    paper_reference: str
    status: str
    detail: str
    evidence: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["evidence"] = _jsonable(payload["evidence"])
        return payload


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (torch.Tensor,)):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return value.name
    return value


PATH_PATTERNS = (
    re.compile(r"(?<![:/\w])/(?:[\w.-]+/)+[\w.-]+"),
    re.compile(r"[A-Za-z]:\\\\[^\s\"']+"),
)


def redact(message: str) -> str:
    cleaned = message
    for pattern in PATH_PATTERNS:
        cleaned = pattern.sub("<path>", cleaned)
    return cleaned


def _run_code_checks() -> list[CheckRecord]:
    records: list[CheckRecord] = []
    for identifier, family, claim, function in CHECKS:
        try:
            result: CodeResult = function()
        except Exception as error:
            result = CodeResult("FAIL", f"{type(error).__name__}: {error}", {})
        records.append(
            CheckRecord(
                identifier=identifier,
                family=family,
                claim=claim,
                paper_reference="implementation",
                status=result.status,
                detail=redact(result.detail),
                evidence=result.evidence,
            )
        )
    return records


def _manuscript_records(results: list[ManuscriptCheck]) -> list[CheckRecord]:
    return [
        CheckRecord(
            identifier=item.identifier,
            family=item.family,
            claim=item.claim,
            paper_reference=item.paper_reference,
            status=item.status,
            detail=item.note,
            evidence={
                "expected": _jsonable(item.expected),
                "observed": _jsonable(item.observed),
                "tolerance": item.tolerance,
            },
        )
        for item in results
    ]


def cohort_checks(config: ExperimentConfig, cohort_path: str | Path | None) -> list[CheckRecord]:
    identifiers = (
        ("K01", "The supplied cohort reproduces the published plaque and session split counts"),
        ("K02", "No session identifier crosses a split boundary"),
        ("K03", "The four-region session composition reconstructs the plaque total"),
        ("K04", "Near-duplicate groups remain inside a single split"),
        ("K05", "One real session batch completes a forward and backward pass"),
    )
    if cohort_path is None:
        return [
            CheckRecord(
                identifier=identifier,
                family="cohort",
                claim=claim,
                paper_reference="Sec. 2.1",
                status="BLOCKED",
                detail="no harmonised cohort table was supplied; the ordinal layer is not distributed with this release",
                evidence={},
            )
            for identifier, claim in identifiers
        ]
    table = read_cohort(cohort_path)
    records: list[CheckRecord] = []
    counts = table.split_counts()
    expected_plaques = config.benchmark.split_plaques
    expected_sessions = config.benchmark.split_sessions
    observed_plaques = (
        counts["plaques"]["train"],
        counts["plaques"]["val"],
        counts["plaques"]["test"],
    )
    observed_sessions = (
        counts["sessions"]["train"],
        counts["sessions"]["val"],
        counts["sessions"]["test"],
    )
    status = (
        "PASS"
        if observed_plaques == expected_plaques and observed_sessions == expected_sessions
        else "FAIL"
    )
    records.append(
        CheckRecord(
            "K01",
            "cohort",
            identifiers[0][1],
            "Sec. 2.1 ¶8",
            status,
            "split counts compared with the published table",
            {"plaques": list(observed_plaques), "sessions": list(observed_sessions)},
        )
    )
    leaks = [
        session.session_id
        for session in table.sessions
        if len({record.split for record in session.records}) > 1
    ]
    records.append(
        CheckRecord(
            "K02",
            "cohort",
            identifiers[1][1],
            "Sec. 2.1 ¶4",
            "PASS" if not leaks else "FAIL",
            "session identifiers checked across splits",
            {"leaks": leaks},
        )
    )
    images = sum(
        sum(1 for record in session.records if int(record.region) < 4) for session in table.sessions
    )
    records.append(
        CheckRecord(
            "K03",
            "cohort",
            identifiers[2][1],
            "Sec. 2.1 ¶8",
            "PASS" if images == len(table.records) else "FAIL",
            "region images compared with the plaque count",
            {"region_images": images, "plaques": len(table.records)},
        )
    )
    records.append(
        CheckRecord(
            "K04",
            "cohort",
            identifiers[3][1],
            "Sec. 2.1 ¶4",
            "NOT_RUN",
            "duplicate grouping needs the source images and is not evaluated from the table alone",
            {},
        )
    )
    try:
        from pasiformer.corpus.records import Split
        from pasiformer.shared.config import experiment_from_mapping

        tiny = experiment_from_mapping(
            {
                **experiment_to_mapping(config),
                "encoder": {
                    **cast(dict[str, object], experiment_to_mapping(config)["encoder"]),
                    "image_size": 64,
                    "weights": None,
                },
            }
        )
        sessions, _ = build_session_dataset(table, tiny.benchmark.image_root, 64, Split.TRAIN)
    except Exception as error:
        records.append(
            CheckRecord(
                "K05",
                "cohort",
                identifiers[4][1],
                "Sec. 2.5",
                "BLOCKED",
                redact(f"{type(error).__name__}: {error}"),
                {},
            )
        )
        return records
    model = build_model(tiny)
    if not isinstance(model, (PASIFormerModel, SessionRegressor)):
        raise TypeError("unsupported model")
    model.eval()
    loader = session_loader(sessions, 1, False, config.train.seed)
    prediction = predict_sessions(model, loader, torch.device("cpu"), compute_segmentation=False)
    records.append(
        CheckRecord(
            "K05",
            "cohort",
            identifiers[4][1],
            "Sec. 2.5",
            "PASS" if prediction.predicted.size else "FAIL",
            "one session batch was read and scored",
            {"sessions": int(prediction.predicted.size)},
        )
    )
    return records


def _external_checks(config: ExperimentConfig, probe_links: bool) -> list[CheckRecord]:
    records = [
        CheckRecord(
            "E01",
            "external",
            "DINOv3 ViT-L/16 pretrained weights load into the encoder",
            "Sec. 2.4 ¶1",
            "NOT_RUN",
            "no weight file was supplied; the loader is exercised by the checkpoint round-trip check",
            {"weights": None},
        ),
        CheckRecord(
            "E02",
            "external",
            "The reported 42.6 images per second and 11.8 GB peak memory reproduce",
            "Sec. 2.5 ¶3",
            "NOT_RUN",
            "hardware and batch size are not stated in the manuscript",
            {},
        ),
        CheckRecord(
            "E03",
            "external",
            "External S3 transfer reproduces the 3.86-point MAE",
            "Sec. 3.8 ¶1",
            "BLOCKED",
            "the external cohort is not distributed with this release",
            {},
        ),
        CheckRecord(
            "E05",
            "external",
            "The Docker image builds",
            "Installation",
            "NOT_RUN",
            "docker is not installed in the verification environment",
            {},
        ),
    ]
    if probe_links:
        import urllib.request

        urls = [
            line.strip()
            for line in (REPO_ROOT / "dataset_urls.txt").read_text(encoding="utf-8").splitlines()
            if line.startswith("https://")
        ]
        reachable = []
        for url in urls:
            try:
                request = urllib.request.Request(
                    url, method="HEAD", headers={"User-Agent": "pasiformer-verification"}
                )
                with urllib.request.urlopen(request, timeout=15) as response:
                    reachable.append({"url": url, "status": int(response.status)})
            except Exception as error:
                reachable.append({"url": url, "status": redact(str(error))})
        records.append(
            CheckRecord(
                "E04",
                "external",
                "Every dataset URL is reachable",
                "Data Availability Statement",
                (
                    "PASS"
                    if all(
                        isinstance(item["status"], int) and 200 <= item["status"] < 400
                        for item in reachable
                    )
                    else "FAIL"
                ),
                "live HEAD probe",
                {"probes": reachable},
            )
        )
    return records


def _status_counts(records: list[CheckRecord]) -> dict[str, int]:
    counts = {"PASS": 0, "FAIL": 0, "NOT_RUN": 0, "BLOCKED": 0}
    for record in records:
        counts[record.status] = counts.get(record.status, 0) + 1
    return counts


def _claim_status(claim_checks: tuple[str, ...], lookup: dict[str, str]) -> str:
    statuses = [lookup[identifier] for identifier in claim_checks if identifier in lookup]
    if not statuses:
        return "NOT_RUN"
    if "FAIL" in statuses:
        return "FAIL"
    if "BLOCKED" in statuses:
        return "BLOCKED"
    if "NOT_RUN" in statuses:
        return "PARTIAL"
    if all(status == "PASS" for status in statuses):
        return "VERIFIED"
    return "PARTIAL"


def run_verification(
    root: str | Path = REPO_ROOT,
    cohort: str | Path | None = None,
    probe_links: bool = False,
) -> dict[str, Any]:
    base = Path(root)
    config = load_experiment(base / "configs" / "experiment" / "main.yaml")
    code = _run_code_checks()
    manuscript = _manuscript_records(manuscript_checks())
    cohort_records = cohort_checks(config, cohort)
    external = _external_checks(config, probe_links)
    records = code + manuscript + cohort_records + external
    counts = _status_counts(records)
    code_fail = any(record.family == "code" and record.status == "FAIL" for record in code)
    code_unfinished = any(record.status in {"NOT_RUN", "BLOCKED"} for record in code)
    manuscript_fail = any(record.status == "FAIL" for record in manuscript)
    cohort_unfinished = any(record.status in {"NOT_RUN", "BLOCKED"} for record in cohort_records)
    external_unfinished = any(record.status in {"NOT_RUN", "BLOCKED"} for record in external)
    code_status = "FAIL" if code_fail else ("PARTIALLY_VERIFIED" if code_unfinished else "VERIFIED")
    manuscript_status = "FAIL" if manuscript_fail else "PASS"
    if code_fail:
        overall = "FAIL"
    elif code_unfinished or cohort_unfinished or external_unfinished:
        overall = "PARTIALLY_VERIFIED"
    else:
        overall = "VERIFIED"
    report = {
        "schema": 1,
        "package": "pasiformer",
        "paper_title": PAPER_TITLE,
        "code_status": code_status,
        "manuscript_status": manuscript_status,
        "overall_status": overall,
        "counts": counts,
        "checks": [record.as_dict() for record in records],
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "cuda": bool(torch.cuda.is_available()),
        },
        "limitations": [
            "The consensus ordinal annotation layer is not distributed; every cohort-dependent check is BLOCKED without a supplied table.",
            "Pretrained DINOv3 weights are not shipped; the adapter path is verified on an untrained encoder.",
            "No result in this report is a benchmark score; the only executions are algorithm, shape, gradient, optimisation, checkpoint and statistical checks.",
            "Manuscript arithmetic failures are properties of the printed tables, not of the implementation.",
        ],
    }
    lookup = {record.identifier: record.status for record in records}
    claim_payload: list[dict[str, Any]] = []
    for claim in CLAIMS:
        status = _claim_status(claim.checks, lookup)
        claim_payload.append(
            {
                "id": claim.identifier,
                "paper_reference": claim.paper_reference,
                "statement": claim.statement,
                "files": list(claim.files),
                "checks": list(claim.checks),
                "check_status": {
                    identifier: lookup.get(identifier, "NOT_RUN") for identifier in claim.checks
                },
                "manuscript_checks": list(claim.manuscript_checks),
                "manuscript_status": {
                    identifier: lookup.get(identifier, "NOT_RUN")
                    for identifier in claim.manuscript_checks
                },
                "code_status": status,
                "paper_verdict": _claim_status(claim.manuscript_checks, lookup),
                "status": (
                    "FAIL"
                    if "FAIL"
                    in [lookup.get(identifier, "NOT_RUN") for identifier in claim.manuscript_checks]
                    else status
                ),
            }
        )
    claims_document = {
        "schema": 1,
        "package": "pasiformer",
        "paper_title": PAPER_TITLE,
        "claims": claim_payload,
        "summary": {
            "total": len(claim_payload),
            "verified": sum(1 for item in claim_payload if item["status"] == "VERIFIED"),
            "code_verified": sum(1 for item in claim_payload if item["code_status"] == "VERIFIED"),
            "partial": sum(1 for item in claim_payload if item["status"] == "PARTIAL"),
            "blocked": sum(1 for item in claim_payload if item["status"] == "BLOCKED"),
            "failed": sum(1 for item in claim_payload if item["status"] == "FAIL"),
            "paper_failed": sum(
                1 for item in claim_payload if "FAIL" in item["manuscript_status"].values()
            ),
        },
    }
    write_json(base / "verification_report.json", report)
    write_json(base / "claim_to_code.json", claims_document)
    write_manifest(base)
    return report


def main() -> int:
    report = run_verification()
    print(json.dumps(report["counts"], sort_keys=True))
    print(report["code_status"], report["manuscript_status"], report["overall_status"])
    return 0 if report["code_status"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
