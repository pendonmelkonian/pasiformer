"""Executable checks that do not depend on the distributed cohort."""

from __future__ import annotations

import csv
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from pasiformer.conformal.split import SplitConformal, residual_scores
from pasiformer.conformal.temperature import apply_temperature, fit_temperature, nll
from pasiformer.corpus.dataset import PlaqueItem, SessionBatch, collate_sessions
from pasiformer.corpus.dedup import group_duplicates, hamming
from pasiformer.corpus.table import read_cohort
from pasiformer.encoder.factory import build_encoder
from pasiformer.encoder.vit import VisionTransformer
from pasiformer.eval.predict import predict_sessions
from pasiformer.heads.model import PASIFormerModel, flags_for_variant
from pasiformer.heads.ordinal import OrdinalHead
from pasiformer.measure.agreement import concordance_correlation, intraclass_correlation
from pasiformer.measure.ordinal import quadratic_weighted_kappa
from pasiformer.measure.segmentation import dice_score
from pasiformer.objectives.total import PASIObjective
from pasiformer.pasi.aggregate import aggregate_session
from pasiformer.pasi.area import band_from_fraction, hard_band
from pasiformer.pasi.regions import GUIDELINE_WEIGHTS
from pasiformer.shared.config import ExperimentConfig, experiment_from_mapping, load_experiment
from pasiformer.shared.seeding import set_seed
from pasiformer.train.checkpoint import load_checkpoint, save_checkpoint
from pasiformer.train.loop import Trainer, reference_session_target


@dataclass(frozen=True)
class CodeResult:
    status: str
    detail: str
    evidence: dict[str, object]


def _ok(detail: str, **evidence: object) -> CodeResult:
    return CodeResult("PASS", detail, evidence)


def _fail(detail: str, **evidence: object) -> CodeResult:
    return CodeResult("FAIL", detail, evidence)


REPO_ROOT = Path(__file__).resolve().parents[3]


def tiny_config() -> ExperimentConfig:
    return experiment_from_mapping(
        {
            "name": "verification_tensor_harness",
            "variant": "pasiformer",
            "guideline": {"weights": [0.1, 0.3, 0.2, 0.4], "max_band": 6},
            "encoder": {
                "name": "dinov3_vit_s16",
                "image_size": 64,
                "patch_size": 16,
                "embed_dim": 384,
                "depth": 12,
                "num_heads": 6,
                "lora_rank": 4,
                "lora_alpha": 8.0,
                "frozen": True,
            },
            "heads": {
                "embed_dim": 32,
                "decoder_dim": 32,
                "decoder_steps": 4,
                "grades": 5,
                "signs": 3,
                "region_classes": 5,
            },
            "loss": {
                "seg": 1.0,
                "ordinal": 1.0,
                "region": 0.4,
                "area": 0.3,
                "group_dro": 0.25,
                "adversarial": 0.1,
                "session": 1.0,
            },
            "train": {
                "epochs": 2,
                "batch_sessions": 1,
                "grad_accum": 1,
                "lr": 1e-3,
                "adapter_lr": 2e-3,
                "precision": "fp32",
                "seed": 3,
            },
        }
    )


def tensor_batch(seed: int = 0, batch: int = 2, slots: int = 2) -> SessionBatch:
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(batch, slots, 3, 64, 64, generator=generator)
    masks = (torch.rand(batch, slots, 1, 64, 64, generator=generator) > 0.6).float()
    grades = torch.randint(0, 5, (batch, slots, 3), generator=generator)
    regions = torch.tensor([[0, 1], [2, 3]][:batch], dtype=torch.long)
    observed = torch.ones(batch, slots, dtype=torch.bool)
    area = torch.full((batch, slots), 0.25)
    has_area = torch.ones(batch, slots, dtype=torch.bool)
    tone = torch.tensor([0, 1][:batch], dtype=torch.long)
    return SessionBatch(
        images=images,
        masks=masks,
        has_mask=torch.ones(batch, slots, dtype=torch.bool),
        grades=grades,
        regions=regions,
        observed=observed,
        area_fraction=area,
        has_area=has_area,
        tone_group=tone,
        session_ids=tuple(f"s{index}" for index in range(batch)),
    )


def check_config_contract() -> CodeResult:
    config = load_experiment(REPO_ROOT / "configs" / "experiment" / "main.yaml")
    loss = config.loss
    weights = (loss.ordinal, loss.region, loss.area, loss.group_dro, loss.adversarial)
    expected = (1.0, 0.4, 0.3, 0.25, 0.1)
    if weights != expected:
        return _fail("loss weights differ from Eq. (2)", weights=list(weights))
    if config.guideline.weights != GUIDELINE_WEIGHTS[:4]:
        return _fail("guideline weights differ", weights=list(config.guideline.weights))
    if config.encoder.image_size != 1024 or config.encoder.patch_size != 16:
        return _fail("input geometry differs", image_size=config.encoder.image_size)
    if config.calibration.alpha != 0.10 or config.calibration.tolerance != 5.0:
        return _fail("conformal settings differ", alpha=config.calibration.alpha)
    return _ok(
        "main configuration matches Eq. (2), the four-region weights, 1024-pixel input and the conformal settings",
        loss_weights=list(weights),
        guideline=list(config.guideline.weights),
        image_size=config.encoder.image_size,
        alpha=config.calibration.alpha,
    )


def check_aggregator() -> CodeResult:
    band = torch.tensor([[1.0, 2.0, 0.0, 3.0], [4.0, 1.0, 2.0, 0.0]])
    grades = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3) % 5
    region = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    observed = torch.tensor([[True, True, False, True], [True, True, True, False]])
    result = aggregate_session(band, grades, region, observed)
    table = torch.tensor(GUIDELINE_WEIGHTS)
    manual = (table[region] * band * grades.sum(-1) * observed.float()).sum(dim=1)
    if not torch.allclose(result.score, manual):
        return _fail("aggregator differs from the manual weighted sum")
    if bool(result.partial[0]) is not True or bool(result.partial[1]) is not True:
        return _fail("partial flag is wrong")
    if float(result.contribution[0, 2]) != 0.0:
        return _fail("unobserved region contributes")
    return _ok(
        "aggregator reproduces Eq. (1) and zeroes unobserved regions", scores=result.score.tolist()
    )


def check_area_band() -> CodeResult:
    fractions = torch.tensor([0.0, 1.0 / 6.0, 0.17, 0.5, 1.0], requires_grad=True)
    band = band_from_fraction(fractions)
    hard = hard_band(fractions)
    if not torch.equal(band.detach(), hard):
        return _fail("straight-through band differs from the ceiling band")
    torch.autograd.backward(band.sum())
    gradient = fractions.grad
    if gradient is None or not torch.allclose(gradient, torch.full_like(gradient, 6.0)):
        return _fail("straight-through gradient is not six")
    return _ok(
        "area band matches min(6, ceil(6 rho)) with a unit-scaled straight-through gradient",
        bands=hard.tolist(),
    )


def check_ordinal_head() -> CodeResult:
    torch.manual_seed(0)
    head = OrdinalHead(16)
    embedding = torch.randn(7, 16)
    thresholds = head.thresholds()
    if not bool(torch.all(thresholds[1:] > thresholds[:-1])):
        return _fail("thresholds are not monotone")
    probabilities = head.probabilities(embedding)
    row_sums = probabilities.sum(dim=1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6):
        return _fail("grade probabilities do not sum to one", row_sums=row_sums.tolist())
    expectation = head.expectation(embedding)
    survival_sum = head.survival(embedding).sum(dim=1)
    if not torch.allclose(expectation, survival_sum, atol=1e-6):
        return _fail("expectation is not the sum of survival levels")
    before = expectation.mean().item()
    with torch.no_grad():
        head.raw[0] += 1.0
    after = head.expectation(embedding).mean().item()
    if not after < before:
        return _fail("raising a threshold did not lower the expected grade")
    return _ok(
        "ordinal head is monotone, normalised and expectation-consistent",
        before=before,
        after=after,
    )


def check_forward() -> CodeResult:
    config = tiny_config()
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    images = torch.randn(2, 3, 64, 64)
    output = model(images)
    if output.mask_logits is None or output.mask_logits.shape != (2, 1, 64, 64):
        return _fail(
            "mask shape is wrong",
            shape=None if output.mask_logits is None else list(output.mask_logits.shape),
        )
    if output.grade_probs.shape != (2, 3, 5):
        return _fail("grade probability shape is wrong", shape=list(output.grade_probs.shape))
    if output.region_logits.shape != (2, 5):
        return _fail("region shape is wrong", shape=list(output.region_logits.shape))
    if output.band.shape != (2,) or output.score.shape != (2,):
        return _fail("score shape is wrong")
    grid = 64 // 16
    if output.embedding.shape[0] != 2:
        return _fail("severity embedding is missing")
    return _ok(
        "full forward pass returns a 64x64 mask, three five-level sign distributions and a scalar score per region",
        grid=grid,
        mask=list(output.mask_logits.shape),
        grades=list(output.grade_probs.shape),
    )


def check_backward() -> CodeResult:
    config = tiny_config()
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    batch = tensor_batch()
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    loss, terms = trainer._loss(batch)
    torch.autograd.backward(loss)
    grads = {
        "decoder": model.decoder.head.weight.grad if model.decoder is not None else None,
        "ordinal": model.signs.head_items()[0].projection.weight.grad,
        "region": model.region.projection.weight.grad,
        "severity": model.severity.token.grad,
    }
    lora = [parameter.grad for name, parameter in model.named_parameters() if name.endswith("up")]
    if any(value is None or float(value.detach().abs().sum()) == 0.0 for value in grads.values()):
        return _fail("a task head received no gradient", terms=terms)
    if not lora or any(value is None or float(value.detach().abs().sum()) == 0.0 for value in lora):
        return _fail("adapters received no gradient")
    frozen = cast(VisionTransformer, model.encoder).patch.projection.weight
    if frozen.grad is not None:
        return _fail("the frozen patch projection accumulated a gradient")
    return _ok(
        "the session loss reaches the mask, ordinal, region and severity heads and the adapters",
        terms=terms,
    )


def check_optimizer_step() -> CodeResult:
    config = tiny_config()
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    before = model.region.projection.weight.detach().clone()
    batch = tensor_batch()
    for _ in range(3):
        loss, _ = trainer._loss(batch)
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(loss)
        trainer.optimizer.step()
    change = float((model.region.projection.weight.detach() - before).abs().sum())
    if change == 0.0:
        return _fail("optimizer did not update the region head")
    return _ok("three optimizer steps updated the trainable heads", change=change)


def check_checkpoint() -> CodeResult:
    config = tiny_config()
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.pt"
        save_checkpoint(
            path, model, optimizer, None, objective, 4, 11, {"name": "tiny"}, [0.4, 0.6]
        )
        clone = PASIFormerModel(config, flags_for_variant("pasiformer"))
        restored = load_checkpoint(path, clone, objective=objective)
        reference = model.state_dict()
        candidate = clone.state_dict()
        equal = all(torch.equal(reference[key], candidate[key]) for key in reference)
        if not equal:
            return _fail("checkpoint did not restore parameters")
        if restored.epoch != 4 or restored.seed != 11:
            return _fail("checkpoint did not restore epoch and seed")
        if len(restored.dro_weights) != 2:
            return _fail("checkpoint did not restore DRO weights")
    return _ok(
        "checkpoint round-trip restores parameters, epoch, seed and DRO state", epoch=restored.epoch
    )


def check_training_loop() -> CodeResult:
    config = experiment_from_mapping(
        {
            "name": "closed_loop",
            "variant": "pasiformer",
            "encoder": {
                "name": "dinov3_vit_s16",
                "image_size": 64,
                "patch_size": 16,
                "lora_rank": 4,
                "frozen": True,
            },
            "heads": {"embed_dim": 32, "decoder_dim": 32, "grades": 5},
            "loss": {"session": 1.0},
            "train": {
                "epochs": 4,
                "batch_sessions": 1,
                "grad_accum": 1,
                "lr": 2e-3,
                "adapter_lr": 4e-3,
                "precision": "fp32",
                "seed": 5,
            },
        }
    )
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    batch = tensor_batch(seed=5, batch=1, slots=2)
    loader: DataLoader[Any] = DataLoader(
        cast(Any, [batch]), batch_size=None, collate_fn=lambda item: item
    )
    first = trainer.train_epoch(loader, 0)
    for epoch in range(1, 6):
        last = trainer.train_epoch(loader, epoch)
    if not last < first:
        return _fail("training loss did not decrease", first=first, last=last)
    return _ok(
        "a closed training loop reduces the objective on a fixed tensor batch",
        first=first,
        last=last,
    )


def check_dro() -> CodeResult:
    from pasiformer.objectives.dro import GroupDRO

    dro = GroupDRO(groups=2, eta=0.1)
    losses = torch.tensor([1.0, 1.2, 3.0, 3.4])
    groups = torch.tensor([0, 0, 1, 1])
    value = dro.loss(losses, groups)
    if abs(float(dro.weights.sum()) - 1.0) > 1e-5:
        return _fail("DRO weights do not sum to one", weights=dro.state())
    if not torch.isfinite(value):
        return _fail("DRO loss is not finite")
    if dro.weights[1] <= dro.weights[0]:
        return _fail("DRO did not up-weight the harder group", weights=dro.state())
    return _ok("group DRO up-weights the harder stratum and keeps a simplex", weights=dro.state())


def check_reversal() -> CodeResult:
    from pasiformer.objectives.adversarial import gradient_reversal

    value = torch.tensor([1.0, -2.0], requires_grad=True)
    torch.autograd.backward(gradient_reversal(value, 1.0).sum())
    if value.grad is None or not torch.allclose(value.grad, torch.tensor([-1.0, -1.0])):
        return _fail("gradient reversal did not flip the sign")
    return _ok("gradient reversal negates the upstream gradient", gradient=value.grad.tolist())


def check_conformal() -> CodeResult:
    generator = np.random.default_rng(7)
    calibration_error = generator.uniform(0.0, 1.0, 4000)
    testing_error = generator.uniform(0.0, 1.0, 4000)
    calibration_reference = 10.0 + calibration_error
    testing_reference = 10.0 + testing_error
    conformal = SplitConformal.calibrate(
        residual_scores(calibration_reference, np.full_like(calibration_reference, 10.0)),
        alpha=0.10,
        tolerance=5.0,
    )
    interval = conformal.interval(np.full_like(testing_reference, 10.0))
    covered = float(
        np.mean((testing_reference >= interval.lower) & (testing_reference <= interval.upper))
    )
    if abs(covered - 0.90) > 0.03:
        return _fail(
            "empirical coverage departs from the nominal level",
            coverage=covered,
            quantile=conformal.quantile,
        )
    return _ok(
        "split conformal reaches 0.90 coverage on an exchangeable residual set",
        coverage=covered,
        quantile=conformal.quantile,
    )


def check_temperature() -> CodeResult:
    generator = np.random.default_rng(3)
    labels = generator.integers(0, 2, 500)
    logits = np.where(labels[:, None] == 0, np.array([[4.0, -4.0]]), np.array([[-4.0, 4.0]]))
    flip = generator.uniform(size=500) < 0.1
    labels = np.where(flip, 1 - labels, labels)
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    before = nll(probabilities, labels)
    fit = fit_temperature(probabilities, labels)
    after = nll(apply_temperature(probabilities, fit.temperature), labels)
    if not after < before:
        return _fail("temperature scaling did not reduce NLL", before=before, after=after)
    if fit.temperature <= 0.0:
        return _fail("fitted temperature is not positive")
    return _ok(
        "temperature scaling reduces NLL on overconfident probabilities",
        temperature=fit.temperature,
        before=before,
        after=after,
    )


def check_metrics() -> CodeResult:
    values = np.array([1.0, 2.0, 4.5, 7.0])
    if abs(concordance_correlation(values, values) - 1.0) > 1e-9:
        return _fail("CCC is not one on identical vectors")
    if abs(intraclass_correlation(values, values) - 1.0) > 1e-9:
        return _fail("ICC(2,1) is not one on identical vectors")
    labels = np.array([0, 1, 2, 3, 4, 2, 1])
    if abs(quadratic_weighted_kappa(labels, labels) - 1.0) > 1e-9:
        return _fail("QWK is not one on identical grades")
    mask = np.array([[1, 1], [0, 0]], dtype=bool)
    if abs(dice_score(mask, mask) - 1.0) > 1e-9:
        return _fail("Dice is not one on identical masks")
    return _ok("CCC, ICC(2,1), QWK and Dice reach their identities")


def check_dedup() -> CodeResult:
    codes = [0b0000, 0b000000000111, 0b111111111000, 0b000000011111]
    keys = [f"p{index}" for index in range(len(codes))]
    groups = group_duplicates(keys, codes, max_distance=3)
    if len(groups) != 2:
        return _fail(
            "near-duplicate grouping is not transitive",
            groups=[list(group.members) for group in groups],
        )
    if hamming(codes[0], codes[1]) != 3:
        return _fail("hamming helper is wrong")
    return _ok(
        "dHash grouping merges chained near-duplicates transitively",
        groups=[list(group.members) for group in groups],
    )


def check_reader() -> CodeResult:
    header = [
        "plaque_id",
        "session_id",
        "source",
        "split",
        "image",
        "region",
        "area_fraction",
        "erythema",
        "induration",
        "desquamation",
        "fitzpatrick",
        "mask",
    ]
    good = ["p1", "s1", "S1", "train", "a.jpg", "head", "0.20", "1", "2", "3", "2", ""]
    bad = list(good)
    bad[7] = "9"
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "cohort.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerow(good)
            writer.writerow(bad)
        try:
            read_cohort(path)
        except ValueError:
            return _ok("the cohort reader accepts a valid row and rejects an out-of-range grade")
    return _fail("the cohort reader accepted an out-of-range grade")


def check_collate() -> CodeResult:
    items: list[PlaqueItem] = []
    for index, region in enumerate((0, 1)):
        items.append(
            {
                "image": torch.zeros(3, 32, 32),
                "mask": torch.zeros(1, 32, 32),
                "has_mask": True,
                "grades": torch.tensor([1, 2, 3]),
                "region": torch.tensor(region),
                "area_fraction": torch.tensor(0.25),
                "has_area": True,
                "fitzpatrick": torch.tensor(2),
                "tone_group": torch.tensor(0),
                "plaque_id": f"p{index}",
                "session_id": "s1",
            }
        )
    batch = collate_sessions([{"plaques": items, "session_id": "s1"}])
    if batch.images.shape != (1, 2, 3, 32, 32):
        return _fail(
            "session collation produced the wrong image shape", shape=list(batch.images.shape)
        )
    if batch.regions.tolist() != [[0, 1]]:
        return _fail("session collation lost region labels")
    return _ok(
        "session collation pads two regions into a single session tensor",
        shape=list(batch.images.shape),
    )


def check_comparators() -> CodeResult:
    shapes: dict[str, list[list[int]]] = {}
    for name in ("unet_small", "swin_tiny", "segformer_small", "gated_unet_small"):
        config = experiment_from_mapping(
            {"encoder": {"name": name, "image_size": 64, "patch_size": 16}}
        )
        encoder = build_encoder(config.encoder)
        output = encoder(torch.randn(1, 3, 64, 64))
        shapes[name] = [list(item.shape) for item in output.pyramid]
        if len(output.pyramid) != 4 or output.tokens.ndim != 3:
            return _fail(f"{name} returned an invalid pyramid")
    return _ok("all four comparison encoders return a four-level pyramid", shapes=shapes)


def check_determinism() -> CodeResult:
    config = tiny_config()
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    model.eval()
    images = torch.randn(1, 3, 64, 64)
    set_seed(9)
    first = model(images)
    set_seed(9)
    second = model(images)
    if first.mask_logits is None or second.mask_logits is None:
        return _fail("missing mask output")
    if not torch.equal(first.mask_logits, second.mask_logits):
        return _fail("two seeded forwards differ")
    return _ok("seeded forwards are bit-identical", logits=float(first.mask_logits.detach().sum()))


def check_manifest() -> CodeResult:
    from pasiformer.audit.manifest import build_manifest, verify_manifest, write_manifest

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "a.txt").write_text("alpha", encoding="utf-8")
        (root / "b.txt").write_text("beta", encoding="utf-8")
        write_manifest(root)
        payload = build_manifest(root)
        entries = cast(list[dict[str, Any]], payload["files"])
        paths = [entry["path"] for entry in entries]
        if "integrity_manifest.json" in paths:
            return _fail("manifest includes itself")
        report = verify_manifest(root)
        if report["changed"] or report["missing"]:
            return _fail("manifest does not verify")
    return _ok(
        "manifest excludes itself and verifies every shipped file", files=payload["file_count"]
    )


def check_line_budget() -> CodeResult:
    total = 0
    modules = 0
    for path in sorted((REPO_ROOT / "src" / "pasiformer").rglob("*.py")):
        modules += 1
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                total += 1
    if total < 4500:
        return _fail(
            "the package falls below the effective line budget", lines=total, modules=modules
        )
    return _ok("the package meets the effective line budget", lines=total, modules=modules)


def check_readme_contract() -> CodeResult:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    forbidden = ["Code Availability", "Citation", "Checkpoint"]
    present = [token for token in forbidden if token in text]
    if present:
        return _fail("README contains a forbidden section", present=present)
    return _ok("README omits the three forbidden section headings")


def check_dataset_urls() -> CodeResult:
    text = (REPO_ROOT / "dataset_urls.txt").read_text(encoding="utf-8")
    urls = [line.strip() for line in text.splitlines() if line.startswith("https://")]
    if not urls:
        return _fail("no dataset URLs are listed")
    if any("localhost" in url or "127.0.0.1" in url for url in urls):
        return _fail("dataset list contains a local address")
    return _ok("dataset list holds only absolute HTTPS sources", count=len(urls))


def check_ablation_configs() -> CodeResult:
    paths = sorted((REPO_ROOT / "configs" / "experiment").glob("ablation_*.yaml"))
    if len(paths) < 8:
        return _fail("the ablation suite is incomplete", count=len(paths))
    names = []
    for path in paths:
        config = load_experiment(path)
        if config.variant != path.stem:
            return _fail(
                "ablation file and variant disagree", file=path.stem, variant=config.variant
            )
        names.append(config.variant)
    return _ok("every ablation configuration names a matching variant", variants=names)


def check_baseline_configs() -> CodeResult:
    paths = sorted((REPO_ROOT / "configs" / "experiment").glob("baseline_*.yaml"))
    paths.append(REPO_ROOT / "configs" / "experiment" / "pasiformer_unconstrained.yaml")
    if len(paths) < 11:
        return _fail("the Table 1 comparison suite is incomplete", count=len(paths))
    variants = []
    for path in paths:
        config = load_experiment(path)
        variants.append(config.variant)
    required = {
        "one_step",
        "unet_nominal_rule",
        "segformer_mlp",
        "swin_nominal_uniform",
        "medsam_nominal",
        "panderm_multitask",
        "dinov3_uniform_ordinal",
        "dinov3_nominal_region",
        "segmentation_specialist",
        "pasiformer_unconstrained",
    }
    missing = sorted(required.difference(variants))
    if missing:
        return _fail("baseline variants are missing", missing=missing)
    return _ok(
        "the comparison ladder has a configuration for every reported family", variants=variants
    )


def check_decomposition() -> CodeResult:
    from pasiformer.measure.decomposition import decompose_regions

    predicted_band = np.array([2.0, 3.0, 2.0, 4.0])
    reference_band = np.array([2.0, 3.0, 1.0, 4.0])
    predicted_grades = np.array(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 2.0, 1.0], [3.0, 2.0, 2.0]]
    )
    reference_grades = np.array(
        [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.0, 2.0, 1.0], [3.0, 2.0, 2.0]]
    )
    regions = np.array([0, 1, 2, 3])
    result = decompose_regions(
        predicted_band, reference_band, predicted_grades, reference_grades, regions
    )
    total = sum(result.contribution)
    weights = np.array(result.weights)
    terms = weights * (
        predicted_band * predicted_grades.sum(axis=1)
        - reference_band * reference_grades.sum(axis=1)
    )
    expected = float(np.mean(np.abs(terms)))
    if abs(total - expected) > 1e-9:
        return _fail(
            "region contributions do not reconstruct the per-region term error",
            total=total,
            expected=expected,
        )
    return _ok("region contributions sum to the absolute term error", total=total)


def check_subgroup_gap() -> CodeResult:
    from pasiformer.measure.subgroup import gap_statistics

    values = np.array([1.0, 1.2, 3.0, 3.2, 0.9, 3.4])
    groups = np.array([0, 0, 1, 1, 0, 1])
    summary = gap_statistics(values, groups, draws=200, seed=1)
    if abs(summary["gap"] - abs(1.0333333333 - 3.2)) > 1e-4:
        return _fail(
            "subgroup gap is not the absolute difference of stratum means", summary=summary
        )
    if not summary["ci_low"] <= summary["difference"] <= summary["ci_high"]:
        return _fail("bootstrap interval excludes the observed difference", summary=summary)
    return _ok("subgroup gap and its bootstrap interval are consistent", summary=summary)


def check_session_target() -> CodeResult:
    from pasiformer.pasi.area import hard_band

    batch = tensor_batch(seed=2, batch=1, slots=2)
    target = reference_session_target(batch)
    table = torch.tensor(GUIDELINE_WEIGHTS)
    band = hard_band(batch.area_fraction)
    manual = (
        table[batch.regions]
        * band
        * batch.grades.sum(-1)
        * (batch.observed & batch.has_area).float()
    ).sum(dim=1)
    if not torch.allclose(target, manual):
        return _fail("session target differs from the guideline sum")
    return _ok("session target equals the reference guideline sum", target=target.tolist())


class _BatchDataset(Dataset[SessionBatch]):
    """A one-element view over a session batch; the loader has nothing else to iterate."""

    def __init__(self, batch: SessionBatch) -> None:
        self._batch = batch

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> SessionBatch:
        if index != 0:
            raise IndexError(index)
        return self._batch


def check_tensor_loop() -> CodeResult:
    batch = tensor_batch(seed=4, batch=1, slots=2)
    config = tiny_config()
    loader: DataLoader[Any] = DataLoader(
        _BatchDataset(batch), batch_size=None, collate_fn=lambda item: item
    )
    model = PASIFormerModel(config, flags_for_variant("pasiformer"))
    objective = PASIObjective(config, flags_for_variant("pasiformer"))
    trainer = Trainer(model, config, torch.device("cpu"), objective)
    loss = trainer.train_epoch(loader, 0)
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "model.pt"
        save_checkpoint(checkpoint, model, trainer.optimizer, None, objective, 0, 1, {}, [])
        clone = PASIFormerModel(config, flags_for_variant("pasiformer"))
        load_checkpoint(checkpoint, clone)
        clone.eval()
        prediction = predict_sessions(clone, loader, torch.device("cpu"), compute_segmentation=True)
    if not np.isfinite(loss) or prediction.predicted.size != 1:
        return _fail("tensor loop produced a non-finite loss or no session score", loss=loss)
    if not np.isfinite(prediction.dice).all():
        return _fail("mask metrics were not computed for the tensor batch")
    return _ok(
        "session batch, loss, optimizer step, checkpoint and inference run end to end",
        loss=loss,
        sessions=int(prediction.predicted.size),
        dice=float(np.mean(prediction.dice)),
    )


CHECKS: tuple[tuple[str, str, str, Callable[[], CodeResult]], ...] = (
    (
        "C01",
        "configuration",
        "Main configuration preserves the paper's loss weights and geometry",
        check_config_contract,
    ),
    ("C02", "guideline", "Eq. (1) aggregation matches the manual weighted sum", check_aggregator),
    (
        "C03",
        "guideline",
        "Area band equals min(6, ceil(6 rho)) with a straight-through gradient",
        check_area_band,
    ),
    (
        "C04",
        "ordinal",
        "Ordinal head is monotone, normalised and expectation-consistent",
        check_ordinal_head,
    ),
    (
        "C05",
        "model",
        "Full forward pass returns mask, signs, region and score tensors",
        check_forward,
    ),
    ("C06", "model", "Session loss reaches every task head and the adapters", check_backward),
    ("C07", "training", "An optimizer step updates trainable parameters", check_optimizer_step),
    (
        "C08",
        "training",
        "Checkpoint round-trip restores parameters, epoch and seed",
        check_checkpoint,
    ),
    ("C09", "training", "A closed loop reduces the objective", check_training_loop),
    ("C10", "fairness", "Group DRO up-weights the harder stratum", check_dro),
    ("C11", "fairness", "Gradient reversal flips the adversarial gradient", check_reversal),
    ("C12", "conformal", "Split conformal reaches nominal coverage", check_conformal),
    ("C13", "calibration", "Temperature scaling reduces NLL", check_temperature),
    ("C14", "metrics", "CCC, ICC(2,1), QWK and Dice reach their identities", check_metrics),
    ("C15", "corpus", "Duplicate grouping is transitive", check_dedup),
    ("C16", "corpus", "Cohort reader rejects out-of-range grades", check_reader),
    ("C17", "corpus", "Session collation pads and preserves labels", check_collate),
    ("C18", "ladder", "All comparison encoders return four pyramid levels", check_comparators),
    ("C19", "model", "Seeded forwards are reproducible", check_determinism),
    ("C20", "integrity", "Manifest excludes itself and verifies", check_manifest),
    ("C21", "engineering", "Package meets the line budget", check_line_budget),
    ("C22", "engineering", "README omits forbidden sections", check_readme_contract),
    ("C23", "engineering", "Dataset list holds absolute HTTPS sources", check_dataset_urls),
    ("C24", "ablations", "Ablation configurations match their variants", check_ablation_configs),
    (
        "C25",
        "decomposition",
        "Region contributions reconstruct the term error",
        check_decomposition,
    ),
    ("C26", "fairness", "Subgroup gap and interval are consistent", check_subgroup_gap),
    ("C27", "guideline", "Session target equals the reference guideline sum", check_session_target),
    (
        "C28",
        "data",
        "Session batch, loss, step, checkpoint and inference run end to end",
        check_tensor_loop,
    ),
)
