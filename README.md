# PASIFormer

PASIFormer estimates the Psoriasis Area and Severity Index from clinical skin photographs by constructing the guideline function rather than regressing its scalar value. A frozen DINOv3 ViT-L/16 encoder with low-rank adapters feeds four task heads: a plaque mask decoder, a region classifier, a shared severity token and three ordinal sign heads. The predicted mask yields the area fraction, the fraction is binned into the 0-6 guideline band with a straight-through estimator, and a differentiable aggregator applies the four region weights of Eq. (1). Sessions with fewer than four observed regions return a partial score instead of imputing the missing region.

Training combines the mask, ordinal, region, area, skin-tone group-robust and tone-adversarial terms. Inference adds temperature scaling and a split conformal interval calibrated on the validation sessions, with an abstention flag when the interval exceeds the 5.0-point clinical tolerance. Evaluation is reported at the level of the whole-patient score, the four regions, the three signs and the two Fitzpatrick strata.

## Installation

Python 3.11 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Conda:

```bash
conda env create -f environment.yml
conda activate pasiformer
pip install -e .
```

Docker:

```bash
docker build -t pasiformer .
docker run --rm -it pasiformer --help
```

## Data

The release does not redistribute images or the consensus ordinal layer. The benchmark is assembled from the custodians below; `dataset_urls.txt` lists only endpoints that were reachable and matched their described content when checked. S2 is described in Sec. 2.1 but is not named in the manuscript, so it is not given a URL.

| Source | Role | Access | Licence |
| --- | --- | --- | --- |
| S1 Skin Condition Image Network | ordinal layer, 2,204 images | https://github.com/google-research-datasets/scin | CC BY 4.0 |
| S2 dermatologist-bordered area collection | guideline area reference, 406 images | not named in the manuscript | not stated |
| S3 Fitzpatrick17k psoriasis class | tone span and external transfer, 1,332 images | https://github.com/mattgroh/fitzpatrick17k | CC BY-NC 4.0 |
| ISIC 2018 boundary set | mask transfer probe, 2,594 images | https://challenge.isic-archive.com/data/ | CC BY-NC 4.0 |
| PH2 | mask transfer probe, 200 images | https://www.fc.up.pt/addi/ph2%20database.html | CC BY-NC-SA 4.0 |

HAM10000 is the source collection behind the ISIC 2018 boundary set; its Dataverse landing page answered a bot challenge during the link check, so no separate URL is listed.

The cohort table expected by the code has the columns listed in `configs/benchmark/cohort.yaml`. Paths are relative to `--image-root`; absolute paths and `..` are rejected. A minimal row is:

```csv
plaque_id,session_id,source,split,image,mask,region,area_fraction,erythema,induration,desquamation,fitzpatrick
p0001,s0042,S1,test,test/cases/p0001.png,test/masks/p0001.png,lower,0.37,3,2,2,5
```

`area_fraction` may be empty for plaques whose viewing angle does not support a fraction; the area loss and the area term are then masked, while mask and sign supervision remain. `region` may be `unknown`, which removes the plaque from region supervision and from any session weight.

Validate a table before training:

```bash
python -m pasiformer.cli.cohort --cohort cohorts/pasi_harm.csv --output runs/cohort_summary.json
```

The table is checked for duplicate identifiers, duplicate observed regions inside a session, sessions that span splits, absolute paths, grades outside 0-4, fractions outside 0-1, and Fitzpatrick types outside 1-6.

## Training

The main configuration uses 1024-pixel inputs, 16-pixel patches, a 64 by 64 token grid, four decoder steps, a 256-dimensional severity embedding, five grades per sign, and the loss weights of Eq. (2): 1.0, 1.0, 0.4, 0.3, 0.25 and 0.1 for the segmentation, ordinal, region, area, group-robust and adversarial terms.

```bash
python -m pasiformer.cli.train \
  --experiment configs/experiment/main.yaml \
  --cohort cohorts/pasi_harm.csv \
  --image-root /path/to/images \
  --output runs
```

Launch script:

```bash
bash scripts/launch_train.sh configs/experiment/main.yaml cohorts/pasi_harm.csv /path/to/images
```

The manuscript does not report epochs, session batch size, gradient accumulation, learning rate, weight decay or warmup. Those values in `configs/experiment/main.yaml` are labelled `engineering_default` in its `provenance` block: 30 epochs, 4 sessions per device, accumulation 8, base learning rate 2e-4, adapter learning rate 5e-4, weight decay 0.01, 5% warmup, gradient clipping 1.0 and bf16. The effective session batch is 32 on one device. They are not presented as manuscript values. The five independent initialisations of Table 2 are `train.seeds: [0, 1, 2, 3, 4]`.

Encoder weights are optional and are never downloaded by the code. To use a DINOv3 state dictionary, convert it to this repository's key layout and pass `encoder.weights=/path/to/weights.pt`. Without it the encoder is randomly initialised and every result is an untrained diagnostic, not a benchmark result.

The Table 1 comparison families have one configuration each in `configs/experiment/baseline_*.yaml`, plus `pasiformer_unconstrained.yaml` for the arm without the skin-tone group term.

Ablations:

```bash
for cfg in configs/experiment/ablation_*.yaml; do
  python -m pasiformer.cli.train --experiment "$cfg" --cohort cohorts/pasi_harm.csv --image-root /path/to/images --output runs
done
```

## Evaluation

```bash
python -m pasiformer.cli.evaluate \
  --experiment configs/experiment/main.yaml \
  --cohort cohorts/pasi_harm.csv \
  --image-root /path/to/images \
  --checkpoint runs/main/epoch_0029.pt \
  --split test \
  --output runs/eval
```

The report contains whole-patient agreement (MAE, RMSE, Lin's CCC, ICC(2,1), within-one and within-two rates, Bland-Altman bias and limits), plaque metrics (Dice, IoU, boundary F1 at a two-pixel tolerance, 95th-percentile Hausdorff distance), per-sign ordinal metrics (grade MAE, quadratic weighted kappa, within-one accuracy, per-grade recall, 5 by 5 confusion matrix), calibration (ECE, NLL, Brier), conformal coverage and width, abstention, selective risk, the region decomposition, the two Fitzpatrick strata, and the three severity strata.

External transfer uses the same command with `--split external`. The code does not tune anything on that split.

`configs/experiment/supplementary_transfer.yaml`, `supplementary_scaling.yaml` and `supplementary_calibration.yaml` cover the cross-source, encoder-scaling and calibration families. `configs/experiment/_smoke.yaml` exists only for the unit-test loop; it is not a reporting configuration.

## Compute

The manuscript reports 42.6 images per second and 11.8 GB peak memory on one device for the proposed model, and 27.4 GPU-hours for training. It does not state the GPU model, the batch size used for the throughput figure, or the storage footprint. Those values are not reproducible from the printed text alone and the verification report marks them `NOT_RUN`.

For orientation only, a 1024-pixel input with batch 32 occupies roughly 0.4 GB for the images and 1.4 GB for the ViT token stream at width 1024. The four decoder stages hold about 0.12 GB per sample at their output resolutions, so 32 samples need about 3.8 GB before backward activations. A device with at least 24 GB is a reasonable starting point. This arithmetic is an estimate, not a measurement.

## Verification

```bash
python -m pasiformer.cli.verify --root .
```

The driver executes the algorithm, shape, gradient, optimizer, checkpoint, statistical and configuration checks, then writes `verification_report.json`, `claim_to_code.json` and `integrity_manifest.json`. Every check is `PASS`, `FAIL`, `NOT_RUN` or `BLOCKED`. Cohort-dependent checks stay `BLOCKED` until a table is supplied with `--cohort`; pretrained-weight and runtime claims stay `NOT_RUN` because neither the weights nor the hardware description are part of this release. Manuscript arithmetic failures describe inconsistencies inside the printed tables and are kept as failures rather than adjusted in code.

The test suite is:

```bash
pytest -q
```

## Implementation notes

- Eq. (2) prints six terms and does not include a whole-patient agreement term, while Sec. 2.4 and Algorithm 1 state that the aggregator back-propagates the patient residual into the mask and sign heads. `loss.session` adds that term with weight 1.0 so the stated gradient path exists; the six printed terms keep their printed weights. This is the only added objective term.
- The ordinal head uses the cumulative-link construction with four strictly increasing thresholds, a shared projection and a survival function `sigmoid(z - b_k)`. The expected grade is the sum of the four survival levels, which makes the aggregator differentiable in the sign heads.
- The decoder consumes the last four encoder blocks because the four upsampling steps each need a feature level; the manuscript names the last three blocks and four decoder steps. The fourth level is the deepest block and the other three are its skips.
- The manuscript does not print the ordinal loss algebra. The release uses the cumulative-link form with four strictly increasing thresholds and a binary cross-entropy at each threshold, which is the construction the four-threshold description implies.
- The manuscript does not print the group-DRO exponent or the adversary width. The release uses eta 0.1 and a two-layer 128-unit tone classifier; both are listed in `configs/experiment/main.yaml` and labelled engineering defaults.
- Boundary F1 is reported at a two-pixel tolerance because the manuscript names the metric without a tolerance. HD95 builds its distance matrix from at most 2,048 boundary points per mask.
- The area band is `min(6, ceil(6 rho))` in the forward pass and carries the identity gradient of the soft fraction through a straight-through subtraction.
- S2 has no citable location in the manuscript; no URL is invented for it.
- The code ships no cohort and writes no split, score or log line on its own. `runs/` is written only by a real training or evaluation invocation.

## Licence and third-party material

The implementation is released under the MIT licence in `LICENSE`. Dataset images and annotations remain under their custodians' licences; see `NOTICE` and `dataset_urls.txt`. DINOv3 is a Meta model; this repository ships no DINOv3 weights. The names of datasets and models are used only to identify the sources.
