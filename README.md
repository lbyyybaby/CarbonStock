# CarbonStock paper experiments

This repository contains the minimal reproducible pipeline used for the paper's
mangrove aboveground biomass density (AGBD) experiments. It estimates GEDI L4A
AGBD (Mg/ha) from Sentinel-1, Sentinel-2, or both, using the retained Depth
Anything V2 ViT-S/DPT model.

The maintained experiment is a fixed 36-run matrix:

- four geographic scenarios: within Ca Mau, within Can Gio, Ca Mau to Can Gio,
  and Can Gio to Ca Mau;
- three sensor inputs: S1, S2, and S1+S2; and
- three model seeds: 42, 43, and 44.

Every run consumes a checksum-locked shot/spatial-block manifest. Training never
creates a split dynamically, and the same target membership is reused across
sensor modes and seeds.

## Repository layout

```text
analysis/          run audit, checkpoint evaluation, shot-level comparisons
common/            shared JSON/JSONL helpers and file checksums
configs/           default ViT configuration and U-Net overrides
dataset/           TIFF conversion, shot alignment, locked split/scenario builders
experiments/       data/, training/, validation/, evaluation/ workflows
model/             Depth Anything V2 / DPT, DINOv2 layers, and U-Net
slurm/             training and evaluation batch scripts
tests/             regression tests for the maintained paper pipeline
main.py            training entry point
lightning_model.py shared Lightning training module, objective and metrics
submit_train.sh    Slurm launcher
```

The main entry points are kept at the repository root. Use this map when
changing a specific part of the pipeline:

| Task | Source |
|---|---|
| Convert raster stacks and align GEDI shot IDs | [`dataset/tif_to_npy.py`](dataset/tif_to_npy.py), [`dataset/prepare_shots.py`](dataset/prepare_shots.py) |
| Build/check immutable data splits and scenarios | [`dataset/build_split_manifests.py`](dataset/build_split_manifests.py), [`dataset/compose_scenarios.py`](dataset/compose_scenarios.py) |
| Load data, select sensors, compute training statistics | [`dataset/sentinel_gedi.py`](dataset/sentinel_gedi.py), [`dataset/split_manifest.py`](dataset/split_manifest.py) |
| Change model/training settings | [`configs/default.yaml`](configs/default.yaml), [`configs/unet.yaml`](configs/unet.yaml), [`lightning_model.py`](lightning_model.py) |
| Prepare, validate, submit and aggregate experiments | [`experiments/README.md`](experiments/README.md) |
| Audit one saved run | [`analysis/analyze_run.py`](analysis/analyze_run.py) |
| Evaluate a saved checkpoint | [`analysis/evaluate_checkpoint.py`](analysis/evaluate_checkpoint.py) |
| Compare models using independent shots and paired bootstrap | [`analysis/shot_metrics.py`](analysis/shot_metrics.py) |

Generated runs, manifests, validation gates, offline weights, and paper results
are not source code. The completed 24 November 2026 reports and machine-readable
tables are stored at `D:/CEI/reports/2026-11-24/carbonstock/`.

## Setup

Use Python 3.11 and a CPU/CUDA PyTorch build appropriate for the machine:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Place the local Hugging Face `config.json` under
`offline_models/depth-any-canopy-small/`. The paper model is initialized from
scratch; the local file defines the architecture without a network request.

## Data and locked splits

Working manifests live under `../../data/CarbonStock/manifests/<release>/`,
relative to this repository. The existing Q2 release is copied byte-for-byte
from the report archive to `../../data/CarbonStock/manifests/q2/`; its split
membership and lock checksums are unchanged. Report copies remain fixed
provenance snapshots.

The default configuration and experiment matrix pair
`../../data/CarbonStock/manifests/q2/scenarios_q2/` with the repaired processed
release at `../../data/CarbonStock/experiments/q2-2026-11-25/processed/VietNam`.
Copying manifests does not copy the processed arrays. For another data release,
override both paths and run preflight before submission. The root-level
`data/CarbonStock/processed` alias points to an earlier release on the server.

Check the copied manifest without rebuilding the split:

```bash
python -m dataset.build_split_manifests check \
  --manifest-dir ../../data/CarbonStock/manifests/q2/base_q2
```

For a new release, choose a new versioned manifest directory. The following
commands create `v1`; they are not needed when reusing the existing Q2 split.
Raw stacks are named `<country>_<province>_<period>_S1_S2_GEDI.tif`. Convert
them, align their int64 GEDI shot-number rasters, then build the immutable split:

```bash
python -m dataset.tif_to_npy \
  --raw-root /path/to/raw --output-root /path/to/processed
python -m dataset.prepare_shots \
  --raw-root /path/to/raw --processed-root /path/to/processed/VietNam
python -m dataset.build_split_manifests build \
  --data-root /path/to/processed/VietNam \
  --output-dir ../../data/CarbonStock/manifests/v1/base_v1 --split-crs EPSG:32648 \
  --block-size-m 2520 --split-seed 20260101 --max-agbd 500
```

Create the four scenario manifests with the commands in
[`experiments/README.md`](experiments/README.md), then run preflight. Submission is
fail-closed unless the manifest hashes and validation markers match.
For this new `v1` release, pass
`--scenario-manifest-root ../../data/CarbonStock/manifests/v1/scenarios_v1`
and its matching `--data-root` to the experiment matrix.

## Run and aggregate

Dry-run commands first:

```bash
python -m experiments.training.run_matrix --phase smoke
python -m experiments.training.run_matrix --phase full
```

After preflight, submit smoke jobs, verify them, and explicitly submit the full
matrix:

```bash
python -m experiments.training.run_matrix --phase smoke --submit
python -m experiments.validation.verify_smoke
python -m experiments.training.run_matrix --phase full --submit --confirm-full-training
```

Evaluate each best-validation checkpoint on its fixed test split and aggregate:

```bash
python -m experiments.evaluation.submit_evaluations \
  --runs-root runs/agbd --first-job <FIRST> --last-job <LAST> \
  --script slurm/evaluate.slurm --record validation/full_evaluation_jobs.json
python -m experiments.evaluation.aggregate_results \
  --runs-root runs/agbd --output-dir /path/to/report/main_results
```

See [`experiments/README.md`](experiments/README.md) for the workflow commands and
[`configs/default.yaml`](configs/default.yaml) for the model/training defaults.

## Q2 supplementary experiments

The supplementary workflow preserves the model and training settings. Run
`python -m experiments.data.prepare_release --help` to create a new data release with
masked Can Gio edge padding, locked full-data scenarios, and three train-only
matched-data views (seeds 42/43/44). Matching equalizes independent GEDI-shot
counts in the prespecified AGBD bins; validation/test observations stay fixed
between full and matched views. Existing releases are never overwritten.

`python -m experiments.training.run_tree_baselines extract` caches the exact locked eligible pixels;
`python -m experiments.training.run_tree_baselines fit` fits RF and XGBoost for one source/sensor/seed,
selects parameters using source validation, and evaluates both fixed target
tests. Train the existing 36-run ViT matrix on the full scenarios and again on
the matching seed's matched view. Use `analysis.evaluate_checkpoint` to export
each best checkpoint's fixed-test predictions, then run:

```bash
python -m analysis.shot_metrics --runs-root /path/to/q2/runs \
  --baseline-root /path/to/q2/baselines \
  --base-manifest ../../data/CarbonStock/manifests/q2/base_q2 \
  --output-dir /path/to/q2/results --replicates 2000
```

The analysis requires all 216 model/scenario/seed evaluations and checks exact
test shot membership across models, sensors and data regimes. It averages
pixels/repeated periods within each exact 64-bit shot ID, reports RMSE, MAE,
R2 and bias with seed SD, and computes percentile 95% CIs by shot and by the
2,520 m projected block containing each shot's mean valid-pixel centre. Each
shot remains whole in spatial resampling. Paired comparisons reuse the same
resamples, and the four AGBD bins are retained. CIs describe test sampling
conditional on the fitted seeds; seed SD is reported separately.

The optional CNN comparison uses `--config-name unet`: a four-level U-Net with
base width 16, GroupNorm, bilinear upsampling, and a nonnegative regression
head. It reuses the same masked pixel MSE, normalization, stopping rules and
locked full-data scenarios. Select LR from `[1e-4, 1e-3]` using source validation
with seed 42, then hold that source/sensor LR fixed for seeds 42/43/44 and both
targets. The main U-Net comparison has 36 full-data evaluations; it does not
add matched-data runs. Merge them with the earlier checked predictions using:

```bash
python -m analysis.shot_metrics --runs-root /path/to/unet/runs/full \
  --base-manifest ../../data/CarbonStock/manifests/q2/base_q2 \
  --reference-index /path/to/q2/results/provenance/run_index.json \
  --expected-evaluations 252 --output-dir /path/to/results_with_unet
```

The reference prediction checksums must match. Outputs include paired U-Net
comparisons against ViT, RF and XGBoost, plus all three sensor modes and AGBD bins.

## License

Apache 2.0. The model code is adapted from
[Depth Any Canopy](https://arxiv.org/abs/2408.04523); see `model/DPT_LICENSE`.
