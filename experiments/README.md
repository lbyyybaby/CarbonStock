# Experiment workflows

Run commands from the repository root with `python -m experiments.<group>.<module>`.
Modules are grouped by responsibility; names describe their action rather than
the paper revision that introduced them.

```text
experiments/
  scenarios.py               Shared geographic scenario names and source/target regions
  data/
    prepare_release.py       Repair edge patches and build full/matched releases
  training/
    run_matrix.py            Plan or submit the neural training matrix
    run_tree_baselines.py    Extract features, fit and evaluate RF/XGBoost
  validation/
    validate_data.py         Check locked data and write preflight gates
    verify_smoke.py          Verify smoke jobs and write the full-training gate
  evaluation/
    submit_evaluations.py    Submit checkpoint evaluation jobs after training
    aggregate_results.py    Aggregate fixed-test metrics across seeds
```

Shared JSON/JSONL and checksum helpers live in `common/serialization.py`, so
analysis and baseline training do not import the release-preparation command.

## Prepare data

Working manifests are stored in `../../data/CarbonStock/manifests/<release>/`.
The existing Q2 manifests have been copied to
`../../data/CarbonStock/manifests/q2/`, preserving all files and checksums from
the report archive. Reuse these locked manifests for existing results; keep
the report copies as immutable provenance snapshots.

The configuration and matrix pair the copied Q2 scenarios with
`../../data/CarbonStock/experiments/q2-2026-11-25/processed/VietNam`. Manifests
do not contain the processed arrays; always use the data release that matches
them, and validate it with preflight before training.

For a new `v1` release, choose new output directories. The commands below
build a new split rather than replacing the copied Q2 release.
For an existing processed release, build the base split as described in the
[repository README](../README.md#data-and-locked-splits), then compose the four
scenario manifests:

```bash
python -m dataset.compose_scenarios build \
  --manifest-dir ../../data/CarbonStock/manifests/v1/base_v1 \
  --output-dir ../../data/CarbonStock/manifests/v1/scenarios_v1/within_camau \
  --type within --region VietNam/CaMau
python -m dataset.compose_scenarios build \
  --manifest-dir ../../data/CarbonStock/manifests/v1/base_v1 \
  --output-dir ../../data/CarbonStock/manifests/v1/scenarios_v1/within_cangio \
  --type within --region VietNam/CanGio
python -m dataset.compose_scenarios build \
  --manifest-dir ../../data/CarbonStock/manifests/v1/base_v1 \
  --output-dir ../../data/CarbonStock/manifests/v1/scenarios_v1/transfer_camau_to_cangio \
  --type transfer --source-region VietNam/CaMau --target-region VietNam/CanGio
python -m dataset.compose_scenarios build \
  --manifest-dir ../../data/CarbonStock/manifests/v1/base_v1 \
  --output-dir ../../data/CarbonStock/manifests/v1/scenarios_v1/transfer_cangio_to_camau \
  --type transfer --source-region VietNam/CanGio --target-region VietNam/CaMau
```

These scenario names match the matrix's four geographic scenarios. Select
this release with
`--scenario-manifest-root ../../data/CarbonStock/manifests/v1/scenarios_v1`.

To create a new release with repaired Can Gio edges and train-only matched
views, use:

```bash
python -m experiments.data.prepare_release \
  --raw-root /path/to/raw \
  --original-data /path/to/processed/VietNam \
  --output-root ../../data/CarbonStock/releases/q2-next
```

The processed data is written under `--output-root`. Manifests, full/matched
scenarios and the edge audit are written separately under
`../../data/CarbonStock/manifests/q2-next/` by default. The release directory
name comes from `--output-root`; use `--manifest-root /path/to/manifests` to
choose another location. For the previous co-located layout, explicitly pass
`--manifest-root <output-root>/manifests`.

Existing nonempty manifest releases are rejected before data preparation.
The manifest names (`base_q2`, `scenarios_q2`, matched seeds), split rules and
result formats keep their established naming. A new data release needs a new
manifest release directory.

## Validate and train

Check the release against its locked manifests before submitting training:

```bash
python -m experiments.validation.validate_data \
  --data-root ../../data/CarbonStock/experiments/q2-2026-11-25/processed/VietNam \
  --base-manifest ../../data/CarbonStock/manifests/q2/base_q2 \
  --scenario-root ../../data/CarbonStock/manifests/q2/scenarios_q2 \
  --output-dir validation
python -m experiments.training.run_matrix --phase smoke
```

The matrix defaults to printing commands. With the validation gates passed,
submit and verify the 12 smoke combinations, then submit the 36 full runs:

```bash
python -m experiments.training.run_matrix --phase smoke --submit
python -m experiments.validation.verify_smoke --runs-root runs/agbd
python -m experiments.training.run_matrix --phase full --submit --confirm-full-training
```

For other releases, pass `--data-root` and `--scenario-manifest-root` to the
matrix command. For example, preview the new release prepared above:

```bash
python -m experiments.training.run_matrix --phase smoke \
  --data-root ../../data/CarbonStock/releases/q2-next/processed/VietNam \
  --scenario-manifest-root ../../data/CarbonStock/manifests/q2-next/scenarios_q2
```

Use a separate `--gate-dir` for validation of each release, and pass the same
directory to preflight (`--output-dir`) and matrix submission (`--gate-dir`).
Use `--scenario-manifest SCENARIO=DIR` for individual scenario
overrides, including the matching seed's train-only view.

Tree baselines reuse the locked eligible pixels and source-validation model
selection:

```bash
python -m experiments.training.run_tree_baselines extract \
  --data-root /path/to/processed/VietNam \
  --base-manifest /path/to/base_manifest --output /path/to/pixels.npz
python -m experiments.training.run_tree_baselines fit \
  --cache /path/to/pixels.npz --source CaMau --sensor s1_s2 \
  --seed 42 --regime full --output-dir /path/to/baselines --threads 4
```

Repeat fitting for each source, sensor and seed. Use a separate extracted cache
and `--regime matched` for each matched view.

## Evaluate and aggregate

After full training jobs have been submitted, preview their dependent
checkpoint evaluations:

```bash
python -m experiments.evaluation.submit_evaluations \
  --runs-root runs/agbd --first-job <FIRST> --last-job <LAST> \
  --script slurm/evaluate.slurm --dry-run
```

Remove `--dry-run` to submit; add `--record validation/full_evaluation_jobs.json`
to save the job index. Once evaluations finish, aggregate the seed results:

```bash
python -m experiments.evaluation.aggregate_results \
  --runs-root runs/agbd --output-dir /path/to/report/main_results
```

Independent-shot comparisons, paired bootstrap confidence intervals, and
cross-model supplementary analysis remain in `analysis.shot_metrics`; see the
[supplementary workflow](../README.md#q2-supplementary-experiments).
