"""Verify completed smoke runs and write the full-training gate marker."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from experiments.scenarios import SCENARIOS as SCENARIO_REGIONS

SCENARIOS = tuple(SCENARIO_REGIONS)
SENSOR_MODES = ("s1", "s2", "s1_s2")


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _slurm_states(job_ids: list[str]) -> dict[str, tuple[str, str]]:
    completed = subprocess.run(
        [
            "sacct", "-j", ",".join(job_ids), "-n", "-X", "-P",
            "--format=JobIDRaw,State,ExitCode",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    states = {}
    for line in completed.stdout.splitlines():
        job_id, state, exit_code, *_ = line.split("|")
        states[job_id] = (state, exit_code)
    return states


def verify_smoke_runs(runs_root: Path, output: Path, seed: int = 42) -> dict:
    expected = {
        f"{scenario}__{sensor}__seed{seed}"
        for scenario in SCENARIOS
        for sensor in SENSOR_MODES
    }
    candidates: dict[str, tuple[float, Path, dict, dict, str]] = {}
    for config_path in runs_root.glob("*/.hydra/config.yaml"):
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        experiment = config.get("experiment") or {}
        experiment_id = experiment.get("id")
        if experiment.get("phase") != "smoke" or experiment_id not in expected:
            continue
        run_dir = config_path.parents[1]
        metrics_path = run_dir / "metrics.json"
        summary_path = run_dir / "data_summary.json"
        job_path = run_dir / "slurm_job_id.txt"
        missing = [path.name for path in (metrics_path, summary_path, job_path) if not path.is_file()]
        if missing:
            raise ValueError(f"{experiment_id}: missing smoke artifacts {missing} in {run_dir}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        training = metrics.get("training_summary") or {}
        runtime = metrics.get("runtime") or {}
        if training.get("epochs_completed") != 1 or training.get("optimizer_steps") != 2:
            raise ValueError(f"{experiment_id}: smoke loop did not finish exactly 1 epoch/2 steps.")
        if not runtime.get("finished_at_utc"):
            raise ValueError(f"{experiment_id}: runtime completion metadata is absent.")
        for metric in ("train_RMSE", "val_RMSE", "val_Loss(MSE)"):
            value = metrics.get(metric)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{experiment_id}: {metric} is missing or non-finite.")
        job_id = job_path.read_text(encoding="utf-8").strip()
        candidate = (metrics_path.stat().st_mtime, run_dir, config, metrics, job_id)
        if experiment_id not in candidates or candidate[0] > candidates[experiment_id][0]:
            candidates[experiment_id] = candidate

    missing = sorted(expected - set(candidates))
    if missing:
        raise ValueError(f"Missing completed smoke combinations: {missing}")
    job_ids = [candidate[4] for candidate in candidates.values()]
    states = _slurm_states(job_ids)
    run_records = {}
    for experiment_id, (_, run_dir, config, metrics, job_id) in sorted(candidates.items()):
        state, exit_code = states.get(job_id, ("MISSING", "MISSING"))
        if state != "COMPLETED" or exit_code != "0:0":
            raise ValueError(
                f"{experiment_id}: Slurm job {job_id} is {state}, exit {exit_code}."
            )
        experiment = config["experiment"]
        run_records[experiment_id] = {
            "job_id": job_id,
            "run_dir": str(run_dir.resolve()),
            "scenario": experiment["scenario"],
            "sensor_mode": experiment["sensor_mode"],
            "seed": int(experiment["seed"]),
            "train_rmse": float(metrics["train_RMSE"]),
            "val_rmse": float(metrics["val_RMSE"]),
        }

    marker = {
        "status": "passed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scenarios": list(SCENARIOS),
        "sensor_modes": list(SENSOR_MODES),
        "seeds": [seed],
        "checks": {
            "all_combinations_completed": True,
            "finite_train_and_val_metrics": True,
            "slurm_exit_zero": True,
        },
        "runs": run_records,
    }
    _atomic_json(output, marker)
    return marker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs/agbd"))
    parser.add_argument("--output", type=Path, default=Path("validation/smoke_passed.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(verify_smoke_runs(args.runs_root, args.output, args.seed), indent=2))


if __name__ == "__main__":
    main()
