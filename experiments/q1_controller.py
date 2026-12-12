"""Submit the staged Q1 matrix within the cluster's concurrent submission limit."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import getpass
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


@dataclass(frozen=True)
class Stage:
    key: str
    module: str
    action: str
    dependencies: tuple[str, ...]
    arguments: tuple[str, ...] = ()
    gpu: bool = False
    memory: str = "12G"
    minutes: int = 25
    tree: bool = False


def build_schedule():
    stages = [Stage("input_coverage", "experiments.q1_results", "coverage", (), memory="6G", minutes=35)]
    transfer = "experiments.q1_transfer"
    loro = "experiments.q1_loro"
    gpu_transfer = []
    for index in (*range(9), 15, 16, 17):
        key = f"transfer_gpu_{index}"
        stages.append(Stage(key, transfer, "transfer", ("target_lock", "model_lock"),
                            ("--index", str(index)), True, "24G", 35))
        gpu_transfer.append(key)
    stages.append(Stage("transfer_summary", transfer, "summarize", ("transfer_cpu", *gpu_transfer),
                        memory="4G", minutes=10))
    all_folds = []
    for short, domain, sample in (
        ("south", "south_vietnam", 3), ("east", "east_indonesia", 1), ("west", "west_indonesia", 2),
    ):
        smoke = f"loro_smoke_{short}"
        stages.append(Stage(smoke, loro, "smoke", ("loro_prepare",),
                            ("--fold", domain, "--index", str(sample)), True, "24G", 18))
        fits = []
        for index in range(12):
            tree = index % 4 == 0
            key = f"loro_fit_{short}_{index}"
            stages.append(Stage(key, loro, "fit", ("loro_prepare",) if tree else (smoke,),
                                ("--fold", domain, "--index", str(index)), not tree, "24G", 85, tree))
            fits.append(key)
        for index in range(12):
            tree = index % 4 == 0
            key = f"loro_eval_{short}_{index}"
            stages.append(Stage(key, loro, "evaluate", tuple(fits),
                                ("--fold", domain, "--index", str(index)), not tree,
                                "12G" if tree else "24G", 35, tree))
            all_folds.append(key)
    stages.append(Stage("loro_summary", loro, "summarize", tuple(all_folds), memory="8G", minutes=45))
    stages.append(Stage("diagnostics", "experiments.q1_results", "run",
                        ("transfer_summary", "loro_summary", "input_coverage"), memory="16G", minutes=80, tree=True))
    return stages


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def accounting(jobs):
    if not jobs:
        return {}
    call = ["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "--format=JobID,State"]
    result = subprocess.check_output(call, text=True)
    states = {}
    for line in result.splitlines():
        identifier, state = line.split("|")
        if not identifier:
            continue
        parent = identifier.split("_", 1)[0]
        states.setdefault(parent, set()).add(state.split()[0].rstrip("+"))
    return states


def live_jobs():
    result = subprocess.check_output(["squeue", "-h", "-r", "-u", getpass.getuser(), "-o", "%i"], text=True)
    return result.split()


def submit(stage, root, code):
    home = Path.home()
    python = home / "envs" / ("carbonstock-benchmark" if stage.tree else "carbonstock") / "bin/python"
    cache = home / "data/CarbonStock/experiments/softcon-fusion-2026-12-01"
    env = {
        "PYTHONPATH": str(cache / "packages"),
        "TORCH_HOME": str(cache / "torch-cache"),
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    runner = shlex.join([str(python), "-Bu", "-m", stage.module, stage.action, "--root", str(root), *stage.arguments])
    exports = " ".join(f"{name}={shlex.quote(value)}" for name, value in env.items())
    logs = root / "logs"
    options = [
        "sbatch", "--parsable", "--job-name=q1-" + stage.key.replace("_", "-"),
        "--partition=" + ("gpu" if stage.gpu else "compute"), "--chdir=" + str(code),
        "--ntasks=1", "--cpus-per-task=4", "--mem=" + stage.memory, "--time=" + str(stage.minutes),
        "--output=" + str(logs / f"{stage.key}-%j.out"), "--error=" + str(logs / f"{stage.key}-%j.err"),
    ]
    if stage.gpu:
        options.append("--gres=gpu:1")
    result = subprocess.run([*options, f"--wrap=set -eu; export {exports}; exec {runner}"],
                            capture_output=True, text=True)
    if result.returncode:
        if "MaxSubmitJobLimit" in result.stderr:
            return None
        raise RuntimeError(result.stderr.strip())
    job = result.stdout.strip().split(";")[0]
    if not job.isdecimal():
        raise RuntimeError(f"Unrecognized Slurm job ID: {job}")
    return job


def monitor(root, code, *, schedule=None):
    ledger = root / "jobs.json"
    pipeline = build_schedule() if schedule is None else schedule
    initial_dependencies = (
        ("south_smoke", ("source_lock",)), ("south_fit", ("south_smoke",)),
        ("south_evaluate", ("south_fit",)), ("model_lock", ("south_evaluate",)),
        ("transfer_cpu", ("model_lock", "target_lock")),
    ) if schedule is None else ()
    prerequisites = ({"source_lock", "south_smoke", "south_fit", "south_evaluate", "model_lock",
                      "target_lock", "transfer_cpu", "loro_prepare"} if schedule is None else set())
    keys = prerequisites | {stage.key for stage in pipeline}
    terminal_error = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY",
                      "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    while True:
        jobs = json.loads(ledger.read_text())
        states = accounting(jobs.values())
        active = live_jobs()
        active_parent = {job.split("_", 1)[0] for job in active}
        done = {name for name, job in jobs.items()
                if job not in active_parent and states.get(job) == {"COMPLETED"}}
        observed_errors = {name: sorted(states[job]) for name, job in jobs.items()
                           if job not in active_parent and states.get(job, set()) & terminal_error}
        failed = {name: value for name, value in observed_errors.items() if name in keys}
        unavailable = set(failed)
        for name, dependencies in initial_dependencies:
            if unavailable.intersection(dependencies):
                unavailable.add(name)
        new = []
        capacity = max(0, 20 - len(active))
        for stage in pipeline:
            if unavailable.intersection(stage.dependencies):
                unavailable.add(stage.key)
            if stage.key in jobs or not set(stage.dependencies) <= done or not capacity:
                continue
            job = submit(stage, root, code)
            if job is None:
                break
            jobs[stage.key] = job
            write(ledger, jobs)
            new.append((stage.key, job))
            capacity -= 1
        running = {name for name, job in jobs.items() if job in active_parent and name not in unavailable}
        remainder = keys - done - unavailable
        status = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "state": "complete" if not remainder and not failed else
                     "blocked" if not remainder else "running",
            "completed": sorted(done),
            "remaining": sorted(remainder),
            "failed": failed,
            "informational_failures": {name: value for name, value in observed_errors.items() if name not in keys},
            "skipped_dependencies": sorted(unavailable - set(failed)),
            "active": sorted(running),
            "jobs": jobs,
        }
        write(root / "controller_status.json", status)
        if new:
            print("SUBMITTED", new, flush=True)
        if not remainder:
            print("FINISHED", status["state"], failed, flush=True)
            return
        time.sleep(25)


if __name__ == "__main__":
    directory, repository = (Path(value).resolve() for value in sys.argv[1:])
    os.umask(0o027)
    with (directory / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(directory, repository)
