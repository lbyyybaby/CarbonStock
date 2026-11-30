"""Plan or submit the fixed-manifest mangrove AGBD experiment matrix.

Dry-run smoke-test commands are the default. Submission is deliberately
double-gated: validation marker files must match the selected manifests, and
the user must explicitly opt in. Full training has an additional confirmation
flag and requires completed smoke tests for every selected scenario.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from experiments.scenarios import SCENARIOS


SENSOR_MODES = ("s1", "s2", "s1_s2")
DEFAULT_SEEDS = (42, 43, 44)
PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class Scenario:
    name: str
    scenario_manifest: Path
    train_regions: tuple[str, ...]
    target_region: str
    family: str


@dataclass(frozen=True)
class RunSpec:
    scenario: Scenario
    sensor_mode: str
    seed: int

    @property
    def experiment_id(self) -> str:
        return f"{self.scenario.name}__{self.sensor_mode}__seed{self.seed}"


def standard_scenarios(manifest_root: Path) -> list[Scenario]:
    """The four paper scenarios; each composed manifest is fixed across runs."""
    return [
        Scenario(
            name, manifest_root / name, (source,), target,
            "within" if source == target else "transfer",
        )
        for name, (source, target) in SCENARIOS.items()
    ]


def apply_manifest_overrides(
    scenarios: Sequence[Scenario], overrides: dict[str, Path]
) -> list[Scenario]:
    unknown = sorted(set(overrides) - {scenario.name for scenario in scenarios})
    if unknown:
        raise ValueError(f"Manifest override names are not selected scenarios: {unknown}")
    return [
        Scenario(
            scenario.name,
            overrides.get(scenario.name, scenario.scenario_manifest),
            scenario.train_regions,
            scenario.target_region,
            scenario.family,
        )
        for scenario in scenarios
    ]


def build_matrix(
    scenarios: Sequence[Scenario],
    sensor_modes: Sequence[str] = SENSOR_MODES,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> list[RunSpec]:
    sensors = tuple(dict.fromkeys(sensor_modes))
    seed_values = tuple(dict.fromkeys(seeds))
    invalid = sorted(set(sensors) - set(SENSOR_MODES))
    if invalid:
        raise ValueError(f"Unsupported sensor modes: {invalid}")
    if not sensors or not seed_values or any(isinstance(seed, bool) or seed < 0 for seed in seed_values):
        raise ValueError("Select at least one sensor and nonnegative integer seed.")
    return [
        RunSpec(scenario, sensor, seed)
        for scenario in scenarios
        for sensor in sensors
        for seed in seed_values
    ]


def command_arguments(
    spec: RunSpec,
    data_root: Path,
    launcher: Path,
    phase: str,
) -> list[str]:
    if phase not in {"smoke", "full"}:
        raise ValueError("phase must be smoke or full.")
    experiment = spec.scenario
    overrides = [
        f"dataset.data_root={data_root}",
        f"dataset.split_manifest_dir={experiment.scenario_manifest}",
        f"dataset.sensor_mode={spec.sensor_mode}",
        f"seed={spec.seed}",
        f"+experiment.protocol_version={PROTOCOL_VERSION}",
        f"+experiment.id={spec.experiment_id}",
        f"+experiment.scenario={experiment.name}",
        f"+experiment.family={experiment.family}",
        f"+experiment.train_regions={'-'.join(experiment.train_regions)}",
        f"+experiment.target_region={experiment.target_region}",
        f"+experiment.sensor_mode={spec.sensor_mode}",
        f"+experiment.seed={spec.seed}",
        f"+experiment.scenario_manifest={experiment.scenario_manifest}",
    ]
    if phase == "smoke":
        overrides += [
            "trainer.max_epochs=1",
            "trainer.limit_train_batches=2",
            "trainer.limit_val_batches=1",
            "early_stopping.enabled=false",
            "run_test=false",
            "+experiment.phase=smoke",
        ]
    else:
        overrides += ["run_test=true", "+experiment.phase=full"]
    return ["bash", str(launcher), *overrides]


def render_command(arguments: Sequence[str]) -> str:
    return shlex.join(str(value) for value in arguments)


def _read_marker(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing validation marker: {path}")
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid validation marker {path}: {exc}") from exc
    if marker.get("status") != "passed":
        raise ValueError(f"Validation marker is not passed: {path}")
    return marker


def _require_checks(marker: dict, path: Path, required: Iterable[str]) -> None:
    checks = marker.get("checks", {})
    missing = [name for name in required if checks.get(name) is not True]
    if missing:
        raise ValueError(f"{path} does not pass required checks: {missing}")


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_gates(specs: Sequence[RunSpec], gate_dir: Path, phase: str) -> dict:
    """Fail closed when audit, leakage, manifest hashes, or smoke checks are stale."""
    audit_path = gate_dir / "audit_passed.json"
    leakage_path = gate_dir / "leakage_passed.json"
    audit = _read_marker(audit_path)
    leakage = _read_marker(leakage_path)
    _require_checks(audit, audit_path, ("alignment", "masking", "band_configuration"))
    _require_checks(
        leakage,
        leakage_path,
        ("shot_disjoint", "spatial_block_disjoint", "cross_region_checked"),
    )

    recorded_hashes = leakage.get("scenario_lock_sha256", {})
    manifests = sorted({spec.scenario.scenario_manifest.resolve() for spec in specs})
    for manifest in manifests:
        lock = manifest / "scenario.lock.json"
        if not lock.is_file():
            raise ValueError(f"Scenario manifest lock does not exist: {lock}")
        expected = recorded_hashes.get(str(lock)) or recorded_hashes.get(manifest.name)
        actual = file_sha256(lock)
        if expected != actual:
            raise ValueError(f"Scenario manifest lock hash is absent or stale for {manifest}.")

    smoke = None
    if phase == "full":
        smoke_path = gate_dir / "smoke_passed.json"
        smoke = _read_marker(smoke_path)
        completed_sensors = set(smoke.get("sensor_modes", ()))
        completed_scenarios = set(smoke.get("scenarios", ()))
        needed_sensors = {spec.sensor_mode for spec in specs}
        needed_scenarios = {spec.scenario.name for spec in specs}
        if not needed_sensors <= completed_sensors or not needed_scenarios <= completed_scenarios:
            raise ValueError(
                "Smoke marker does not cover all selected sensor modes and scenarios: "
                f"missing sensors={sorted(needed_sensors - completed_sensors)}, "
                f"missing scenarios={sorted(needed_scenarios - completed_scenarios)}"
            )
    return {"audit": audit, "leakage": leakage, "smoke": smoke}


def _parse_manifest_overrides(values: Sequence[str]) -> dict[str, Path]:
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"Expected --scenario-manifest SCENARIO=DIR, got {value!r}.")
        if name in result:
            raise ValueError(f"Duplicate manifest override for {name}.")
        result[name] = Path(path).expanduser().resolve()
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-manifest-root", type=Path,
        default=Path("../../data/CarbonStock/manifests/q2/scenarios_q2"),
    )
    parser.add_argument("--scenario-manifest", action="append", default=[], metavar="SCENARIO=DIR")
    parser.add_argument(
        "--data-root", type=Path,
        default=Path("../../data/CarbonStock/experiments/q2-2026-11-25/processed/VietNam"),
    )
    parser.add_argument("--launcher", type=Path, default=Path("submit_train.sh"))
    parser.add_argument("--gate-dir", type=Path, default=Path("validation"))
    parser.add_argument("--phase", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--sensor", action="append", choices=SENSOR_MODES, default=[])
    parser.add_argument("--seed", action="append", type=int, default=[])
    parser.add_argument("--submit", action="store_true", help="Submit commands after gate validation.")
    parser.add_argument(
        "--confirm-full-training",
        action="store_true",
        help="Second opt-in required with --submit --phase full.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repository = Path(__file__).resolve().parents[2]

    def repository_path(path: Path) -> Path:
        path = path.expanduser()
        return path.resolve() if path.is_absolute() else (repository / path).resolve()

    manifest_root = repository_path(args.scenario_manifest_root)
    scenarios = standard_scenarios(manifest_root)
    selected_names = set(args.scenario)
    known_names = {scenario.name for scenario in scenarios}
    if selected_names - known_names:
        raise ValueError(f"Unknown scenarios: {sorted(selected_names - known_names)}")
    if selected_names:
        scenarios = [scenario for scenario in scenarios if scenario.name in selected_names]
    scenarios = apply_manifest_overrides(scenarios, _parse_manifest_overrides(args.scenario_manifest))
    default_seeds = (42,) if args.phase == "smoke" else DEFAULT_SEEDS
    specs = build_matrix(scenarios, args.sensor or SENSOR_MODES, args.seed or default_seeds)

    data_root = repository_path(args.data_root)
    launcher = repository_path(args.launcher)
    gate_dir = repository_path(args.gate_dir)
    commands = [command_arguments(spec, data_root, launcher, args.phase) for spec in specs]

    if not args.submit:
        print(f"DRY RUN: {len(commands)} {args.phase} commands; no jobs submitted.")
        try:
            validate_gates(specs, gate_dir, args.phase)
            print("Validation gates: PASSED")
        except ValueError as exc:
            print(f"Validation gates: NOT READY ({exc})", file=sys.stderr)
        for command in commands:
            print(render_command(command))
        return 0

    if args.phase == "full" and not args.confirm_full_training:
        raise ValueError("Full training requires --confirm-full-training in addition to --submit.")
    if args.phase == "full" and len({spec.seed for spec in specs}) < 3:
        raise ValueError("Full experiment submission requires at least three distinct model seeds.")
    validate_gates(specs, gate_dir, args.phase)
    if not launcher.is_file():
        raise FileNotFoundError(launcher)
    for command in commands:
        print(f"SUBMIT: {render_command(command)}", flush=True)
        subprocess.run(command, cwd=repository, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
