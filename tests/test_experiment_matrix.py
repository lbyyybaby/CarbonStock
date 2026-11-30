from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from hydra import compose, initialize_config_dir
from experiments.evaluation.aggregate_results import aggregate, discover_rows
from experiments.training.run_matrix import (
    DEFAULT_SEEDS,
    SENSOR_MODES,
    build_matrix,
    command_arguments,
    file_sha256,
    parse_args,
    standard_scenarios,
    validate_gates,
)


class ExperimentMatrixTest(unittest.TestCase):
    def test_defaults_pair_q2_data_and_manifests_across_configs(self):
        repository = Path(__file__).resolve().parents[1]
        args = parse_args([])
        data = (repository / args.data_root).resolve()
        scenarios = (repository / args.scenario_manifest_root).resolve()
        self.assertEqual(data.relative_to(repository.parents[1]).as_posix(),
                         "data/CarbonStock/experiments/q2-2026-11-25/processed/VietNam")
        self.assertEqual(scenarios.relative_to(repository.parents[1]).as_posix(),
                         "data/CarbonStock/manifests/q2/scenarios_q2")
        with initialize_config_dir(config_dir=str(repository / "configs"), version_base=None):
            for name in ("default", "unet"):
                with self.subTest(config=name):
                    config = compose(config_name=name)
                    self.assertEqual((repository / config.dataset.data_root).resolve(), data)
                    self.assertEqual((repository / config.dataset.split_manifest_dir).resolve(),
                                     scenarios / "within_camau")

    def test_standard_matrix_keeps_one_manifest_across_sensors_and_seeds(self):
        root = Path("manifests")
        scenarios = standard_scenarios(root)
        matrix = build_matrix(scenarios)
        self.assertEqual(len(matrix), 4 * len(SENSOR_MODES) * len(DEFAULT_SEEDS))
        for scenario in scenarios:
            subset = [spec for spec in matrix if spec.scenario.name == scenario.name]
            self.assertEqual(
                {spec.scenario.scenario_manifest for spec in subset},
                {scenario.scenario_manifest},
            )
            self.assertEqual({spec.sensor_mode for spec in subset}, set(SENSOR_MODES))
            self.assertEqual({spec.seed for spec in subset}, set(DEFAULT_SEEDS))

        arguments = command_arguments(matrix[0], Path("/data"), Path("submit_train.sh"), "smoke")
        self.assertIn(f"dataset.split_manifest_dir={scenarios[0].scenario_manifest}", arguments)
        self.assertIn("trainer.max_epochs=1", arguments)
        self.assertIn("trainer.limit_train_batches=2", arguments)
        self.assertIn("run_test=false", arguments)

    def test_submission_gates_bind_to_scenario_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scenario = standard_scenarios(root / "scenarios")[0]
            scenario.scenario_manifest.mkdir(parents=True)
            lock = scenario.scenario_manifest / "scenario.lock.json"
            lock.write_text('{"schema_version": 1}\n', encoding="utf-8")
            gate = root / "validation"
            gate.mkdir()
            (gate / "audit_passed.json").write_text(json.dumps({
                "status": "passed",
                "checks": {"alignment": True, "masking": True, "band_configuration": True},
            }), encoding="utf-8")
            (gate / "leakage_passed.json").write_text(json.dumps({
                "status": "passed",
                "checks": {
                    "shot_disjoint": True,
                    "spatial_block_disjoint": True,
                    "cross_region_checked": True,
                },
                "scenario_lock_sha256": {scenario.name: file_sha256(lock)},
            }), encoding="utf-8")
            (gate / "smoke_passed.json").write_text(json.dumps({
                "status": "passed", "sensor_modes": ["s1"], "scenarios": [scenario.name],
            }), encoding="utf-8")
            specs = build_matrix([scenario], ("s1",), (42,))
            validate_gates(specs, gate, "full")
            lock.write_text('{"schema_version": 2}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "absent or stale"):
                validate_gates(specs, gate, "full")

    def test_aggregation_reports_sample_sd_and_agbd_bins(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed, rmse in ((42, 10.0), (43, 12.0), (44, 14.0)):
                run = root / f"seed_{seed}"
                evaluation = run / "evaluation-test"
                evaluation.mkdir(parents=True)
                summary = {
                    "config": {
                        "experiment": {
                            "phase": "full",
                            "scenario": "within_camau",
                            "family": "within",
                            "train_regions": "CaMau",
                            "target_region": "CaMau",
                            "sensor_mode": "s1",
                            "seed": seed,
                        }
                    }
                }
                (run / "data_summary.json").write_text(json.dumps(summary), encoding="utf-8")
                metrics = {
                    "metrics": {
                        "test": {"n": 100, "rmse": rmse, "mae": rmse / 2, "r2": 0.5, "bias": 1.0}
                    }
                }
                (evaluation / "evaluation_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
                with (evaluation / "by_agbd_bin.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(
                        stream, fieldnames=("split", "agbd_bin", "n", "rmse", "mae", "r2", "bias")
                    )
                    writer.writeheader()
                    writer.writerow(
                        {"split": "test", "agbd_bin": "[0, 30)", "n": 50, "rmse": rmse,
                         "mae": rmse / 2, "r2": 0.5, "bias": 1.0}
                    )
            rows, bin_rows = discover_rows(root)
            overall, by_bin = aggregate(rows, bin_rows, (42, 43, 44))
            self.assertEqual(len(overall), 1)
            self.assertAlmostEqual(overall[0]["rmse_mean"], 12.0)
            self.assertAlmostEqual(overall[0]["rmse_sd"], 2.0)
            self.assertEqual(by_bin[0]["agbd_bin"], "[0, 30)")


if __name__ == "__main__":
    unittest.main()
