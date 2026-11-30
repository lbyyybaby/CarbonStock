"""Validate locked scenario data and write fail-closed gate markers."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from dataset.build_split_manifests import verify_against_source
from dataset.compose_scenarios import validate_scenario_directory
from dataset.sentinel_gedi import GediSentinelDataModule, sensor_band_selection
from experiments.scenarios import SCENARIOS as SCENARIO_REGIONS


CANONICAL_BANDS = [
    "S2_B1", "S2_B2", "S2_B3", "S2_B4", "S2_B5", "S2_B6",
    "S2_B7", "S2_B8", "S2_B8A", "S2_B9", "S2_B11", "S2_B12",
    "S1_VV", "S1_VH",
]
SCENARIOS = tuple(SCENARIO_REGIONS)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_preflight(
    data_root: Path, base_manifest: Path, scenario_root: Path, output_dir: Path,
) -> dict:
    data_root = data_root.expanduser().resolve()
    base_manifest = base_manifest.expanduser().resolve()
    scenario_root = scenario_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()

    source_validation = verify_against_source(base_manifest, data_root)
    sensor_contract = {}
    for mode in ("s1", "s2", "s1_s2"):
        canonical, indices, names = sensor_band_selection(mode, CANONICAL_BANDS, 14)
        sensor_contract[canonical] = {"indices": list(indices), "bands": list(names or ())}
    if sensor_contract["s1"]["indices"] != [12, 13]:
        raise ValueError("S1 band contract is not VV/VH at saved indices 12/13.")
    if sensor_contract["s2"]["indices"] != list(range(12)):
        raise ValueError("S2 band contract is not the 12 canonical optical bands.")

    scenario_results = {}
    lock_hashes = {}
    for name in SCENARIOS:
        scenario_dir = scenario_root / name
        scenario_results[name] = {
            "scenario_validation": validate_scenario_directory(
                scenario_dir, base_manifest
            )
        }
        module = GediSentinelDataModule(
            data_root=str(data_root), split_manifest_dir=str(scenario_dir),
            expected_channels=14, expected_input_bands=CANONICAL_BANDS,
            sensor_mode="s1_s2", batch_size=1, num_workers=0,
            max_agbd=500.0, split_crs="EPSG:32648",
        )
        module.setup("fit")
        if module.split_summary["split_scope"] != "manifest":
            raise ValueError(f"{name}: data module did not use the locked manifest.")
        sample = module.train_dataset[0]
        if tuple(sample["image"].shape)[0] != 14 or not torch.isfinite(sample["image"]).all():
            raise ValueError(f"{name}: invalid S1+S2 training sample.")
        counts = module.split_summary["counts"]
        for split in ("train", "val", "test"):
            if counts[split]["labeled_patches"] <= 0 or counts[split]["valid_label_pixels"] <= 0:
                raise ValueError(f"{name}: empty labeled {split} split.")
        scenario_results[name].update(
            counts=counts,
            normalization_channels=len(module.normalization_mean),
            selected_band_indices=list(module.input_band_indices),
            target_scale=module.target_scale,
        )
        lock = (scenario_dir / "scenario.lock.json").resolve()
        lock_hashes[str(lock)] = _sha256(lock)

    created = datetime.now(timezone.utc).isoformat()
    audit_marker = {
        "status": "passed", "created_at_utc": created,
        "checks": {
            "alignment": True, "masking": True, "band_configuration": True,
        },
        "sensor_contract": sensor_contract,
        "scenarios": scenario_results,
    }
    leakage_marker = {
        "status": "passed", "created_at_utc": created,
        "checks": {
            "shot_disjoint": source_validation["checks"]["shot_overlap"] == 0,
            "spatial_block_disjoint": source_validation["checks"]["spatial_block_overlap"] == 0,
            "cross_region_checked": source_validation["checks"]["cross_region_shot_overlap"] == 0,
        },
        "source_fingerprint_sha256": source_validation["source_fingerprint_sha256"],
        "scenario_lock_sha256": lock_hashes,
    }
    if not all(audit_marker["checks"].values()) or not all(leakage_marker["checks"].values()):
        raise ValueError("Preflight did not pass every required gate.")
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output_dir / "audit_passed.json", audit_marker)
    _write_json_atomic(output_dir / "leakage_passed.json", leakage_marker)
    return {"status": "passed", "audit": audit_marker, "leakage": leakage_marker}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--base-manifest", required=True, type=Path)
    parser.add_argument("--scenario-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("validation"))
    args = parser.parse_args()
    result = run_preflight(
        args.data_root, args.base_manifest, args.scenario_root, args.output_dir
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
