"""Lock a deferred Indonesia test inventory using frozen Vietnam fit identities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from .build_split_manifests import (
    _counts, _manifest_rows, _sha256, _write_json, _write_jsonl,
    assert_no_leakage, build_components, scan_processed_data,
)
from .sentinel_gedi import IndependentGediDataModule, load_training_statistics


def build_independent_test_manifest(
    data_root: str | Path, statistics_path: str | Path, output_dir: str | Path, *,
    split_crs: str = "EPSG:32752", block_size_m: float = 2520,
    expected_country_id: str = "Indonesia",
) -> dict:
    """Create a test-only lock; verify country, raw shot IDs and VN disjointness."""
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite independent test manifest: {output}")
    statistics = load_training_statistics(statistics_path)
    records, scan = scan_processed_data(
        data_root, split_crs=split_crs, block_size_m=block_size_m,
        max_agbd=statistics["max_agbd"], allow_missing_shot_ids=False,
    )
    if expected_country_id == "VietNam" or any(
        record.region.split("/", 1)[0] != expected_country_id for record in records
    ):
        raise ValueError("Independent test inventory has unexpected country.")
    components, shot_to_component, block_to_component = build_components(records)
    assignment = {component.component_id: "test" for component in components}
    shots, patches = _manifest_rows(records, components, shot_to_component, block_to_component, assignment)
    checks = assert_no_leakage(shots, patches)
    vietnam_ids = set(statistics["training_shot_numbers"]) | set(statistics.get("validation_shot_numbers", []))
    overlap = vietnam_ids & {row["shot_number"] for row in shots}
    if overlap:
        raise ValueError(f"Independent test shares Vietnam shot IDs: {sorted(overlap)[:10]}")
    summary = {
        "schema_version": 2, "protocol": "independent_indonesia_test_v1",
        "configuration": {"split_crs": split_crs, "block_size_m": block_size_m,
                          "max_agbd": statistics["max_agbd"], "expected_country_id": expected_country_id},
        "source": scan, "counts": _counts(shots, patches), "checks": checks,
        "training_statistics_payload_sha256": statistics["payload_sha256"],
        "training_statistics_file_sha256": _sha256(Path(statistics_path)),
        "policy": {"required_splits": ["test"], "statistics": "frozen Vietnam train artifact",
                   "model_selection": "forbidden on independent test", "train_val_shot_overlap": 0},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after the exact evaluation loader accepts the inventory.
    # A failed validation leaves no seemingly valid final locked artifact.
    with tempfile.TemporaryDirectory(prefix=".independent-manifest-", dir=output.parent) as temporary:
        staging = Path(temporary)
        _write_jsonl(staging / "patches.jsonl", patches)
        _write_jsonl(staging / "all_shots.jsonl", shots)
        _write_jsonl(staging / "test.jsonl", shots)
        _write_json(staging / "summary.json", summary)
        names = ("patches.jsonl", "all_shots.jsonl", "test.jsonl", "summary.json")

        def write_lock():
            _write_json(staging / "manifest.lock.json", {
                "schema_version": 2, "required_splits": ["test"],
                "sha256": {name: _sha256(staging / name) for name in names},
            })

        write_lock()
        module = IndependentGediDataModule(
            data_root, statistics_path, staging, split_crs=split_crs,
            expected_country_id=expected_country_id,
        )
        module.setup("test")
        summary["checks"].update({"raw_shot_arrays_verified": len(patches),
                                  "vietnam_fit_footprint_overlap": 0, "vietnam_fit_shot_overlap": 0,
                                  "frozen_training_statistics_verified": True})
        _write_json(staging / "summary.json", summary)
        write_lock()
        if output.exists():
            output.rmdir()  # Only an empty destination is permitted, including at publication time.
        staging.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--statistics-path", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split-crs", default="EPSG:32752")
    parser.add_argument("--block-size-m", default=2520, type=float)
    parser.add_argument("--expected-country-id", default="Indonesia")
    args = parser.parse_args()
    print(json.dumps(build_independent_test_manifest(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
