"""GPU smoke of all four VN SoftCon configs, including offline strict restore."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--base-manifest-dir", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from dataset.build_vn_training_manifest import build_vn_training_manifest
    from dataset.sentinel_gedi import GediSentinelDataModule
    from lightning_model import DepthAnythingV2Module
    from model.softcon_fusion import INPUT_BANDS

    if not torch.cuda.is_available():
        raise RuntimeError("Smoke must run inside a Slurm GPU allocation.")
    torch.set_num_threads(4)
    repository = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    proof = {"status": "running", "gpu": torch.cuda.get_device_name(), "runs": []}
    write_json(output / "smoke_summary.json", proof)
    audited = output / "audited_manifest"
    audit = build_vn_training_manifest(args.base_manifest_dir, audited, data_root=args.data_root)
    if ((audited / "patches.jsonl").read_bytes()
            != (args.manifest_dir / "patches.jsonl").read_bytes()):
        raise ValueError("Server audited membership differs from the exported VN manifest.")
    proof["manifest_audit"] = audit
    data = GediSentinelDataModule(
        str(args.data_root), split_manifest_dir=args.manifest_dir,
        expected_input_bands=INPUT_BANDS, allow_empty_test=True, max_agbd=500.,
    )
    data.setup("fit")
    statistics = data.export_training_statistics(output / "training_statistics.json")
    # Retain one real validation sample for the strict offline restore check.
    batch = next(iter(data.val_dataloader()))
    del data
    for name in ("softcon_vit_dpt", "softcon_vit_dpt_partial",
                 "softcon_resnet_unet", "softcon_resnet_unet_partial"):
        run_dir = output / name
        command = [sys.executable, "-u", "main.py", f"--config-name={name}",
                   f"output_dir={run_dir}", f"dataset.data_root={args.data_root}",
                   f"dataset.split_manifest_dir={args.manifest_dir}",
                   "dataset.batch_size=4", "dataset.num_workers=0", "trainer.max_epochs=1",
                   "trainer.limit_train_batches=2", "trainer.limit_val_batches=2",
                   "trainer.enable_progress_bar=false", "early_stopping.enabled=false"]
        with (output / f"{name}.log").open("w") as stream:
            subprocess.run(command, cwd=repository, stdout=stream, stderr=subprocess.STDOUT, check=True)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        run_statistics = json.loads((run_dir / "training_statistics.json").read_text())
        if run_statistics["payload_sha256"] != statistics["payload_sha256"]:
            raise ValueError("Statistics changed between shared VN preflight and training.")
        if metrics["training_summary"]["optimizer_steps"] != 2 or "independent_test" in metrics:
            raise ValueError("Smoke steps/test protocol differ from the requested fit-only check.")
        checkpoint_path = Path(metrics["training_summary"]["best_checkpoint"])
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        parameters = dict(checkpoint["hyper_parameters"])
        if parameters["training_statistics_sha256"] != statistics["payload_sha256"]:
            raise ValueError("Checkpoint lost the training-statistics binding.")
        parameters.update(pretrained=False, checkpoint_path=None)
        with patch("urllib.request.urlopen", side_effect=AssertionError("Offline restore attempted a download")):
            restored = DepthAnythingV2Module(**parameters).cuda().eval()
        restored.load_state_dict(checkpoint["state_dict"], strict=True)
        with torch.inference_mode():
            prediction = restored._predict(batch["image"].cuda(), tuple(batch["mask"].shape[-2:]))
        if prediction.shape != batch["mask"].shape or not torch.isfinite(prediction).all():
            raise ValueError("Offline strict checkpoint prediction failed.")
        entry = {"config": name, "status": "passed", "optimizer_steps": 2,
                 "training_batch_size": 4,
                 "val_rmse_smoke_mg_ha": metrics["val_RMSE"],
                 "val_valid_pixels": metrics["val_valid_pixels"],
                 "runtime": metrics["runtime"], "offline_strict_restore": "passed",
                 "checkpoint": str(checkpoint_path),
                 "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                 "training_statistics_sha256": statistics["payload_sha256"]}
        proof["runs"].append(entry)
        write_json(output / "smoke_summary.json", proof)
        del checkpoint, restored, prediction
        torch.cuda.empty_cache()
    proof.update(status="passed", elapsed_seconds=time.perf_counter()-started,
                 footprint_status=audit["footprint_audit"]["status"],
                 independent_indonesia_test="deferred; no Indonesia data used",
                 smoke_metrics_are_performance_estimates=False)
    write_json(output / "smoke_summary.json", proof)
    print(json.dumps(proof, indent=2), flush=True)


if __name__ == "__main__":
    main()
