"""Evaluate an independent Indonesia manifest with saved Vietnam statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightning as L
import numpy as np
import torch

from dataset.sentinel_gedi import IndependentGediDataModule
from lightning_model import DepthAnythingV2Module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--statistics-path", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--split-manifest-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--regions", nargs="+", required=True,
                        help="Explicit East Indonesia AOI directories relative to data-root.")
    parser.add_argument("--split-crs", default="EPSG:32752")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--accelerator", choices=("cpu", "gpu", "auto"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers nonnegative")
    data = IndependentGediDataModule(
        args.data_root, args.statistics_path, args.split_manifest_dir,
        regions=args.regions, split_crs=args.split_crs,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )
    data.setup("test")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    parameters = dict(checkpoint["hyper_parameters"])
    if not parameters.get("architecture", "").startswith("softcon_"):
        raise ValueError("This independent evaluator expects a SoftCon fusion checkpoint.")
    if parameters.get("training_statistics_sha256") != data.training_statistics["payload_sha256"]:
        raise ValueError("Checkpoint is not bound to this Vietnam training-statistics artifact.")
    for key in ("target_scale", "train_target_mean", "train_mean_valid_pixels"):
        if not np.isclose(parameters[key], data.training_statistics[key], rtol=1e-6, atol=1e-6):
            raise ValueError(f"Checkpoint and saved training statistics disagree about {key}.")
    if (parameters["in_channels"] != len(data.normalization_mean)
            or list(parameters["input_bands"]) != data.training_statistics["selected_input_bands"]):
        raise ValueError("Checkpoint input bands disagree with saved Vietnam normalization.")
    # Rebuild locally, then restore every tensor. No pretrained download at test.
    parameters.update(pretrained=False, checkpoint_path=None)
    model = DepthAnythingV2Module(**parameters)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    del checkpoint
    trainer = L.Trainer(accelerator=args.accelerator, devices=1, logger=False,
                        enable_checkpointing=False, enable_model_summary=False)
    metrics = trainer.test(model, datamodule=data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "status": "completed", "evaluation": "deferred_independent_east_indonesia",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "training_statistics_sha256": data.training_statistics["payload_sha256"],
        "regions": args.regions, "audit": data.split_summary, "metrics": metrics,
        "normalization_mean": data.normalization_mean.tolist(),
        "normalization_std": data.normalization_std.tolist(),
        "target_scale": data.target_scale,
    }
    (args.output_dir / "independent_test.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
