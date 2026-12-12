"""Sentinel imagery and GEDI AGBD datasets with locked splits and sensor selection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import lightning as L
import numpy as np
import rasterio
import torch
from rasterio.warp import transform_bounds
from torch.utils.data import DataLoader, Dataset
from .split_manifest import load_patch_assignments, split_patch_pairs


SENSOR_MODES = ("s1", "s2", "s1_s2")


def canonical_sensor_mode(sensor_mode: str) -> str:
    """Return the stable configuration name for a supported sensor subset."""
    if not isinstance(sensor_mode, str):
        raise ValueError(f"sensor_mode must be one of {SENSOR_MODES}.")
    normalized = sensor_mode.strip().lower().replace("+", "_").replace("-", "_")
    normalized = {"all": "s1_s2", "s1s2": "s1_s2"}.get(normalized, normalized)
    if normalized not in SENSOR_MODES:
        raise ValueError(f"sensor_mode must be one of {SENSOR_MODES}; got {sensor_mode!r}.")
    return normalized


def sensor_band_selection(
    sensor_mode: str,
    input_bands: Sequence[str] | None,
    expected_channels: int,
) -> tuple[str, tuple[int, ...], tuple[str, ...] | None]:
    """Resolve a sensor subset by canonical band names, never by assumed positions."""
    mode = canonical_sensor_mode(sensor_mode)
    if isinstance(expected_channels, bool) or not isinstance(expected_channels, int) or expected_channels < 1:
        raise ValueError("expected_channels must be a positive integer.")
    if input_bands is None:
        if mode != "s1_s2":
            raise ValueError(
                "dataset.expected_input_bands is required for S1-only or S2-only selection."
            )
        return mode, tuple(range(expected_channels)), None

    bands = tuple(input_bands)
    if len(bands) != expected_channels or any(not isinstance(name, str) or not name for name in bands):
        raise ValueError("expected_input_bands must have one nonempty name per stored input channel.")
    if len(set(bands)) != len(bands):
        raise ValueError("expected_input_bands must not contain duplicate band names.")
    if mode == "s1_s2":
        indices = tuple(range(expected_channels))
    else:
        prefix = "S1_" if mode == "s1" else "S2_"
        indices = tuple(index for index, name in enumerate(bands) if name.upper().startswith(prefix))
    if not indices:
        raise ValueError(f"No {mode.upper()} bands were found in expected_input_bands={list(bands)}.")
    return mode, indices, tuple(bands[index] for index in indices)


def _validated_band_indices(
    stored_channels: int, input_band_indices: Sequence[int] | None
) -> tuple[int, ...]:
    indices = tuple(range(stored_channels)) if input_band_indices is None else tuple(input_band_indices)
    if (
        not indices
        or any(isinstance(index, bool) or not isinstance(index, (int, np.integer)) for index in indices)
        or len(set(indices)) != len(indices)
        or any(index < 0 or index >= stored_channels for index in indices)
    ):
        raise ValueError(
            f"input_band_indices must be unique integers in [0, {stored_channels}); got {indices}."
        )
    return tuple(int(index) for index in indices)


@dataclass(frozen=True)
class PatchPair:
    region: str
    name: str
    sentinel_path: Path
    gedi_path: Path
    input_valid_mask_path: Path
    metadata_path: Path
    bounds: tuple[float, float, float, float]
    valid_pixels: int

    @property
    def patch_id(self) -> str:
        return f"{self.region}/{self.name}"


def valid_gedi_mask(gedi: np.ndarray, max_agbd: float | None = None) -> np.ndarray:
    """Keep finite nonnegative labels, optionally excluding AGBD above a ceiling."""
    valid = np.isfinite(gedi) & (gedi >= 0)
    if max_agbd is not None:
        if not np.isfinite(max_agbd) or max_agbd < 0:
            raise ValueError("max_agbd must be finite and nonnegative, or None.")
        valid &= gedi <= max_agbd
    return valid


def _input_mask(image: np.ndarray, path: Path) -> np.ndarray:
    mask = np.load(path, mmap_mode="r", allow_pickle=False)
    if mask.shape != image.shape[-2:] or mask.dtype != np.bool_:
        raise ValueError(f"{path}: expected a boolean input-valid mask of shape {image.shape[-2:]}.")
    # Filled zero bands are invalid only where the explicit mask says so.
    return np.asarray(mask) & np.all(np.isfinite(image), axis=0)


def _validated_bounds(metadata: dict, path: Path, split_crs: rasterio.crs.CRS) -> tuple:
    if (metadata.get("target") != "agbd" or metadata.get("target_units") != "Mg/ha"
            or metadata.get("label_product") != "GEDI_L4A"):
        raise ValueError(f"{path}: require target=agbd, target_units=Mg/ha, label_product=GEDI_L4A.")
    try:
        crs_value = metadata["crs"]
        crs = rasterio.crs.CRS.from_user_input(crs_value["value"] if isinstance(crs_value, dict) else crs_value)
        bounds = tuple(float(metadata["bounds"][k]) for k in ("left", "bottom", "right", "top"))
        if not all(np.isfinite(bounds)) or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError("invalid footprint bounds")
        projected = tuple(transform_bounds(crs, split_crs, *bounds, densify_pts=21))
        if not all(np.isfinite(projected)) or projected[0] >= projected[2] or projected[1] >= projected[3]:
            raise ValueError("invalid projected footprint bounds")
        return projected
    except (KeyError, TypeError, ValueError, rasterio.errors.CRSError) as exc:
        raise ValueError(f"{path}: require valid full-patch CRS and bounds for geographic splitting.") from exc


def discover_patch_pairs(
    data_root: str | Path, regions: str | Sequence[str] | None = None,
    expected_channels: int = 14, split_crs: str = "EPSG:32648", max_agbd: float | None = None,
    expected_input_bands: Sequence[str] | None = None,
) -> list[PatchPair]:
    """Read processed patches recursively, including country folders and unlabeled patches."""
    root = Path(data_root).expanduser().resolve()
    metric_crs = rasterio.crs.CRS.from_user_input(split_crs)
    if not metric_crs.is_projected or not np.isclose(metric_crs.linear_units_factor[1], 1.0):
        raise ValueError("split_crs must be a projected CRS whose units are metres.")
    if regions is None:
        directories = sorted(path.parent for path in root.rglob("input") if path.is_dir())
    else:
        names = [regions] if isinstance(regions, str) else list(regions)
        directories = [root / name for name in names]
    pairs: list[PatchPair] = []
    seen_ids: set[str] = set()
    band_order = list(expected_input_bands) if expected_input_bands is not None else None
    if band_order is not None and len(band_order) != expected_channels:
        raise ValueError("expected_input_bands must have one name per input channel.")
    for directory in directories:
        region = directory.relative_to(root).as_posix()
        folders = {name: directory / name for name in ("input", "gedi", "input_valid_mask", "metadata")}
        for folder in folders.values():
            if not folder.is_dir():
                raise FileNotFoundError(f"Expected processed data folder {folder}.")
        files = {name: {p.stem: p for p in folder.glob("*.json" if name == "metadata" else "*.npy")}
                 for name, folder in folders.items()}
        stems = set(files["input"])
        for name, paths in files.items():
            if set(paths) != stems:
                raise ValueError(f"Unpaired processed files in {directory}/{name}: "
                                 f"missing={sorted(stems - set(paths))}, extra={sorted(set(paths) - stems)}")
        for stem in sorted(stems):
            image = np.load(files["input"][stem], mmap_mode="r", allow_pickle=False)
            target = np.load(files["gedi"][stem], mmap_mode="r", allow_pickle=False)
            if image.ndim != 3 or image.shape[0] != expected_channels:
                raise ValueError(f"{files['input'][stem]} has shape {image.shape}; expected ({expected_channels}, H, W).")
            if target.ndim != 2 or image.shape[-2:] != target.shape:
                raise ValueError(f"Spatial mismatch for {region}/{stem}: input={image.shape}, AGBD={target.shape}.")
            valid = valid_gedi_mask(target, max_agbd) & _input_mask(image, files["input_valid_mask"][stem])
            metadata_path = files["metadata"][stem]
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            names = metadata.get("bands", {}).get("input")
            if not isinstance(names, list) or len(names) != expected_channels or any(not name for name in names):
                raise ValueError(f"{metadata_path}: require named input bands for every channel.")
            if band_order is None:
                band_order = names
            if names != band_order:
                raise ValueError(f"{metadata_path}: input band order {names} differs from expected {band_order}.")
            bounds = _validated_bounds(metadata, metadata_path, metric_crs)
            pair = PatchPair(region, f"{stem}.npy", files["input"][stem], files["gedi"][stem],
                             files["input_valid_mask"][stem], metadata_path, bounds, int(valid.sum()))
            if pair.patch_id in seen_ids:
                raise ValueError(f"Duplicate patch selection: {pair.patch_id}.")
            seen_ids.add(pair.patch_id)
            pairs.append(pair)
    if not pairs:
        raise ValueError(f"No processed .npy patches found below {root}.")
    return pairs


def compute_channel_stats(
    pairs: Iterable[PatchPair], expected_channels: int,
    input_band_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Training-only statistics for selected bands use the common full-input mask."""
    indices = _validated_band_indices(expected_channels, input_band_indices)
    channel_sum = np.zeros(len(indices), dtype=np.float64)
    channel_squared_sum = np.zeros(len(indices), dtype=np.float64)
    pixel_count = 0
    for pair in pairs:
        image = np.asarray(np.load(pair.sentinel_path, mmap_mode="r", allow_pickle=False), dtype=np.float64)
        if image.ndim != 3 or image.shape[0] != expected_channels:
            raise ValueError(
                f"{pair.sentinel_path} has shape {image.shape}; expected ({expected_channels}, H, W)."
            )
        # Compute validity before selection so every sensor ablation uses the
        # same eligible target pixels, even if an unused channel is non-finite.
        values = image[list(indices)][:, _input_mask(image, pair.input_valid_mask_path)]
        channel_sum += values.sum(axis=1)
        channel_squared_sum += np.square(values).sum(axis=1)
        pixel_count += values.shape[1]
    if pixel_count == 0:
        raise ValueError("No valid training input pixels are available for normalization.")
    mean = channel_sum / pixel_count
    variance = channel_squared_sum / pixel_count - np.square(mean)
    return mean.astype(np.float32), np.sqrt(np.maximum(variance, 1e-12)).astype(np.float32)


def compute_target_stats(
    pairs: Iterable[PatchPair], quantile: float, max_agbd: float | None = None,
) -> tuple[float, float, int]:
    if not 0 < quantile <= 1:
        raise ValueError("target_scale_quantile must be in (0, 1].")
    values = []
    for pair in pairs:
        image = np.load(pair.sentinel_path, mmap_mode="r", allow_pickle=False)
        target = np.load(pair.gedi_path, mmap_mode="r", allow_pickle=False)
        valid = valid_gedi_mask(target, max_agbd) & _input_mask(image, pair.input_valid_mask_path)
        values.append(np.asarray(target[valid], dtype=np.float64))
    labels = np.concatenate(values)
    if not labels.size:
        raise ValueError("No valid training AGBD labels are available for biomass scaling.")
    # Scaling never clips the retained labels. Zero-heavy training data
    # still needs a positive denominator.
    scale = max(float(np.quantile(labels, quantile)), 1.0)
    return scale, float(labels.mean()), int(labels.size)


class GediSentinelDataset(Dataset):
    def __init__(self, pairs: Sequence[PatchPair], mean: np.ndarray, std: np.ndarray,
                 max_agbd: float | None = None,
                 input_band_indices: Sequence[int] | None = None) -> None:
        self.pairs = list(pairs)
        self.max_agbd = max_agbd
        mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float32)
        if mean.ndim != 1 or std.shape != mean.shape or not np.isfinite(mean).all():
            raise ValueError("Normalization mean/std must be finite one-dimensional arrays of equal length.")
        if not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("Normalization standard deviations must be finite and positive.")
        self.input_band_indices = None if input_band_indices is None else tuple(input_band_indices)
        if self.input_band_indices is not None and len(self.input_band_indices) != len(mean):
            raise ValueError("input_band_indices must have one entry per normalization channel.")
        self.mean = torch.from_numpy(mean).view(-1, 1, 1)
        self.std = torch.from_numpy(std).view(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        pair = self.pairs[index]
        image_np = np.asarray(np.load(pair.sentinel_path, allow_pickle=False), dtype=np.float32)
        target_np = np.asarray(np.load(pair.gedi_path, allow_pickle=False), dtype=np.float32)
        if image_np.ndim != 3:
            raise ValueError(f"{pair.sentinel_path} must have shape (channels, H, W).")
        input_valid = _input_mask(image_np, pair.input_valid_mask_path)
        valid = valid_gedi_mask(target_np, self.max_agbd) & input_valid
        indices = _validated_band_indices(image_np.shape[0], self.input_band_indices)
        if len(indices) != self.mean.shape[0]:
            raise ValueError(
                "Selected input bands do not match normalization channels; pass input_band_indices "
                "when loading a sensor-ablation run."
            )
        image = torch.from_numpy(image_np[list(indices)].copy())
        image = torch.where(torch.isfinite(image), image, self.mean)
        image = (image - self.mean) / self.std
        image[:, ~torch.from_numpy(input_valid.copy())] = 0.0
        return {"image": image, "mask": torch.from_numpy(target_np.copy()),
                "valid_mask": torch.from_numpy(valid.copy()), "patch_id": pair.patch_id}


class GediSentinelDataModule(L.LightningDataModule):
    def __init__(
        self, data_root: str, regions: str | Sequence[str] | None = None,
        expected_channels: int = 14, batch_size: int = 1, num_workers: int = 0,
        split_crs: str = "EPSG:32648", target_scale_quantile: float = 0.95,
        max_agbd: float | None = None,
        expected_input_bands: Sequence[str] | None = None,
        sensor_mode: str = "s1_s2",
        split_manifest_dir: str | Path | None = None,
        allow_empty_test: bool = False,
    ) -> None:
        super().__init__()
        self.data_root, self.regions = data_root, regions
        self.expected_channels, self.batch_size, self.num_workers = expected_channels, batch_size, num_workers
        self.split_crs, self.target_scale_quantile = split_crs, target_scale_quantile
        self.max_agbd = max_agbd
        self.expected_input_bands = None if expected_input_bands is None else tuple(expected_input_bands)
        if split_manifest_dir is None:
            raise ValueError("split_manifest_dir is required; paper runs never create a split at training time.")
        self.split_manifest_dir = split_manifest_dir
        self.allow_empty_test = allow_empty_test
        self.sensor_mode, self.input_band_indices, selected_names = sensor_band_selection(
            sensor_mode, self.expected_input_bands, expected_channels
        )
        self.selected_input_bands = selected_names
        self.input_channels = len(self.input_band_indices)
        self._is_ready = False

    def setup(self, stage: str | None = None) -> None:
        if self._is_ready:
            if stage == "test" and not len(self.test_dataset):
                raise ValueError("No independent test is attached; configure the separate Indonesia evaluation.")
            return
        all_pairs = discover_patch_pairs(self.data_root, self.regions, self.expected_channels, self.split_crs,
                                         self.max_agbd, self.expected_input_bands)
        required_splits = ("train", "val") if self.allow_empty_test else ("train", "val", "test")
        geographic, audit = split_patch_pairs(all_pairs, self.split_manifest_dir, required_splits=required_splits)
        labeled = {name: [p for p in geographic[name] if p.valid_pixels > 0] for name in ("train", "val", "test")}
        for name, pairs in labeled.items():
            if name == "test" and self.allow_empty_test and stage != "test":
                continue
            if not pairs:
                raise ValueError(
                    f"{name} has no valid AGBD labels in locked manifest {self.split_manifest_dir}. "
                    "Revise the versioned split protocol; no random fallback is used."
                )
        # Include unlabeled inputs only from the training geographic region;
        # held-out inputs and labels never influence normalization/scaling.
        mean, std = compute_channel_stats(
            geographic["train"], self.expected_channels, self.input_band_indices
        )
        self.target_scale, self.train_target_mean, train_labels = compute_target_stats(
            labeled["train"], self.target_scale_quantile, self.max_agbd
        )
        for name, pairs in labeled.items():
            setattr(self, f"{name}_dataset", GediSentinelDataset(
                pairs, mean, std, self.max_agbd, self.input_band_indices,
            ))
        self.predict_dataset = GediSentinelDataset(
            all_pairs, mean, std, self.max_agbd, self.input_band_indices,
        )
        self.normalization_mean, self.normalization_std = mean, std
        self._training_pairs = geographic["train"]
        self._fit_geographic_pairs = geographic["train"] + geographic["val"]
        self._train_label_pixels = train_labels
        self.split_summary = {
            **audit,
            "split_scope": "manifest",
            "split_crs": self.split_crs,
            "target": "agbd", "target_units": "Mg/ha",
            "max_agbd": self.max_agbd,
            "sensor_mode": self.sensor_mode,
            "stored_input_bands": list(self.expected_input_bands) if self.expected_input_bands else None,
            "selected_input_bands": list(self.selected_input_bands) if self.selected_input_bands else None,
            "selected_band_indices": list(self.input_band_indices),
            "model_input_channels": self.input_channels,
            "target_scale": self.target_scale, "target_scale_quantile": self.target_scale_quantile,
            "train_target_mean": self.train_target_mean, "train_label_pixels": train_labels,
            "normalization_mean": mean.tolist(), "normalization_std": std.tolist(),
            "counts": {name: {"all_patches": len(pairs), "labeled_patches": sum(p.valid_pixels > 0 for p in pairs),
                              "valid_label_pixels": sum(p.valid_pixels for p in pairs)} for name, pairs in geographic.items()},
            "patches": [{"patch_id": p.patch_id, "split": name, "bounds_m": list(p.bounds),
                         "valid_label_pixels": p.valid_pixels,
                         "fit_eligible": name != "excluded" and p.valid_pixels > 0}
                        for name, pairs in geographic.items() for p in pairs],
            "prediction_patch_ids": [p.patch_id for p in all_pairs],
        }
        self._is_ready = True
        print(f"AGBD patches: predict={len(all_pairs)}, train={len(labeled['train'])}, "
              f"val={len(labeled['val'])}, test={len(labeled['test'])}, "
              f"buffer-excluded={len(geographic['excluded'])}; train scale={self.target_scale:.3f} Mg/ha.")

    def _loader(self, dataset: Dataset, shuffle: bool = False) -> DataLoader:
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          pin_memory=torch.cuda.is_available(), persistent_workers=self.num_workers > 0)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset)

    def test_dataloader(self) -> DataLoader:
        if not len(self.test_dataset):
            raise ValueError("No independent test is attached; configure the separate Indonesia evaluation.")
        return self._loader(self.test_dataset)

    def predict_dataloader(self) -> DataLoader:
        return self._loader(self.predict_dataset)

    def export_training_statistics(self, path: str | Path) -> dict:
        """Persist exact training statistics and identities for deferred evaluation."""
        if not self._is_ready:
            raise RuntimeError("Call setup('fit') before exporting training statistics.")
        assignments, audit = load_patch_assignments(
            self.split_manifest_dir, required_splits=("train", "val")
        )
        train_regions = set()
        for pair in self._training_pairs:
            metadata = json.loads(pair.metadata_path.read_text(encoding="utf-8"))
            country = metadata.get("country_id")
            aoi = metadata.get("aoi_id") or metadata.get("province_id")
            train_regions.add(f"{country}/{aoi}")
        payload = {
            "schema_version": 1, "statistics_scope": "manifest train only",
            "target": "agbd", "target_units": "Mg/ha",
            "normalization": "per_band_zscore_from_valid_training_inputs",
            "normalization_mean": self.normalization_mean.tolist(),
            "normalization_std": self.normalization_std.tolist(),
            "expected_channels": self.expected_channels,
            "stored_input_bands": list(self.expected_input_bands) if self.expected_input_bands else None,
            "selected_input_bands": list(self.selected_input_bands) if self.selected_input_bands else None,
            "selected_band_indices": list(self.input_band_indices),
            "sensor_mode": self.sensor_mode,
            "max_agbd": self.max_agbd, "target_scale_quantile": self.target_scale_quantile,
            "target_scale": self.target_scale, "train_target_mean": self.train_target_mean,
            "train_label_pixels": self._train_label_pixels,
            "train_mean_valid_pixels": self._train_label_pixels / len(self.train_dataset),
            "training_region_ids": sorted(train_regions),
            "training_patch_ids": sorted(pair.patch_id for pair in self._training_pairs),
            "training_shot_numbers": sorted({str(shot) for row in assignments.values()
                                              if row["split"] == "train" for shot in row.get("shot_numbers", [])}),
            "validation_shot_numbers": sorted({str(shot) for row in assignments.values()
                                                if row["split"] == "val" for shot in row.get("shot_numbers", [])}),
            "vietnam_fit_footprints_wgs84": [
                list(transform_bounds(self.split_crs, "EPSG:4326", *pair.bounds, densify_pts=21))
                for pair in self._fit_geographic_pairs
            ],
            "source_assignment_sha256": audit["assignment_sha256"],
        }
        payload["payload_sha256"] = _statistics_digest(payload)
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return payload


def _statistics_digest(payload: dict) -> str:
    values = {key: value for key, value in payload.items() if key != "payload_sha256"}
    serialized = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_training_statistics(path: str | Path) -> dict:
    """Read an integrity-checked frozen training-statistics artifact."""
    statistics = json.loads(Path(path).read_text(encoding="utf-8"))
    if statistics.get("payload_sha256") != _statistics_digest(statistics):
        raise ValueError("Training statistics checksum mismatch.")
    if statistics.get("schema_version") != 1 or statistics.get("statistics_scope") != "manifest train only":
        raise ValueError("Unsupported training statistics artifact.")
    mean, std = np.asarray(statistics["normalization_mean"]), np.asarray(statistics["normalization_std"])
    indices = statistics["selected_band_indices"]
    if (mean.ndim != 1 or mean.shape != std.shape or len(mean) != len(indices)
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any()
            or not np.isfinite(statistics["target_scale"]) or statistics["target_scale"] <= 0):
        raise ValueError("Invalid saved normalization or target scale.")
    _validated_band_indices(statistics["expected_channels"], indices)
    bands = statistics.get("stored_input_bands")
    if bands is not None and (
        len(bands) != statistics["expected_channels"] or len(set(bands)) != len(bands)
        or statistics.get("selected_input_bands") != [bands[index] for index in indices]
    ):
        raise ValueError("Saved band names/indices are inconsistent.")
    if not np.isfinite(statistics["train_target_mean"]):
        raise ValueError("Saved training target mean must be finite.")
    for name in ("training_shot_numbers", "validation_shot_numbers"):
        if any(not isinstance(value, str) or not value.isdecimal() or int(value) <= 0
               for value in statistics.get(name, [])):
            raise ValueError("Saved shot IDs must be exact positive decimal strings.")
    return statistics


class IndependentGediDataModule(L.LightningDataModule):
    """Deferred Indonesia test using frozen Vietnam training statistics only.

    The supplied manifest must assign every input patch to test or excluded.
    This class has no fit path and never estimates statistics from test imagery.
    """

    def __init__(
        self, data_root: str | Path, statistics_path: str | Path,
        split_manifest_dir: str | Path, *, regions: str | Sequence[str] | None = None,
        expected_input_bands: Sequence[str] | None = None,
        expected_country_id: str = "Indonesia", split_crs: str = "EPSG:32752",
        batch_size: int = 1, num_workers: int = 0,
    ) -> None:
        super().__init__()
        self.data_root, self.statistics_path, self.split_manifest_dir = data_root, statistics_path, split_manifest_dir
        self.regions, self.expected_input_bands = regions, expected_input_bands
        self.expected_country_id, self.split_crs = expected_country_id, split_crs
        self.batch_size, self.num_workers = batch_size, num_workers
        self._is_ready = False

    def setup(self, stage: str | None = None) -> None:
        if stage not in (None, "test", "predict"):
            raise ValueError("Independent Indonesia data supports test/predict only; fit is forbidden.")
        if self._is_ready:
            return
        statistics = load_training_statistics(self.statistics_path)
        if not statistics["training_region_ids"] or any(
            not region.startswith("VietNam/") for region in statistics["training_region_ids"]
        ):
            raise ValueError("Independent test requires statistics exclusively from Vietnam training regions.")
        bands = statistics["stored_input_bands"]
        if bands is None:
            raise ValueError("Independent test requires named stored bands in the saved training statistics.")
        if self.expected_input_bands is not None and list(self.expected_input_bands) != bands:
            raise ValueError("Independent test band order differs from saved Vietnam training bands.")
        pairs = discover_patch_pairs(
            self.data_root, self.regions, statistics["expected_channels"], self.split_crs,
            statistics["max_agbd"], bands,
        )
        geographic, audit = split_patch_pairs(pairs, self.split_manifest_dir, required_splits=("test",))
        if geographic["train"] or geographic["val"]:
            raise ValueError("Independent test manifest may contain only test and excluded patches.")
        assignments, _ = load_patch_assignments(self.split_manifest_dir, required_splits=("test",))
        train_shots = set(statistics["training_shot_numbers"]) | set(statistics.get("validation_shot_numbers", []))
        test_shots = set()
        for pair in pairs:
            metadata = json.loads(pair.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("country_id") != self.expected_country_id or self.expected_country_id == "VietNam":
                raise ValueError(f"Independent test has unexpected country for {pair.patch_id}.")
            row = assignments[pair.patch_id]
            region_id = f"{metadata.get('country_id')}/{metadata.get('aoi_id') or metadata.get('province_id')}"
            if row.get("region") != region_id:
                raise ValueError(f"Independent test metadata region differs from locked manifest: {pair.patch_id}.")
            if "shot_numbers" not in row:
                raise ValueError(f"Independent test manifest requires exact shot IDs: {pair.patch_id}.")
            if row["split"] == "test":
                test_shots.update(str(value) for value in row["shot_numbers"])
            shot_path = pair.sentinel_path.parent.parent / "shot_number" / pair.name
            shots = np.load(shot_path, mmap_mode="r", allow_pickle=False)
            image = np.load(pair.sentinel_path, mmap_mode="r", allow_pickle=False)
            target = np.load(pair.gedi_path, mmap_mode="r", allow_pickle=False)
            valid = valid_gedi_mask(target, statistics["max_agbd"]) & _input_mask(image, pair.input_valid_mask_path)
            if shots.shape != target.shape or shots.dtype.kind not in "iu" or shots.dtype.itemsize != 8:
                raise ValueError(f"Independent test requires aligned exact int64/uint64 shot array: {shot_path}.")
            raw_ids = {str(int(value)) for value in np.unique(shots[valid]) if value > 0}
            if len(shots[valid]) and np.any(shots[valid] <= 0):
                raise ValueError(f"Independent test has missing valid GEDI shot IDs: {pair.patch_id}.")
            if raw_ids != {str(value) for value in row["shot_numbers"]}:
                raise ValueError(f"Independent test shot array differs from locked manifest: {pair.patch_id}.")
            bounds = transform_bounds(self.split_crs, "EPSG:4326", *pair.bounds, densify_pts=21)
            for reference in statistics.get("vietnam_fit_footprints_wgs84", []):
                if (min(bounds[2], reference[2]) > max(bounds[0], reference[0])
                        and min(bounds[3], reference[3]) > max(bounds[1], reference[1])):
                    raise ValueError(f"Independent test footprint overlaps Vietnam fit data: {pair.patch_id}.")
        overlap = train_shots & test_shots
        if overlap:
            raise ValueError(f"Independent test shares Vietnam train/validation shot IDs: {sorted(overlap)[:10]}")
        labeled = [pair for pair in geographic["test"] if pair.valid_pixels > 0]
        if not labeled:
            raise ValueError("Independent test has no valid GEDI labels.")
        mean = np.asarray(statistics["normalization_mean"], dtype=np.float32)
        std = np.asarray(statistics["normalization_std"], dtype=np.float32)
        kwargs = {"max_agbd": statistics["max_agbd"], "input_band_indices": statistics["selected_band_indices"]}
        self.test_dataset = GediSentinelDataset(labeled, mean, std, **kwargs)
        self.predict_dataset = GediSentinelDataset(geographic["test"], mean, std, **kwargs)
        self.normalization_mean, self.normalization_std = mean, std
        self.target_scale, self.train_target_mean = statistics["target_scale"], statistics["train_target_mean"]
        self.training_statistics = statistics
        self.split_summary = {
            **audit, "statistics_source": "saved Vietnam train only; no test statistics computed",
            "training_statistics_sha256": statistics["payload_sha256"],
            "train_test_shot_overlap": 0, "test_shots": len(test_shots),
            "test_labeled_patches": len(labeled),
        }
        self._is_ready = True

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                          pin_memory=torch.cuda.is_available())

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(self.predict_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                          pin_memory=torch.cuda.is_available())
