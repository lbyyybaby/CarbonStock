"""Spatially grouped, source-only Q1 leave-one-domain-out experiments."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import csv
from pathlib import Path

import numpy as np

from analysis.shot_metrics import aggregate_shots, metric_summary, paired_difference, write_csv
from common.serialization import sha256, write_json
from experiments import south_vietnam as base


DOMAINS = {
    "south_vietnam": ("CaMau", "CanGio"),
    "east_indonesia": ("Bintuni",),
    "west_indonesia": ("Sumatra122", "Sumatra155"),
}
PERIODS = tuple(f"{year}_{year + 1}" for year in range(2019, 2025))
PATCH_M = 2520
CRS = {"CaMau": "EPSG:32648", "CanGio": "EPSG:32648", "Bintuni": "EPSG:32753",
       "Sumatra122": "EPSG:32748", "Sumatra155": "EPSG:32748"}
RECIPES = ("rf_fusion", "resnet_random_fusion", "resnet_softcon_fusion", "resnet_s2x2")
SOURCE_LR = 0.0001
PACK_FILES = ("inventory.json", "pixels.npz", "shot_reference.json")


@dataclass(frozen=True)
class PanelPatch:
    pair: object
    domain: str
    aoi: str
    period: str
    group: str | None
    x: np.ndarray
    y: np.ndarray
    shots: np.ndarray
    coordinates: np.ndarray


def _crs(metadata):
    value = metadata["crs"]
    return value["value"] if isinstance(value, dict) else value


def _group(bounds, origin, prefix):
    left, bottom, right, top = bounds
    x, y = origin
    cell = int(np.floor((left - x + .001) / PATCH_M)), int(np.floor((bottom - y + .001) / PATCH_M))
    opposite = int(np.floor((right - x - .001) / PATCH_M)), int(np.floor((top - y - .001) / PATCH_M))
    return f"{prefix}|x{cell[0]:+d}|y{cell[1]:+d}" if cell == opposite else None


def scan_panel(data_root, *, domains=DOMAINS, periods=None):
    """Read exact IDs and raster values on the complete-input AGBD support, including >500."""
    from dataset.sentinel_gedi import PatchPair

    data_root = Path(data_root).resolve()
    periods = tuple(periods or PERIODS)
    panel = []
    for domain in domains:
        for aoi in DOMAINS[domain]:
            inventory = []
            for period in periods:
                metadata_dir = data_root / domain / aoi / period / "metadata"
                if not metadata_dir.is_dir():
                    raise FileNotFoundError(f"Missing required common observation period: {metadata_dir}")
                paths = sorted(metadata_dir.glob("*.json"))
                if not paths:
                    raise ValueError(f"No patch metadata in {metadata_dir}")
                for path in paths:
                    metadata = base.read(path)
                    if (metadata["bands"]["input"] != base.BANDS or _crs(metadata) != CRS[aoi]
                            or metadata["target"] != "agbd" or metadata["target_units"] != "Mg/ha"):
                        raise ValueError(f"Unexpected band/label/grid contract: {path}")
                    bounds = tuple(float(metadata["bounds"][k]) for k in ("left", "bottom", "right", "top"))
                    if not np.isfinite(bounds).all() or not bounds[0] < bounds[2] or not bounds[1] < bounds[3]:
                        raise ValueError(f"Invalid native footprint: {path}")
                    inventory.append((period, path, metadata, bounds))
            # Anchor the grid to the first common period; footprints crossing a
            # boundary are ineligible for source train/tune/calibration roles.
            first = [bounds for period, _, _, bounds in inventory if period == periods[0]]
            origin = min(bounds[0] for bounds in first), min(bounds[1] for bounds in first)
            prefix = f"{domain}/{aoi}"
            for period, path, metadata, bounds in inventory:
                if metadata.get("pixel_counts", {}).get("gedi_valid") == 0:
                    continue
                directory = path.parent.parent
                name = path.with_suffix(".npy").name
                image_path, target_path, mask_path, shot_path = (
                    directory / subdir / name for subdir in ("input", "gedi", "input_valid_mask", "shot_number")
                )
                target = np.load(target_path, mmap_mode="r", allow_pickle=False)
                mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
                shots = np.load(shot_path, mmap_mode="r", allow_pickle=False)
                if (target.ndim != 2 or mask.shape != target.shape or shots.shape != target.shape
                        or mask.dtype != np.bool_ or shots.dtype.kind not in "iu" or shots.dtype.itemsize != 8):
                    raise ValueError(f"Invalid label/input mask/shot arrays: {path}")
                candidates = np.isfinite(target) & (target >= 0) & mask
                if np.any(candidates & (shots <= 0)):
                    raise ValueError(f"Missing positive GEDI IDs at eligible pixels: {path}")
                if not np.any(candidates):
                    continue
                image = np.load(image_path, mmap_mode="r", allow_pickle=False)
                if image.shape != (len(base.BANDS), *target.shape):
                    raise ValueError(f"Wrong predictor shape: {path}")
                rows, cols = np.nonzero(candidates)
                x = np.asarray(image[:, rows, cols].T, dtype=np.float32)
                finite = np.isfinite(x).all(axis=1)
                if not np.any(finite):
                    continue
                rows, cols = rows[finite], cols[finite]
                y = np.asarray(target[rows, cols], dtype=np.float32)
                shot_ids = np.asarray(shots[rows, cols], dtype=np.int64)
                if np.any(shot_ids <= 0):
                    raise ValueError(f"GEDI ID outside the positive signed int64 range: {path}")
                a, b, c, d, e, f = metadata["transform"][:6]
                coordinates = np.stack(
                    [a * (cols + .5) + b * (rows + .5) + c, d * (cols + .5) + e * (rows + .5) + f],
                    axis=1,
                )
                pair = PatchPair(f"{prefix}/{period}", name, image_path, target_path, mask_path, path,
                                 bounds, int(np.count_nonzero(y <= 500)))
                panel.append(PanelPatch(pair, domain, aoi, period, _group(bounds, origin, prefix),
                                        x[finite], y, shot_ids, coordinates))
            print(f"Scanned {prefix}: {len(inventory)} patches, "
                  f"{sum(p.aoi == aoi for p in panel)} with eligible labels", flush=True)
    if {patch.aoi for patch in panel} != {aoi for domain in domains for aoi in DOMAINS[domain]}:
        raise ValueError("An expected AOI has no eligible patches.")
    return panel


def evaluation_assets(patches, *, minimum=0., maximum=500., shot_subset=None, lower_inclusive=True,
                      patch_roles=None):
    """Use a fixed common pixel support and aggregate targets by exact GEDI ID."""
    parts = defaultdict(list)
    selected = None if shot_subset is None else np.asarray(sorted(map(int, shot_subset)), dtype=np.int64)
    pairs = []
    for patch in patches:
        keep = patch.y >= minimum if lower_inclusive else patch.y > minimum
        if maximum is not None:
            keep &= patch.y <= maximum
        if selected is not None:
            keep &= np.isin(patch.shots, selected)
        if not keep.any():
            continue
        pairs.append(patch.pair)
        size = int(keep.sum())
        patch_id = patch.pair.patch_id
        role, component = patch_roles[patch_id] if patch_roles is not None else ("test", patch.aoi)
        for name, values in (("x", patch.x), ("y", patch.y), ("shot", patch.shots),
                             ("coordinates", patch.coordinates)):
            parts[name].append(values[keep])
        for name, value in (("component", component), ("region", patch.aoi), ("domain", patch.domain),
                            ("period", patch.period), ("split", "val" if role in ("tune", "calibration") else role),
                            ("role", role), ("patch_id", patch_id)):
            parts[name].append(np.full(size, value))
    if not pairs:
        return [], {}, {}
    table = {name: np.concatenate(values) for name, values in parts.items()}
    reference = {}
    for aoi in sorted(set(table["region"])):
        keep = table["region"] == aoi
        domain = np.unique(table["domain"][keep]).item()
        ids, inverse = np.unique(table["shot"][keep], return_inverse=True)
        splits, periods = table["split"][keep], table["period"][keep]
        index = np.argsort(inverse, kind="stable")
        offsets = np.r_[0, np.cumsum(np.bincount(inverse))]
        rows = aggregate_shots(table["shot"][keep], table["y"][keep], table["y"][keep],
                               table["component"][keep], table["coordinates"][keep])
        for i, shot in enumerate(ids):
            indices = index[offsets[i]:offsets[i + 1]]
            value = rows[i]
            if str(shot) in reference or np.unique(splits[indices]).size != 1:
                raise ValueError(f"GEDI shot crosses AOIs or data roles: {shot}")
            value.pop("prediction_agbd")
            value.update(aoi=str(aoi), domain=str(domain), split=str(splits[indices[0]]),
                         period=",".join(sorted(set(periods[indices]))), source_crs=CRS[aoi],
                         block_id=f"{domain}/{aoi}|{value['block_id']}")
            reference[str(shot)] = value
    return pairs, table, reference


def shot_dataset(pairs, mean, std, indices, allowed, maximum=500., minimum=None):
    """Use the fitted normalization; apply shot and biomass membership to evaluation pixels."""
    import torch
    from dataset.sentinel_gedi import GediSentinelDataset

    class ShotDataset(GediSentinelDataset):
        def __init__(self):
            super().__init__(pairs, mean, std, maximum, indices)
            self.allowed = np.asarray(sorted(map(int, allowed)), dtype=np.int64)

        def __getitem__(self, index):
            sample = super().__getitem__(index)
            pair = self.pairs[index]
            shots = np.load(pair.gedi_path.parent.parent / "shot_number" / pair.name, allow_pickle=False)
            sample["valid_mask"] &= torch.from_numpy(np.isin(shots, self.allowed))
            if minimum is not None:
                sample["valid_mask"] &= sample["mask"] > minimum
            sample["shot_number"] = torch.from_numpy(np.asarray(shots, dtype=np.int64))
            return sample

    return ShotDataset()


def _source_roles(patches):
    from dataset.build_split_manifests import PatchRecord, assign_components, build_components

    records = []
    for patch in patches:
        permitted = patch.y <= 500
        if patch.group is None or not permitted.any():
            continue
        shots, counts = np.unique(patch.shots[permitted], return_counts=True)
        records.append(PatchRecord(patch.pair.patch_id, f"{patch.domain}/{patch.aoi}", patch.group,
                                   tuple(map(int, shots)), tuple(map(int, counts)), int(counts.sum()), 0))
    components, _, block_components = build_components(records)
    expected = {f"{patch.domain}/{patch.aoi}" for patch in patches}
    if {component.region for component in components} != expected:
        raise ValueError("Spatial grouping eliminated all source patches of an expected AOI.")
    assignments = assign_components(components, train_fraction=.70, val_fraction=.15, split_seed=20261207)
    role_names = {"train": "train", "val": "tune", "test": "calibration"}
    roles = {}
    for record in records:
        component = block_components[record.block_id]
        roles[record.patch_id] = (role_names[assignments[component]], component)
    return roles


def _save_pack(path, pairs, table, reference):
    path.mkdir(parents=True, exist_ok=True)
    inventory = []
    for pair in pairs:
        row = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(pair).items()}
        inventory.append(row)
    write_json(path / "inventory.json", inventory)
    write_json(path / "shot_reference.json", list(reference.values()))
    if table:
        np.savez(path / "pixels.npz", **table)


def _load_pack(path):
    from dataset.sentinel_gedi import PatchPair

    inventory = base.read(path / "inventory.json")
    reference = {row["shot_number"]: row for row in base.read(path / "shot_reference.json")}
    if not inventory:
        return [], {}, reference
    pairs = []
    for row in inventory:
        for key in ("sentinel_path", "gedi_path", "input_valid_mask_path", "metadata_path"):
            row[key] = Path(row[key])
        row["bounds"] = tuple(row["bounds"])
        pairs.append(PatchPair(**row))
    with np.load(path / "pixels.npz", allow_pickle=False) as archive:
        table = dict(archive)
    return pairs, table, reference


def _task_specs():
    return [spec for seed in base.SEEDS for spec in (
        base.task("RF", "s1_s2", seed),
        base.task("ResNet", "s1_s2", seed, init="random", lr=SOURCE_LR, save_weights_only=True),
        base.task("ResNet", "s1_s2", seed, init="pretrained", lr=SOURCE_LR, save_weights_only=True),
        base.task("ResNetS2x2", "s2", seed, init="pretrained", lr=SOURCE_LR, save_weights_only=True),
    )]


def _old_test(south_run):
    lock = base.read(south_run / "data_lock.json")
    for name in ("shot_reference.json", "inventory.json"):
        if sha256(south_run / name) != lock["sha256"][name]:
            raise ValueError(f"Changed historical South Vietnam provenance: {name}")
    old = {r["shot_number"]: r for r in base.read(south_run / "shot_reference.json") if r["split"] == "test"}
    locked_rows = base.read(south_run / "inventory.json")
    locked_patches = {r["manifest"]["patch_id"] for r in locked_rows if r["manifest"]["split"] == "test"}
    if not old or not locked_patches:
        raise ValueError("Empty retrospective Q2 test provenance.")
    return old, locked_patches


def _write_source(path, patches, roles, normalization):
    pairs, table, reference = evaluation_assets(patches, patch_roles=roles)
    file_order = np.argsort(table["patch_id"], kind="stable")
    ids, first, count = np.unique(table["patch_id"][file_order], return_index=True, return_counts=True)
    patch_slices = {key: file_order[start:start + n] for key, start, n in zip(ids, first, count)}
    inventory, role_ids = [], {}
    for pair in pairs:
        row = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(pair).items()}
        pixels = patch_slices[pair.patch_id]
        role, component = roles[pair.patch_id]
        shot_ids = [str(s) for s in np.unique(table["shot"][pixels])]
        row["manifest"] = {"valid_pixel_count": len(pixels), "shot_numbers": shot_ids,
                           "component_id": component, "split": role}
        inventory.append(row)
        for shot_id in shot_ids:
            if role_ids.setdefault(shot_id, role) != role:
                raise ValueError(f"Source fitting roles share GEDI shot {shot_id}.")
    write_json(path / "inventory.json", inventory)
    write_json(path / "shot_reference.json", list(reference.values()))
    write_json(path / "validation_roles.json", {s: r for s, r in role_ids.items() if r != "train"})
    write_json(path / "normalization.json", normalization)
    np.savez(path / "pixels.npz", **{key: table[key] for key in
                                    ("x", "y", "shot", "coordinates", "component", "region", "split")})
    for seed in base.SEEDS:
        write_json(path / f"selected_p100_seed{seed}.json", sorted(s for s, role in role_ids.items() if role == "train"))
    return Counter(role_ids.values()), set(role_ids)


def _norm_moments(patches):
    """Normalize from labeled source-training patch inputs without using label values as weights."""
    from dataset.sentinel_gedi import _input_mask

    total = np.zeros(len(base.BANDS), dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for patch in patches:
        image = np.load(patch.pair.sentinel_path, mmap_mode="r", allow_pickle=False)
        values = image[:, _input_mask(image, patch.pair.input_valid_mask_path)]
        total += values.sum(axis=1, dtype=np.float64)
        square += np.einsum("ij,ij->i", values, values, dtype=np.float64)
        count += values.shape[1]
    if not count:
        raise ValueError("Source has no fitting inputs.")
    return total, square, count


def prepare(root, data_root, south_run):
    destination = root / "loro"
    if (destination / "prepared.json").is_file():
        print(f"ALREADY_PREPARED {destination}")
        return
    patches = scan_panel(data_root)
    domains = {domain: [patch for patch in patches if patch.domain == domain] for domain in DOMAINS}
    old, test_patches = _old_test(south_run)
    shot_domains = {}
    for domain, regional in domains.items():
        for patch in regional:
            for shot in np.unique(patch.shots):
                if shot_domains.setdefault(int(shot), domain) != domain:
                    raise ValueError(f"GEDI shot appears in multiple domains: {shot}")
    by_domain = {d: _source_roles(regional) for d, regional in domains.items()}
    moments = {
        d: _norm_moments([p for p in regional if by_domain[d].get(p.pair.patch_id, ("", ""))[0] == "train"])
        for d, regional in domains.items()
    }
    expected_specs = _task_specs()
    summaries = {}
    for held, target in domains.items():
        path = destination / held
        path.mkdir(parents=True, exist_ok=True)
        source = [d for d in domains if d != held]
        roles = {key: value for d in source for key, value in by_domain[d].items()}
        source_patches = [p for d in source for p in domains[d] if p.pair.patch_id in roles]
        count = sum(moments[d][2] for d in source)
        mean = sum(moments[d][0] for d in source) / count
        deviation = np.sqrt(np.maximum(sum(moments[d][1] for d in source) / count - np.square(mean), 1e-12))
        normalization = {"mean": mean.tolist(), "std": deviation.tolist(), "pixels": count,
                         "scope": "full input pixels from labeled source-training patches only"}
        role_counts, source_ids = _write_source(path, source_patches, roles, normalization)
        allowed = old if held == "south_vietnam" else None
        pairs, table, reference = evaluation_assets(target, shot_subset=allowed)
        if held == "south_vietnam":
            actual = {shot: row["pixel_count"] for shot, row in reference.items()}
            if actual != {shot: row["pixel_count"] for shot, row in old.items()}:
                raise ValueError("Published South Vietnam release did not reproduce historical Q2 test shot membership.")
            for shot, row in reference.items():
                if not np.isclose(row["target_agbd"], old[shot]["target_agbd"], rtol=1e-6, atol=1e-5):
                    raise ValueError(f"Historical Q2 target value changed for GEDI shot {shot}.")
        if not reference or source_ids.intersection(reference):
            raise ValueError(f"Empty or overlapping held-domain evaluation: {held}")
        _save_pack(path / "target", pairs, table, reference)
        historical_tail_exclusions = set()
        if held == "south_vietnam":
            held_patches = [p for p in target if f"{p.aoi}/{p.period}/{p.pair.name}" in test_patches]
            historical_tail_exclusions = {
                str(shot) for p in target if f"{p.aoi}/{p.period}/{p.pair.name}" not in test_patches
                for shot in p.shots[p.y > 500]
            }
        else:
            held_patches = target
        tail_ids = {str(shot) for p in held_patches for shot in p.shots[p.y > 500]} - historical_tail_exclusions
        tail = evaluation_assets(held_patches, minimum=500., maximum=None, lower_inclusive=False,
                                 shot_subset=tail_ids - reference.keys())
        _save_pack(path / "target_tail", *tail)
        write_json(path / "tasks.json", expected_specs)
        protected = ["inventory.json", "shot_reference.json", "pixels.npz", "validation_roles.json",
                     "normalization.json", "tasks.json",
                     *[f"selected_p100_seed{seed}.json" for seed in base.SEEDS]]
        lock = {name: sha256(path / name) for name in protected}
        write_json(path / "fit_manifest.json", lock)
        role_blocks = defaultdict(set)
        for patch in source_patches:
            role_blocks[roles[patch.pair.patch_id][0]].add(patch.group)
        summary = {"held_domain": held, "source_domains": source, "periods": list(PERIODS),
                   "source_role_shots": dict(role_counts), "source_role_blocks": {k: len(v) for k, v in role_blocks.items()},
                   "source_excluded_boundary_labeled_patches": sum(p.group is None for d in source for p in domains[d]),
                   "target_aoi_shots": dict(Counter(row["aoi"] for row in reference.values())),
                   "target_tail_shots": len(tail[2]), "target_historical_retrospective": held == "south_vietnam",
                   "source_lr": SOURCE_LR, "base_lock_sha256": sha256(path / "fit_manifest.json"),
                   "spatial_holdout": "disjoint contained patch footprints in native 2520 m cells; connected repeated shots",
                   "lock_target": {str(item.relative_to(path)): sha256(item) for folder in ("target", "target_tail")
                                   for item in (path / folder).iterdir() if item.name in PACK_FILES}}
        write_json(path / "prepared.json", summary)
        summaries[held] = summary
        print(f"Prepared {held}: {role_counts}; held {summary['target_aoi_shots']}", flush=True)
    write_json(destination / "prepared.json", {"folds": summaries, "fit_count": len(expected_specs) * len(DOMAINS)})


def _verify_fit(path):
    prepared = base.read(path / "prepared.json")
    if sha256(path / "fit_manifest.json") != prepared["base_lock_sha256"]:
        raise ValueError("LORO fitting lock changed.")
    for name, expected in base.read(path / "fit_manifest.json").items():
        if sha256(path / name) != expected:
            raise ValueError(f"LORO fitting asset changed: {path / name}")
    return prepared


def _load_model(path, spec):
    result = base.read(path / "complete.json")
    if result.get("spec") != spec or result.get("smoke", False):
        raise ValueError(f"Incorrect checkpoint/completion provenance: {path}")
    if spec["model"] in base.ARCHES:
        import torch
        from lightning_model import DepthAnythingV2Module

        checkpoint = Path(result["checkpoint"])
        if sha256(checkpoint) != result["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint: {checkpoint}")
        fit = base.read(path / "config.json")
        model = DepthAnythingV2Module(**{**fit["model_kwargs"], "pretrained": False})
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["state_dict"], strict=True)
        return model, base.read(path / "training_statistics.json")
    import joblib

    return joblib.load(path / "model.joblib"), None


def evaluate(path, spec, prepared):
    base.require_all_fits(path)
    output = path / "runs" / spec["task_id"]
    if (output / "evaluation_complete.json").is_file():
        return
    for name, expected in prepared["lock_target"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Held-domain evaluation asset changed: {name}")
    model, stats = _load_model(output, spec)
    if stats is not None:
        import torch

        torch.set_float32_matmul_precision("medium")
        torch.set_num_threads(4)
        datasets, _, source_reference, allowed = base.make_datasets(path, spec)
        calibration = base.predict_deep(model, datasets["calibration"], source_reference, allowed["calibration"], "cuda")
    else:
        table, _, roles, source_reference, _, _ = base.load_context(path, spec)
        calibration_ids = {shot for shot, role in roles.items() if role == "calibration"}
        keep = np.isin(table["shot"], np.array(sorted(map(int, calibration_ids)), dtype=np.int64))
        prediction = model.predict(table["x"][keep][:, base.SENSORS[spec["sensor"]]])
        calibration = base.aggregate_predictions(table["shot"][keep], table["y"][keep], prediction,
                                                 source_reference, calibration_ids)
    results = {"calibration": base.scores(calibration)}
    write_csv(output / "calibration_shots.csv", calibration)
    for folder, name, maximum, minimum in (("target", "test", 500., None),
                                            ("target_tail", "test_tail", None, 500.)):
        pairs, table, reference = _load_pack(path / folder)
        if not reference:
            continue
        if stats is not None:
            dataset = shot_dataset(pairs, stats["normalization_mean"], stats["normalization_std"],
                                   stats["selected_band_indices"], reference, maximum, minimum)
            rows = base.predict_deep(model, dataset, reference, reference, "cuda")
        else:
            prediction = model.predict(table["x"][:, base.SENSORS[spec["sensor"]]])
            rows = base.aggregate_predictions(table["shot"], table["y"], prediction, reference, reference)
        write_csv(output / f"{name}_shots.csv", rows)
        results[name] = base.scores(rows)
    write_json(output / "evaluation_complete.json", {"spec": spec, "metrics": results})


def summarize(root):
    scores, comparisons = [], []
    for held in DOMAINS:
        path = root / "loro" / held
        tasks = sorted(base.read(path / "tasks.json"), key=lambda spec: spec["seed"])
        for filename, label in (("test_shots.csv", "primary_0_500"), ("test_tail_shots.csv", "tail_gt500")):
            collected = defaultdict(list)
            for idx, spec in enumerate(tasks):
                output = path / "runs" / spec["task_id"]
                if not (output / "evaluation_complete.json").is_file():
                    raise ValueError(f"Missing LORO evaluation: {output}")
                if (output / filename).is_file():
                    with (output / filename).open(encoding="utf-8", newline="") as handle:
                        rows = {row["shot_number"]: row for row in csv.DictReader(handle)}
                    collected[RECIPES[idx % len(RECIPES)]].append(rows)
            if not collected:
                continue
            first = collected[RECIPES[0]][0]
            all_ids = set(first)
            for recipe, arrays in collected.items():
                if len(arrays) != len(base.SEEDS) or any(set(rows) != all_ids for rows in arrays):
                    raise ValueError(f"Nonidentical held-domain shots for {held}/{label}/{recipe}.")
                for rows in arrays:
                    if any((rows[s]["aoi"], rows[s]["pixel_count"], rows[s]["target_agbd"], rows[s]["block_id"])
                           != (first[s]["aoi"], first[s]["pixel_count"], first[s]["target_agbd"], first[s]["block_id"])
                           for s in all_ids):
                        raise ValueError(f"Changed test target or grouping for {held}/{label}/{recipe}.")
            for aoi in ("ALL", *sorted({row["aoi"] for row in first.values()})):
                ids = [s for s in sorted(all_ids) if aoi == "ALL" or first[s]["aoi"] == aoi]
                y = np.asarray([float(first[s]["target_agbd"]) for s in ids])
                blocks = [first[s]["block_id"] for s in ids]
                prefix = {"held_domain": held, "aoi": aoi, "panel": label}
                predictions = {recipe: np.asarray([[float(rows[s]["prediction_agbd"]) for rows in arrays] for s in ids])
                               for recipe, arrays in collected.items()}
                for recipe, values in predictions.items():
                    scores.append({**prefix, "recipe": recipe, **metric_summary(y, values, blocks)})
                for control in ("rf_fusion", "resnet_random_fusion", "resnet_s2x2"):
                    comparisons.append({**prefix, "model_a": "resnet_softcon_fusion", "model_b": control,
                                        **paired_difference(y, predictions["resnet_softcon_fusion"],
                                                            predictions[control], blocks)})
    write_csv(root / "loro" / "metrics.csv", scores)
    write_csv(root / "loro" / "paired_differences.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "smoke", "evaluate", "summarize"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--south-run", type=Path)
    parser.add_argument("--fold", choices=tuple(DOMAINS))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        if args.data_root is None or args.south_run is None:
            parser.error("prepare requires --data-root and --south-run")
        prepare(root, args.data_root.resolve(), args.south_run.resolve())
    elif args.stage == "summarize":
        summarize(root)
    else:
        if args.fold is None or args.index is None or not 0 <= args.index < 12:
            parser.error("this stage requires --fold and --index in [0, 11]")
        path = root / "loro" / args.fold
        prepared = _verify_fit(path)
        spec = base.read(path / "tasks.json")[args.index]
        if args.stage == "evaluate":
            evaluate(path, spec, prepared)
        else:
            base.fit_one(path, spec, smoke=args.stage == "smoke")


if __name__ == "__main__":
    main()
