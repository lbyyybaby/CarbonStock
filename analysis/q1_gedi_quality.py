"""Retrieve GEDI L4A 2.1 quality fields with exact, local-only shot matching."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import numpy as np

from analysis.q1_diagnostics import QUALITY_COLUMNS, canonical_shot, read_table
from common.serialization import write_json


CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
COLLECTION = "C2237824918-ORNL_CLOUD"
PRODUCT_DOI = "10.3334/ORNLDAAC/2056"
DOWNLOAD_HOST = "data.ornldaac.earthdata.nasa.gov"
FILENAME = re.compile(r"GEDI04_A_\d{13}_O(\d{5})_(0[1-4])_T\d{5}_\d{2}_002_\d{2}_V002\.h5")
HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
OUTPUT_FIELDS = ["shot_number", "gedi_agbd", *QUALITY_COLUMNS, "source_granule"]


def cohort(paths):
    return {canonical_shot(row["shot_number"]) for path in paths for row in read_table(path)
            if row.get("shot_number", "").strip()}


def granule_key(shot):
    number = shot.zfill(18)
    if len(number) != 18 or number[9] not in "1234":
        raise ValueError(f"Unexpected GEDI L4A V2.1 shot format: {shot}.")
    return number[:5], f"0{number[9]}"


def granule_plan(bounds, start, end, shots):
    """Query public AOI and time metadata, then filter granule keys locally."""
    import requests

    params = {"collection_concept_id": COLLECTION, "bounding_box": ",".join(map(str, bounds)),
              "temporal": f"{start},{end}", "page_size": 500}
    needed = {granule_key(shot) for shot in shots}
    matched = {}
    page = 1
    while True:
        response = requests.get(CMR, params={**params, "page_num": page}, timeout=60)
        response.raise_for_status()
        rows = response.json()["feed"].get("entry", [])
        for row in rows:
            for link in row.get("links", []):
                url = link.get("href", "")
                parts = urlsplit(url)
                filename = unquote(parts.path).rsplit("/", 1)[-1]
                match = FILENAME.fullmatch(filename)
                if (parts.scheme == "https" and parts.netloc == DOWNLOAD_HOST
                        and match and match.groups() in needed and not link.get("inherited")):
                    matched[filename] = {"file": filename, "url": url, "orbit": match[1], "suborbit": match[2],
                                         "cmr_granule_id": row["id"], "start": row.get("time_start"),
                                         "end": row.get("time_end"), "cmr_size_mb": row.get("granule_size")}
        if len(rows) < params["page_size"]:
            break
        page += 1
    recovered = {(row["orbit"], row["suborbit"]) for row in matched.values()}
    return {"collection": COLLECTION, "doi": PRODUCT_DOI, "query": params,
            "requested_shots": len(shots), "requested_orbit_suborbit_pairs": len(needed),
            "found_orbit_suborbit_pairs": len(recovered),
            "missing_orbit_suborbit_pairs": sorted(needed - recovered),
            "files": [matched[name] for name in sorted(matched)]}


def _union_bounds(boxes):
    columns = list(zip(*boxes))
    return (min(columns[0]), min(columns[1]), max(columns[2]), max(columns[3]))


def _release_case_shots(release_plan, case):
    receipt = release_plan.parent / "audits" / f"{case['aoi']}-{case['period']}.json"
    if receipt.is_file():
        audit = json.loads(receipt.read_text(encoding="utf-8"))["audit"]
        return set(map(canonical_shot, audit["unique_shot_ids"]))
    return cohort([Path(case["csv"])])


def inventory_release(release_plan, south_reference, south_inventory, south_crs, output):
    """Find five AOIs' quality granules without transmitting local shot IDs."""
    import rasterio
    from rasterio.warp import transform_bounds

    cohorts, intervals, areas = defaultdict(set), defaultdict(set), defaultdict(list)
    release = json.loads(release_plan.read_text(encoding="utf-8"))
    for case in release["cases"]:
        aoi, period = case["aoi"], case["period"]
        cohorts[aoi].update(_release_case_shots(release_plan, case))
        intervals[aoi].update(map(int, period.split("_")))
        with rasterio.open(case["stack"]) as source:
            areas[aoi].append(transform_bounds(source.crs, "EPSG:4326", *source.bounds, densify_pts=21))
    for row in json.loads(south_reference.read_text(encoding="utf-8")):
        cohorts[row["aoi"].rsplit("/", 1)[-1]].add(canonical_shot(row["shot_number"]))
    native = defaultdict(list)
    for row in json.loads(south_inventory.read_text(encoding="utf-8")):
        aoi, period = row["region"].rsplit("/", 2)[-2:]
        intervals[aoi].update(map(int, period.split("_")))
        native[aoi].append(row["bounds"])
    for aoi, boxes in native.items():
        areas[aoi].append(transform_bounds(south_crs, "EPSG:4326", *_union_bounds(boxes), densify_pts=21))
    if set(cohorts) != set(intervals) or set(cohorts) != set(areas):
        raise ValueError("Release AOI list differs across shot, time, and source footprint metadata.")
    files, audits = {}, {}
    for aoi in sorted(cohorts):
        years = intervals[aoi]
        result = granule_plan(_union_bounds(areas[aoi]), f"{min(years)}-01-01T00:00:00Z",
                              f"{max(years)+1}-01-01T00:00:00Z", cohorts[aoi])
        write_json(output / f"{aoi}.json", result)
        audits[aoi] = {key: result[key] for key in ("requested_shots", "requested_orbit_suborbit_pairs",
                                                   "found_orbit_suborbit_pairs", "missing_orbit_suborbit_pairs")}
        files.update({row["file"]: row for row in result["files"]})
    write_json(output / "inventory.json",
               {"collection": COLLECTION, "doi": PRODUCT_DOI, "files": [files[name] for name in sorted(files)],
                "approximate_full_download_gib": sum(float(row["cmr_size_mb"] or 0) for row in files.values()) / 1024,
                "aois": audits,
                "download_readiness": ("bearer_token_available" if os.environ.get("EARTHDATA_TOKEN")
                                       else "requires_managed_Earthdata_authorization")})


def _validated_url(row):
    parts = urlsplit(row["url"])
    filename = unquote(parts.path).rsplit("/", 1)[-1]
    if (parts.scheme != "https" or parts.netloc != DOWNLOAD_HOST or not FILENAME.fullmatch(filename)
            or filename != row["file"]):
        raise ValueError(f"Unexpected URL in CMR granule plan for {row['file']}.")
    return row["url"]


def _authorized_token():
    token = os.environ.get("EARTHDATA_TOKEN")
    if not token:
        raise ValueError("Authorized NASA Earthdata downloads require EARTHDATA_TOKEN in the runtime environment.")
    return token


def _download(session, row, output, token):
    url = _validated_url(row)
    destination = output / row["file"]
    if destination.is_file():
        with destination.open("rb") as stream:
            if stream.read(len(HDF5_MAGIC)) == HDF5_MAGIC:
                return destination
        raise ValueError(f"Existing file has no valid HDF5 header: {destination}.")
    temporary = destination.with_suffix(".h5.part")
    with session.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True,
                     timeout=(30, 120)) as response:
        if response.status_code in (401, 403):
            raise ValueError("Earthdata rejected access to the ORNL GEDI L4A granule.")
        response.raise_for_status()
        with temporary.open("wb") as stream:
            first = response.raw.read(len(HDF5_MAGIC))
            if first != HDF5_MAGIC:
                raise ValueError("NASA Earthdata did not return HDF5. Verify the account's ORNL DAAC authorization.")
            stream.write(first)
            shutil.copyfileobj(response.raw, stream, length=2 * 1024 * 1024)
    temporary.replace(destination)
    return destination


def fetch(plan, output):
    """Fetch protected ORNL HDF5 using a pre-authorized Earthdata bearer token."""
    import requests

    token = _authorized_token()
    output.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for row in plan["files"]:
            _download(session, row, output, token)


def extract(paths, shots):
    import h5py

    wanted = {}
    for shot in shots:
        wanted.setdefault(granule_key(shot), set()).add(int(shot))
    results, files = {}, {}
    for path in paths:
        match = FILENAME.fullmatch(path.name)
        if not match:
            raise ValueError(f"Unexpected GEDI L4A V2.1 filename: {path}.")
        identifiers = wanted.get(match.groups(), set())
        if not identifiers:
            continue
        with path.open("rb") as stream:
            files[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        expected = np.array(sorted(identifiers), dtype=np.uint64)
        with h5py.File(path, "r") as dataset:
            for name, beam in dataset.items():
                if not name.startswith("BEAM"):
                    continue
                numbers = beam["shot_number"][:]
                if numbers.dtype.kind not in "ui" or numbers.dtype.itemsize != 8:
                    raise ValueError(f"{path.name}/{name} has no exact 64-bit GEDI shot IDs.")
                mask = np.flatnonzero(np.isin(numbers, expected))
                if not len(mask):
                    continue
                fields = {"gedi_agbd": beam["agbd"][mask]}
                fields.update({key: beam[key][mask] for key in QUALITY_COLUMNS})
                for offset, index in enumerate(mask):
                    shot = str(int(numbers[index]))
                    values = {key: field[offset].item() for key, field in fields.items()}
                    if shot in results and any(results[shot][key] != value for key, value in values.items()):
                        raise ValueError(f"Different values for exact shot {shot} in multiple granule versions.")
                    results[shot] = {"shot_number": shot, **values, "source_granule": path.name}
    return results, files


def stream_extract_release(inventory, release_plan, south_reference, output, scratch):
    """Read one authorized granule at a time and keep only locally matched metadata."""
    import requests

    token = _authorized_token()
    plan = json.loads(inventory.read_text(encoding="utf-8"))
    release = json.loads(release_plan.read_text(encoding="utf-8"))
    shots = {canonical_shot(row["shot_number"])
             for row in json.loads(south_reference.read_text(encoding="utf-8"))}
    for case in release["cases"]:
        shots.update(_release_case_shots(release_plan, case))
    wanted = defaultdict(set)
    for shot in shots:
        wanted[granule_key(shot)].add(shot)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".csv.part")
    seen, hashes = {}, {}
    with requests.Session() as session, partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for row in plan["files"]:
            identifiers = wanted[row["orbit"], row["suborbit"]]
            if not identifiers:
                continue
            with TemporaryDirectory(prefix="gedi_quality_", dir=scratch or output.parent) as directory:
                path = _download(session, row, Path(directory), token)
                values, digests = extract([path], identifiers)
            for shot, record in values.items():
                prior = seen.get(shot)
                signature = tuple(record[key] for key in OUTPUT_FIELDS[1:-1])
                if prior is None:
                    writer.writerow(record)
                    seen[shot] = signature
                elif signature != prior:
                    raise ValueError(f"Official granules disagree for exact shot {shot}.")
            hashes[row["file"]] = digests[str(path)]
            print(f"{row['file']}: {len(values)} matching shots, {len(seen)} unique collected", flush=True)
    partial.replace(output)
    write_json(output.with_suffix(".audit.json"),
               {"collection": COLLECTION, "doi": PRODUCT_DOI, "source_inventory": str(inventory),
                "granules_sha256": hashes, "requested_shots": len(shots),
                "joined_shots": len(seen), "missing_shots": len(shots) - len(seen)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    inventory = actions.add_parser("inventory")
    inventory.add_argument("--bounds", nargs=4, required=True, type=float, metavar=("W", "S", "E", "N"))
    inventory.add_argument("--start", required=True, help="UTC timestamp")
    inventory.add_argument("--end", required=True, help="UTC timestamp")
    inventory.add_argument("--output", required=True, type=Path)
    inventory.add_argument("--shots", required=True, nargs="+", type=Path)
    release = actions.add_parser("inventory-release")
    release.add_argument("--patch-release-plan", required=True, type=Path)
    release.add_argument("--south-reference", required=True, type=Path)
    release.add_argument("--south-inventory", required=True, type=Path)
    release.add_argument("--south-crs", default="EPSG:32648")
    release.add_argument("--output", required=True, type=Path)
    download = actions.add_parser("download")
    download.add_argument("--inventory", required=True, type=Path)
    download.add_argument("--directory", required=True, type=Path)
    extract_action = actions.add_parser("extract")
    extract_action.add_argument("--granules", nargs="+", required=True, type=Path)
    extract_action.add_argument("--shots", nargs="+", required=True, type=Path)
    extract_action.add_argument("--output", required=True, type=Path)
    streaming = actions.add_parser("stream-extract-release")
    streaming.add_argument("--inventory", required=True, type=Path)
    streaming.add_argument("--patch-release-plan", required=True, type=Path)
    streaming.add_argument("--south-reference", required=True, type=Path)
    streaming.add_argument("--output", required=True, type=Path)
    streaming.add_argument("--scratch", type=Path)
    args = parser.parse_args()
    if args.action == "download":
        fetch(json.loads(args.inventory.read_text(encoding="utf-8")), args.directory)
        return
    if args.action == "inventory-release":
        inventory_release(args.patch_release_plan, args.south_reference, args.south_inventory,
                          args.south_crs, args.output)
        return
    if args.action == "stream-extract-release":
        stream_extract_release(args.inventory, args.patch_release_plan, args.south_reference,
                               args.output, args.scratch)
        return
    shots = cohort(args.shots)
    if not shots:
        parser.error("Shot input files are empty.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "inventory":
        write_json(args.output, granule_plan(args.bounds, args.start, args.end, shots))
        return
    rows, hashes = extract(sorted(args.granules), shots)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows, key=int))
    write_json(args.output.with_suffix(".audit.json"),
               {"collection": COLLECTION, "doi": PRODUCT_DOI, "granules_sha256": hashes,
                "requested_shots": len(shots), "joined_shots": len(rows), "missing_shots": len(shots) - len(rows)})


if __name__ == "__main__":
    main()
