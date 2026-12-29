"""Validate an extracted CVUSA CVPR subset locally, without copying imagery."""

import argparse
import csv
import hashlib
import json
import math
import stat
from pathlib import Path


EXPECTED = {"train": 35532, "val": 8884}


def local_file(root, name):
    """Resolve a POSIX path from the split without following links outside root."""
    if not name or "\\" in name or ":" in name or name.startswith("/") or ".." in name.split("/"):
        raise ValueError(f"expected a relative path within the dataset: {name!r}")
    path = (root / name).resolve(strict=True)
    if root not in path.parents:
        raise ValueError(f"path leaves dataset: {name!r}")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ValueError(f"expected a nonempty file: {name!r}")
    return path, info.st_size


def read_csv(root, name):
    path, _ = local_file(root, name)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f, strict=True) if row]


def check_locations(root, train_ids):
    rows = read_csv(root, "split_locations/all.csv")
    for sample in sorted(train_ids):
        # calc_distance_cvusa.py uses df.iloc[sample - 1] and columns 2, 3.
        try:
            row = rows[sample - 1]
            lat, lon = float(row[2]), float(row[3])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"invalid GPS entry for training ID {sample}") from exc
        if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat) > 90 or abs(lon) > 180:
            raise ValueError(f"invalid GPS coordinates for training ID {sample}")


def validate(root, check_gps=False):
    """Return counts and pair-list fingerprints. No coordinates or paths are exported."""
    root = Path(root).resolve(strict=True)
    ids, queries, splits = set(), set(), {}
    for split, count in EXPECTED.items():
        name = f"splits/{split}-19zl.csv"
        rows = read_csv(root, name)
        if len(rows) != count:
            raise ValueError(f"{name}: expected {count} pairs, found {len(rows)}")
        digest = hashlib.sha256()
        size = 0
        for number, row in enumerate(rows, 1):
            try:
                if len(row) not in (2, 3):
                    raise ValueError("expected satellite, panorama and optional annotation")
                sat, ground = row[:2]
                stem = Path(sat).stem
                if not stem.isascii() or not stem.isdigit() or int(stem) == 0:
                    raise ValueError(f"expected a positive numeric satellite ID: {stem!r}")
                sample = int(stem)
                if sample in ids:
                    raise ValueError(f"duplicate satellite ID {sample} within or across splits")
                sat_path, sat_bytes = local_file(root, sat)
                ground_path, ground_bytes = local_file(root, ground)
                if ground_path == sat_path or ground_path in queries:
                    raise ValueError("reused panorama or identical query and reference")
                ids.add(sample)
                queries.add(ground_path)
                size += sat_bytes + ground_bytes
                digest.update(f"{sat}\0{ground}\n".encode("utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{name}, record {number}: {exc}") from exc
        if check_gps and split == "train":
            check_locations(root, ids)
        splits[split] = {
            "pairs": count,
            "image_bytes": size,
            "pair_list_sha256": digest.hexdigest(),
        }
    return {"dataset": "CVUSA CVPR subset", "gps_checked": check_gps, "splits": splits}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing splits/")
    parser.add_argument("--check-gps", action="store_true", help="check training GPS rows")
    parser.add_argument("--manifest", type=Path, help="create a new JSON summary after validation")
    args = parser.parse_args(argv)
    try:
        summary = validate(args.root, args.check_gps)
        text = json.dumps(summary, indent=2)
        if args.manifest:
            with args.manifest.open("x", encoding="utf-8") as f:
                print(text, file=f)
        print(text)
    except (OSError, ValueError, RuntimeError, csv.Error) as exc:
        parser.exit(1, f"CVUSA validation failed: {exc}\n")


if __name__ == "__main__":
    main()
