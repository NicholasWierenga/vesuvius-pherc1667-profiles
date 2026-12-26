"""Query a private traces.py store by absolute VCPS column and optional absolute Z.

Each result preserves offsets -4 through +4. A blank CT means abstention.
The maximum intensity projection is blank unless all nine slots have a source
and a valid tile. Quick stores always validate the selected native check flags.
Use --guard-checked to include them. Zero means the native check was skipped.
Keep the input and output CSV private.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import zarr


FIELDS = ("ct", "provenance", "tile_valid")
HEADER = ["index", "segment", "z", "column", "direction", "supported_slots", "complete", "max_uint8"]
HEADER += [f"{key}_{d:+d}" for key in FIELDS for d in range(-4, 5)]


def query(root, points, direction="normal", *, guard_checked=False):
    """Read one paired row/column selection per array per segment, retaining input order."""
    with zarr.config.set({"array.read_missing_chunks": False}):
        return _query(root, points, direction, guard_checked)


def _query(root, points, direction, guard_checked):
    if direction not in ("axial", "normal"):
        raise ValueError("Choose axial or normal profiles")
    if (root.attrs.get("format") != "PHerc1667 ordered profiles" or root.attrs.get("version") != 1
            or root.attrs.get("profile_axes") != ["offset", "row", "column"]
            or root.attrs.get("offsets_voxels") != list(range(-4, 5))):
        raise ValueError("Unexpected profile store or offset order")
    quick = root.attrs.get("decision_mode") == "default-first"
    if guard_checked and not quick:
        raise ValueError("--guard-checked requires a quick store with recorded guard flags")
    points = iter(points)
    header = next(points, None)
    if header not in (["segment", "column"], ["segment", "z", "column"]):
        raise ValueError("Expected CSV header segment,column or segment,z,column")
    groups = {}
    for i, row in enumerate(points):
        if (len(row) != len(header) or not re.fullmatch(r"[0-9]{14}", row[0])
                or not all(re.fullmatch(r"[0-9]{1,10}", s) for s in row[1:])):
            raise ValueError(f"Invalid segment or index in record {i}")
        groups.setdefault(row[0], []).append((i, int(row[1]) if len(row) == 3 else -1, int(row[-1])))
    if not groups:
        raise ValueError("Empty query")
    records = [None] * sum(map(len, groups.values()))
    for segment, entries in groups.items():
        g = root[segment]
        a, b = g.attrs["columns"]
        start, stop = g.attrs["z"], g.attrs["stop"]
        if g.attrs.get("segment") != segment or any(
                type(v) is not int or v < 0 for v in (a, b, start, stop)):
            raise ValueError("Invalid segment or trace bounds")
        shape = (stop - start, b - a)
        xyz = g["xyz"]
        if min(shape) <= 0 or xyz.shape != (*shape, 3) or xyz.dtype != np.float64:
            raise ValueError("Trace metadata disagrees with XYZ dimensions")
        index, z, col = np.asarray(entries, dtype=np.int64).T
        if len(header) == 2:
            if stop != start + 1:
                raise ValueError("Use segment,z,column for multi-row stores")
            z.fill(start)
        if np.any((z < start) | (z >= stop) | (col < a) | (col >= b)):
            raise ValueError(f"Query outside exported rows or columns for {segment}")
        if not np.array_equal(xyz.vindex[z - start, col - a, 2], z):
            raise ValueError("Stored XYZ disagrees with absolute Z")
        family = g[direction]
        if quick != (g.attrs.get("decision_mode") == "default-first") or quick != ("guard_checked" in family):
            raise ValueError("Inconsistent quick store metadata or missing guard_checked array")
        arrays = [family[k] for k in FIELDS]
        if any(v.shape != (9, *shape) or v.dtype != np.uint8 for v in arrays):
            raise ValueError("Expected uint8 profiles with axes offset, row, column")
        selection = (np.arange(9)[:, None], z - start, col - a)
        ct, src, tile = [v.vindex[selection].T for v in arrays]
        if ((src > 4).any() or (tile > 1).any() or ((src == 0) & (tile != 0)).any()
                or ((tile == 0) & (ct != 0)).any()):
            raise ValueError("Invalid sample or provenance flags")
        if quick:
            guard = family["guard_checked"]
            if not isinstance(guard, zarr.Array) or guard.shape != (9, *shape) or guard.dtype != np.uint8:
                raise ValueError("Expected uint8 guard_checked with axes offset, row, column")
            checked = guard.vindex[selection].T
            if (checked > 1).any() or (((src == 2) | (src == 4)) & (checked == 0)).any():
                raise ValueError("Invalid guard_checked or native provenance without a check")
        count = ((src != 0) & (tile != 0)).sum(axis=1).tolist()
        peak = ct.max(axis=1).tolist()
        for j, (values, sources, flags) in enumerate(zip(ct.tolist(), src.tolist(), tile.tolist())):
            i = int(index[j])
            full = count[j] == 9
            records[i] = [i, segment, int(z[j]), int(col[j]), direction, count[j],
                          int(full), peak[j] if full else None,
                          *(v if s else None for v, s in zip(values, sources)), *sources, *flags]
            if guard_checked:
                records[i].extend(checked[j].tolist())
    return records


def export(store, points, out, direction="normal", *, guard_checked=False):
    if out.exists():
        raise FileExistsError("Choose a new private output file")
    root = zarr.open_group(store, mode="r")
    with points.open(encoding="utf-8-sig", newline="") as f:
        records = query(root, csv.reader(f), direction, guard_checked=guard_checked)
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        extra = [f"guard_checked_{d:+d}" for d in range(-4, 5)] if guard_checked else []
        writer.writerow(HEADER + extra)
        writer.writerows(records)
    return dict(profiles=len(records), incomplete=sum(not r[6] for r in records))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", type=Path, required=True)
    cli.add_argument("--points", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--direction", choices=("normal", "axial"), default="normal")
    cli.add_argument("--guard-checked", action="store_true",
                     help="append nine native guard flags from a quick store (0 skipped, 1 checked)")
    args = cli.parse_args()
    result = export(args.store, args.points, args.out, args.direction, guard_checked=args.guard_checked)
    print(json.dumps(result))
    if result["incomplete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
