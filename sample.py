"""Sample a private CSV of global Z,Y,X voxel coordinates in the known bands."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from remote import N, Reader, SCANS
from repair import patch


def sample(reader, points):
    """Return one record per input point, in order. Round with NumPy rint."""
    points = np.asarray(points, dtype="f8")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected a finite N by 3 array in global ZYX order")
    scan = reader.scan
    rounded = np.rint(points)
    if (points < 0).any() or (rounded >= scan.shape).any():
        raise ValueError("Point outside the shared scan grid")
    groups = {}
    for i, (z, y, x) in enumerate(rounded.astype(int).tolist()):
        band = next((b for b in scan.gaps if b[0] <= z < b[1]), None)
        if band is None or y//N >= scan.shape[1]//N or x//N >= scan.shape[2]//N:
            raise ValueError(f"Point {i} outside a known gap or full XY chunk")
        groups.setdefault((band, y//N, x//N), []).append((z, y, x, i))
    records = [None]*len(points)
    for (band, cy, cx), group in groups.items():
        # Combine only contiguous requested slices into the same byte range.
        buckets = []
        for position in sorted(group):
            if not buckets or position[0] > buckets[-1][-1][0]+1:
                buckets.append([])
            buckets[-1].append(position)
        for batch in buckets:
            start, stop = batch[0][0], batch[-1][0]+1
            data, source, _ = patch(reader, cy, cx, band, start, stop)
            for z, y, x, i in batch:
                k, j, l = z-start, y % N, x % N
                ty, tx = j//8*8, l//8*8
                code = int(source[k, j, l])
                active = bool(data[k, ty:ty+8, tx:tx+8].any())
                value = int(data[k, j, l]) if code else None
                records[i] = dict(index=i, z=z, y=y, x=x, provenance=code,
                                  abstained=not code, tile_valid=active,
                                  ct_uint8=value, at_least_64=(value >= 64 if code else None))
    return records


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scan", choices=SCANS, required=True)
    cli.add_argument("--points", type=Path, required=True, help="CSV with exact header z,y,x")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Choose a new private output file")
    with args.points.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        if next(rows, []) != ["z", "y", "x"]:
            cli.error("Expected CSV header z,y,x")
        points = list(rows)
    reader = Reader(SCANS[args.scan], args.cache, args.offline)
    results = sample(reader, points)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    missing = sum(d["abstained"] for d in results)
    print(json.dumps(dict(sites=len(results), unresolved=missing, http=reader.stats)))
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
