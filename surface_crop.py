"""Place a local Zarr crop directly at a published native VCPS trace point."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from remote import SCANS, N, Reader
from repair import export
from surfaces import surface_row


def locate(xyz, point, shape):
    """Find a chosen trace vertex, or the chunk with most unique samples."""
    yx = np.floor(xyz[:, 1::-1]+.5).astype(np.int64)
    inside = ((yx >= 0) & (yx < shape[1:])).all(axis=1)
    if point is None:
        unique = np.unique(yx[inside], axis=0)
        if not len(unique):
            raise ValueError("No in-bounds surface points")
        chunks, n = np.unique(unique//N, axis=0, return_counts=True)
        pos = chunks[n.argmax()]
    else:
        if not 0 <= point < len(yx) or not inside[point]:
            raise ValueError("Point outside the VCPS row or scan")
        pos = yx[point]//N
    count = int(np.count_nonzero(inside & (yx//N == pos).all(axis=1)))
    return tuple(map(int, pos)), count


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scan", choices=SCANS, required=True)
    cli.add_argument("--segment", required=True, help="native ordered VCPS segment ID")
    cli.add_argument("--slice", type=int, required=True, help="absolute Z inside a gap")
    cli.add_argument("--point", type=int, help="zero-based point in the row (default densest chunk)")
    cli.add_argument("--radius", type=int, default=4, help="axial context each side of --slice")
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    scan = SCANS[args.scan]
    band = next(((a, b) for a, b in scan.gaps if a <= args.slice < b), None)
    if band is None or args.radius < 0:
        cli.error("Choose a slice in a gap and nonnegative radius")
    z = args.slice-args.radius, args.slice+args.radius+1
    if z[0] < band[0]-4 or z[1] > band[1]+4:
        cli.error("Requested radius exceeds available context")
    trace = dict(radius=args.radius, point=args.point, selection=(
        "densest chunk" if args.point is None else "zero-based row index"))
    row = surface_row(args.segment, scan.volume, args.slice, args.cache,
                      offline=args.offline, audit=trace)
    yx, n = locate(row, args.point, scan.shape)
    result = export(Reader(scan, args.cache, args.offline), args.out, band, z, yx, (1, 1),
                    trace=trace)
    result.update(segment=args.segment, row_points_in_crop=n)
    print(json.dumps(result, indent=2))
    if result["unresolved_chunk_planes"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
