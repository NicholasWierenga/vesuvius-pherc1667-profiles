"""Generate a private, spatially placed Zarr crop from verified original samples."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from remote import N, SCANS, Reader

CONTEXT = 4
GUARD_RADIUS = 16


def agreement(scan, pair):
    """Score both flanks independently, including expected zeros on the interior."""
    m, u = pair
    if m.shape != (CONTEXT, N, N) or m.dtype != np.uint8 or m.shape != u.shape:
        raise ValueError("Need four complete paired flank planes")
    d = scan.window(u)
    # Same overlapping domain on either side of each integer displacement.
    losses = {"zero": int(np.count_nonzero(m != d))}
    for axis, name in enumerate("zyx"):
        for shift in (-2, -1, 1, 2):
            a = np.moveaxis(m, axis, 0)
            b = np.moveaxis(d, axis, 0)
            l = a[max(0, shift):len(a)+min(0, shift)]
            r = b[max(0, -shift):len(b)-max(0, shift)]
            losses[name + str(shift)] = float(np.mean(l != r))
        losses["flip_" + name] = float(np.mean(m != np.flip(d, axis=axis)))
    losses["swap_xy"] = float(np.mean(m != d.swapaxes(1, 2)))
    worst_signal = float(np.min((m != 0).mean(axis=(1, 2))))
    separation = min(v for k, v in losses.items() if k != "zero")
    ok = losses["zero"] == 0 and worst_signal >= 0.70 and separation >= 0.20
    return {"accepted": bool(ok), "min_nonzero": worst_signal,
            "mismatches": losses.pop("zero"), "negative_mismatch_rates": losses}


def flanks(reader, y, x, band):
    a, b = band
    return tuple((reader.read(False, y, x, p, q), reader.read(True, y, x, p, q))
                 for p, q in [(a-CONTEXT, a), (b, b+CONTEXT)])


def decide(scan, controls):
    left, right = controls
    report = [agreement(scan, v) for v in (left, right)]
    return all(v["accepted"] for v in report), report


def apply(scan, valid, current, donor):
    """Inputs are entirely inside a permitted band. A single live byte vetoes its plane."""
    if current.dtype != np.uint8 or current.ndim != 3 or current.shape[1:] != (N, N):
        raise ValueError("Wrong target type or shape")
    live = current.any(axis=(1, 2))
    provenance = np.broadcast_to(live[:, None, None].astype(np.uint8), current.shape).copy()
    out = current.copy()
    if valid and not live.all():
        if donor is None or donor.shape != current.shape:
            raise ValueError("Missing donor")
        data = scan.window(donor)
        # No extrapolation into sparse or empty original planes.
        fill = ~live & ((data > 0).mean(axis=(1, 2)) >= 0.70)
        out[fill] = data[fill]
        provenance[fill] = 2
    return out, provenance


def guarded(reader, y, x, band, controls, current, raw):
    """Restrict even accepted planes near uncertain exterior support, at tile scale."""
    from halo import neighborhood, guard

    ok, _ = decide(reader.scan, controls)
    out, code = apply(reader.scan, ok, current, raw)
    if np.any(code == 2):
        active, equal = neighborhood(reader, y, x, band, controls)
        trusted = guard(active & equal, GUARD_RADIUS)
        xy = trusted.repeat(8, 0).repeat(8, 1)
        exclude = (code == 2) & ~xy
        out[exclude] = 0
        code[exclude] = 0
    return out, code


def patch(reader, y, x, band, start, stop):
    """One column, level zero. Returns uint8 crop, provenance and JSON-safe audit."""
    scan = reader.scan
    if band not in scan.gaps or not start < stop:
        raise ValueError("Unknown gap or empty interval")
    a, b = band
    if start < a-CONTEXT or stop > b+CONTEXT or stop <= a or start >= b:
        raise ValueError("Select part of one gap, optionally including its four flank planes")
    controls = flanks(reader, y, x, band)
    valid, reports = decide(scan, controls)
    p, q = max(a, start), min(b, stop)
    current = reader.read(False, y, x, p, q)
    raw = None
    if valid and not current.any(axis=(1, 2)).all():
        raw = reader.read(True, y, x, p, q)
    out, src = guarded(reader, y, x, band, controls, current, raw)
    # Context bytes are always from the masked target. Never edit outside [a,b).
    first = controls[0][0][CONTEXT-(p-start):]
    last = controls[1][0][:stop-q]
    ct = np.concatenate((first, out, last))
    code = np.concatenate((np.ones_like(first), src, np.ones_like(last)))
    unresolved = (src == 0).sum(axis=(1, 2))
    supplied = (src == 2).sum(axis=(1, 2))
    report = dict(yx_chunk=[y, x], controls=reports, flank_pass=valid,
                  accepted=bool(supplied.any()),
                  input_live_planes=int(current.any(axis=(1, 2)).sum()),
                  recovered_planes=int(np.count_nonzero(supplied == N*N)),
                  partial_planes=int(np.count_nonzero((supplied > 0) & (unresolved > 0))),
                  abstained_planes=int(np.count_nonzero(unresolved == N*N)),
                  supplied_voxels=int(supplied.sum()), unresolved_voxels=int(unresolved.sum()))
    return ct, code, report


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(reader, dest, band, z, yx, size, *, trace=None):
    """Write a standalone, uncompressed Zarr v2 NGFF crop, never an in-place edit."""
    scan = reader.scan
    dest = Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new path. {dest} already exists")
    y, x = yx
    h, w = size
    start, stop = z
    if min(h, w) < 1 or y < 0 or x < 0 or (y+h)*N > scan.shape[1] or (x+w)*N > scan.shape[2]:
        raise ValueError("Select complete XY chunks within the volume")
    shape = (stop-start, h*N, w*N)
    depth = min(N, stop-start)
    origin = (start, y*N, x*N)
    reports = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "crop"
        root.mkdir()
        dump(root / ".zgroup", dict(zarr_format=2))
        for key in ("0", "provenance"):
            (root/key).mkdir()
            dump(root/key/".zarray", dict(zarr_format=2, chunks=[depth,N,N], shape=shape,
                 dtype="|u1", order="C", compressor=None, filters=None, fill_value=0,
                 dimension_separator="/"))
        for i in range(h):
            for j in range(w):
                ct, src, report = patch(reader, y+i, x+j, band, start, stop)
                reports.append(report)
                for key, data in [("0", ct), ("provenance", src)]:
                    for k in range(0, len(data), depth):
                        part = data[k:k+depth]
                        block = np.zeros((depth, N, N), np.uint8)
                        block[:len(part)] = part
                        folder = root/key/str(k//depth)/str(i)
                        folder.mkdir(parents=True, exist_ok=True)
                        block.tofile(folder/str(j))
        ds = dict(path="0", coordinateTransformations=[
            dict(type="scale", scale=[scan.um]*3),
            dict(type="translation", translation=[round(v*scan.um, 6) for v in origin])])
        ms = dict(version="0.4", name=scan.volume, datasets=[ds],
                  axes=[dict(type="space", name=k, unit="micrometer") for k in "zyx"])
        audit = dict(masked=scan.url(False), original=scan.url(True), origin_zyx=origin,
                     gap_z=band, input_window=[scan.low, scan.low+scan.width],
                     provenance={"0": "unresolved", "1": "unchanged masked plane",
                                 "2": "windowed original voxel"}, reports=reports,
                     guard_radius_tiles=GUARD_RADIUS, trace=trace,
                     sources=reader.versions, http=reader.stats)
        dump(root/".zattrs", {"multiscales": [ms], "pherc1667": audit})
        # Windows indexing services can briefly hold a newly written directory.
        for delay in (0.05, .1, .2, .4, None):
            try:
                root.rename(dest)
                break
            except PermissionError:
                if delay is None or dest.exists():
                    raise
                time.sleep(delay)
    return dict(path=str(dest), shape=shape, origin=origin,
                recovered_chunk_planes=sum(r["recovered_planes"] for r in reports),
                partial_chunk_planes=sum(r["partial_planes"] for r in reports),
                unresolved_chunk_planes=sum(r["abstained_planes"]+r["partial_planes"] for r in reports),
                supplied_voxels=sum(r["supplied_voxels"] for r in reports),
                unresolved_voxels=sum(r["unresolved_voxels"] for r in reports),
                http=reader.stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scan", choices=SCANS, required=True, help="791 = 7.91 µm, 324 = 3.24 µm")
    cli.add_argument("--gap", type=int, default=1, help="1-based, ordered by z")
    cli.add_argument("--yx", type=int, nargs=2, required=True, help="top left XY chunk in Y X order")
    cli.add_argument("--size", type=int, nargs=2, default=(1, 1), help="chunk counts Y X")
    cli.add_argument("--z", type=int, nargs=2, help="absolute start and exclusive stop")
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    scan = SCANS[args.scan]
    if not 1 <= args.gap <= len(scan.gaps):
        cli.error("Gap index outside this scan")
    band = scan.gaps[args.gap-1]
    z = args.z or (band[0]-CONTEXT, band[1]+CONTEXT)
    result = export(Reader(scan, args.cache, args.offline), args.out, band, z, args.yx, args.size)
    print(json.dumps(result, indent=2))
    if result["unresolved_chunk_planes"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
