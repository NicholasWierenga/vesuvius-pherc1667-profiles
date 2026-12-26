"""Audit six native midpoint rows from an offline VCPS cache. No CT reads.

A profile is nine offsets along a local unit normal. Distinct voxel addresses
and distinct 1 x 8 x 8 support tiles are counted separately within each
profile. Angles describe discretization and local variation, not uncertainty
bounds or a certificate that a trace is on the right sheet.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from live import ROWS
from remote import SCANS
from surfaces import surface_row


def unit(v):
    length = np.linalg.norm(v, axis=-1)
    if not np.all(np.isfinite(length) & (length > 1e-8)):
        raise ValueError("Unusable tangent pair")
    return v / length[..., None]


def degrees(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(axis=-1), -1., 1.)))


def row_metrics(grid, shape):
    """Independent geometry, using XYZ vertices, native ZYX shape and half-up rounding."""
    before, center, after = grid
    edges = np.diff(center, axis=0)
    du = np.vstack((edges[0], (center[2:] - center[:-2]) / 2, edges[-1]))
    normal = unit(np.cross(du, (after - before) / 2))
    # Sensitivity to one-sided instead of centered row (z) tangents.
    low = unit(np.cross(du, center - before))
    high = unit(np.cross(du, after - center))
    offsets = np.arange(-4, 5)[None, :, None]
    xyz = np.floor(center[:, None] + offsets * normal[:, None] + 0.5).astype("i8")
    zyx = xyz[..., ::-1].transpose(2, 0, 1)
    # ravel_multi_index raises on any out-of-volume sample.
    voxel = np.ravel_multi_index(zyx, shape)
    step = np.array([1, 8, 8])
    tile = np.ravel_multi_index(zyx // step[:, None, None], (np.array(shape) + step - 1) // step)
    return {
        "voxel": voxel,
        "tile": tile,
        "adjacent": degrees(normal[1:], normal[:-1]),
        "one_sided": degrees(low, high),
    }


def distinct(keys):
    """Count distinct keys per site without assuming repeats are consecutive."""
    return 1 + np.count_nonzero(np.diff(np.sort(keys, axis=1), axis=1), axis=1)


def summary(records):
    def join(name):
        return np.concatenate([record[name] for record in records])

    def angles(deg):
        p50, p95, maximum = np.percentile(deg, [50, 95, 100]).round(3)
        return dict(pairs=len(deg), p50=float(p50), p95=float(p95), maximum=float(maximum),
                    gt30=int((deg > 30).sum()), ge90=int((deg >= 90).sum()))

    voxel = join("voxel")
    nv, nt = distinct(voxel), distinct(join("tile"))
    return dict(
        sites=len(nv),
        voxel_hist_1_to_9=np.bincount(nv, minlength=10)[1:].tolist(),
        tile_hist_1_to_9=np.bincount(nt, minlength=10)[1:].tolist(),
        repeat_slots=int((9 - nv).sum()),
        profiles_reusing_center=int(((voxel == voxel[:, 4:5]).sum(axis=1) > 1).sum()),
        adjacent_column_degrees=angles(join("adjacent")),
        opposing_row_stencil_degrees=angles(join("one_sided")),
    )


def audit(cache, study=None):
    rows, records, by_scan, expected = [], [], {}, []
    for key, segment, index, first, _ in ROWS:
        scan = SCANS[key]
        a, b = scan.gaps[index]
        z = (max(a, first) + b) // 2
        if not (cache / "surfaces" / segment).is_dir():
            raise FileNotFoundError("Missing surface cache for " + segment)
        grid = np.stack([surface_row(segment, scan.volume, q, cache, offline=True)
                         for q in (z - 1, z, z + 1)])
        record = row_metrics(grid, scan.shape)
        records.append(record)
        by_scan.setdefault(key, []).append(record["voxel"])
        centers = record["voxel"][:, 4]
        expected.append((key, segment, z, len(centers), int((distinct(record["voxel"]) == 9).sum())))
        rows.append(dict(segment=segment, scan=key,
                         duplicate_centers=len(centers) - len(np.unique(centers)),
                         **summary([record])))
    total = summary(records)
    groups = [np.concatenate(group) for group in by_scan.values()]
    total["unique_center_voxels"] = sum(len(np.unique(g[:, 4])) for g in groups)
    total["unique_normal_voxels"] = sum(len(np.unique(g)) for g in groups)
    if study is not None:
        measured = [(r["scan"], r["segment"], r["z"], r["results"]["normal_all"]["sites"],
                     r["results"]["normal_all"]["distinct_voxel_profiles"])
                    for r in study["rows"] if not r["control"]]
        duplicates = total["sites"] - total["unique_center_voxels"]
        if sorted(expected) != sorted(measured) or duplicates != study["duplicate_centers"]:
            raise ValueError("Study and independent midpoint geometry disagree")
    return dict(total=total, rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--study", type=Path, help="Optional real trace_study.py JSON to check")
    args = cli.parse_args()
    comparison = json.loads(args.study.read_text(encoding="utf-8")) if args.study else None
    print(json.dumps(audit(args.cache, comparison), indent=2))
