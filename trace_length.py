"""Measure adjacent-edge coverage on private, one-row union bundles. No network."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import zarr


def paired(mask):
    """Never link surviving points across an ineligible site or another row."""
    return mask[:-1] & mask[1:]


def lengths(steps, guard, default, union):
    """Inputs are per-site booleans. Steps in mm are between native XYZ neighbors."""
    g, d, u = map(paired, (guard, default, union))
    tests = {
        "guard": g, "default": d, "union": u, "intersection": g & d,
        "guard_only": g & ~d, "default_only": d & ~g, "mixed": u & ~(g | d),
        "guard_only_both_endpoints": paired(guard & ~default),
        "default_only_both_endpoints": paired(default & ~guard),
    }
    mm = {name: float(steps[m].sum()) for name, m in tests.items()}
    mm["net_guard_minus_default"] = mm["guard"] - mm["default"]
    mm["union_minus_default"] = mm["union"] - mm["default"]
    return mm


def runs(edges, steps):
    # Count uninterrupted stretches. A hole always starts a new run.
    cuts = np.flatnonzero(np.diff(np.r_[False, edges, False]))
    spans = [steps[a:b].sum() for a, b in cuts.reshape(-1, 2)]
    return dict(runs=len(spans), longest_mm=float(max(spans, default=0)))


def profiles(group, direction, xyz, steps, study, unique):
    data = group[direction]
    p = data["provenance"][:, 0]
    t = data["tile_valid"][:, 0].astype(bool)
    ct = data["ct"][:, 0]
    pts = data["nearest_zyx"][:, 0]
    if p.shape != (9, len(xyz)) or t.shape != p.shape or ct.shape != p.shape:
        raise ValueError("Expected one complete trace with nine samples per site")
    if (p > 4).any() or np.any(t & (p == 0)) or np.any((ct != 0) & ~t):
        raise ValueError("Invalid support, provenance or CT")
    if not np.array_equal(pts[4, :, ::-1], np.floor(xyz + .5)):
        raise ValueError("Center coordinates do not match native grid")
    # For the measured empty bands there are no surviving masked samples.
    # Refuse mixed planes rather than infer either reader's behavior from a union.
    if np.any(p == 1):
        raise ValueError("Surviving masked planes require separate per-reader validation")
    distinct = np.ones(len(xyz), dtype=bool)
    for i in range(1, 9):
        distinct &= np.all(np.any(pts[:i] != pts[i], axis=-1), axis=0)
    complete = {
        "guard": (t & ((p == 2) | (p == 4))).all(0),
        "default": (t & ((p == 3) | (p == 4))).all(0),
        "union": t.all(0),
    }
    for name, mask in complete.items():
        ref = study["methods"][name]
        if (mask.sum(), (mask & distinct).sum()) != (ref["complete"], ref["nine_distinct"]):
            raise ValueError(f"Support differs from trace study for {direction} {name}")
    result = {}
    for key, subset in (("complete", True), ("distinct", distinct), ("unique_centers", unique),
                        ("distinct_positive_center", distinct & (ct[4] > 0))):
        result[key] = lengths(steps, **{k: v & subset for k, v in complete.items()})
    g, d = paired(complete["guard"]), paired(complete["default"])
    result["guard_only_runs"] = runs(g & ~d, steps)
    result["default_only_runs"] = runs(d & ~g, steps)
    return result


def measure(bundle, study):
    root = zarr.open_group(str(bundle.resolve(strict=True)), mode="r")
    if root.attrs["version"] != 1 or root.attrs["offsets_voxels"] != list(range(-4, 5)):
        raise ValueError("Expected v1 PHerc1667 union bundle")
    if not root.attrs["overlay"].endswith(study["commit"]):
        raise ValueError("Different comparison revision")
    rows, totals = [], {}
    centers, edges, native = Counter(), Counter(), Counter()
    traces = []
    for r in study["rows"]:
        sid, scan = r["segment"], r["scan"]
        group = root[sid]
        attrs = group.attrs
        if r["control"] or (attrs["scan"], attrs["z"]) != (scan, r["z"]):
            raise ValueError("Expected matched real gap rows")
        xyz = group["xyz"][:].astype("f8")
        n = r["results"]["axial_all"]["sites"]
        if xyz.shape != (1, n, 3) or not np.isfinite(xyz).all():
            raise ValueError("Expected a complete, finite single-row profile bundle")
        xyz = xyz[0]
        pitch = float(attrs["pitch_um"])
        if pitch != {"791": 7.91, "324": 3.24}[scan]:
            raise ValueError("Wrong voxel pitch")
        steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * pitch / 1000
        keys = [tuple(q) for q in np.floor(xyz + .5).astype("i4")]
        native.update((scan, tuple(q)) for q in xyz)
        centers.update((scan, q) for q in keys)
        edges.update((scan, min(a, b), max(a, b)) for a, b in zip(keys, keys[1:]))
        row = dict(segment=sid, scan=scan, pitch_um=pitch, sites=n,
                   within_row_repeat_centers=n-len(set(keys)), mm=float(steps.sum()),
                   max_step_over_median=float(steps.max()/np.median(steps)))
        traces.append((group, r, row, xyz, steps, keys))
    for group, r, row, xyz, steps, keys in traces:
        unique = np.array([centers[r["scan"], q] == 1 for q in keys])
        for direction in ("axial", "normal"):
            row[direction] = profiles(group, direction, xyz, steps, r["results"][direction+"_all"], unique)
            for rule, counts in row[direction].items():
                if not rule.endswith("_runs"):
                    totals.setdefault(direction, {}).setdefault(rule, Counter()).update(counts)
        rows.append(row)
    repeats = sum(centers.values()) - len(centers)
    if repeats != study["duplicate_centers"]:
        raise ValueError("Duplicate count differs from study")
    return dict(unit="mm", notes=[
        "Sum consecutive, unrounded XYZ edge lengths within each row. Require both endpoint profiles.",
        "Complete requires all nine offset tiles. Distinct also requires nine different rounded voxels.",
        "Unique centers excludes all sites with repeated scan-specific rounded centers.",
        "Guard-only edges pass guard and fail default. Both-endpoints also requires default to fail at each end.",
        "Rows can overlap. Lengths do not measure unique material or area. The actual gaps lack masked truth."
    ], trace_mm=sum(r["mm"] for r in rows),
                repeated_native_xyz=sum(native.values())-len(native),
                repeated_rounded_centers=repeats, repeated_rounded_edges=sum(edges.values())-len(edges),
                totals=totals, rows=rows)


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    return round(obj, 6) if isinstance(obj, float) else obj


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, required=True, help="Local profiles.zarr")
    cli.add_argument("--study", type=Path, required=True, help="Local all-traces.json")
    cli.add_argument("--out", type=Path, required=True, help="New file for aggregate lengths")
    args = cli.parse_args()
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        result = measure(args.bundle, json.loads(args.study.read_text(encoding="utf-8")))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(rounded(result), f, allow_nan=False, indent=2)
        f.write("\n")
