"""Private Villa CPU surface composites from an ordered profiles.zarr bundle."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from vc_native import COMMIT, METHODS, cpu


def prepare(ct, source, tile, coords):
    """Return four nine-layer stacks plus counts of slots and distinct voxels."""
    if (ct.ndim != 3 or ct.shape[0] != 9 or source.shape != ct.shape or
            tile.shape != ct.shape or coords.shape != ct.shape + (3,) or
            any(a.dtype != np.uint8 for a in (ct, source, tile)) or coords.dtype.kind != "i"):
        raise ValueError("Expected synchronized 9 x rows x columns arrays and integer ZYX")
    if np.any(source > 4) or np.any(tile > 1):
        raise ValueError("Unrecognized source or support flags")
    valid = (source > 0) & (tile == 1)
    if np.any((ct != 0) & ~valid) or np.any(coords[valid] < 0):
        raise ValueError("Inconsistent CT, coordinates or support")
    unique = valid.copy()
    for i in range(1, 9):
        repeated = (coords[i] == coords[:i]).all(-1) & valid[i] & valid[:i]
        if np.any(repeated & (ct[i] != ct[:i])):
            raise ValueError("Different measurements at one native address")
        unique[i] &= ~repeated.any(0)
    slots = np.where(valid, ct.astype("f4"), np.nan)
    variants = np.stack((slots, np.where(unique, slots, np.nan),
                         np.where(valid, slots, 0), np.where(ct > 0, slots, np.nan)), axis=1)
    return variants, valid.sum(0, dtype="u1"), unique.sum(0, dtype="u1")


def check_native(stacks, actual):
    """Independent reference for Villa's default cutoff and upper middle order statistic."""
    n = np.isfinite(stacks).sum(0)
    mean = np.nansum(stacks, axis=0) / np.maximum(n, 1).astype("f4")
    maximum = np.where(np.isfinite(stacks), stacks, -1).max(0)
    ordered = np.sort(stacks, axis=0)  # NaNs last
    median = np.take_along_axis(ordered, (n//2)[None], axis=0)[0]
    expected = np.stack((mean, maximum, median))
    expected[:, n == 0] = np.nan
    if not np.array_equal(actual, expected, equal_nan=True):
        raise RuntimeError("Native reduction differs from NumPy check")


def project(reduce, ct, source, tile, coords, weight, minimum):
    stacks, count, unique = prepare(ct, source, tile, coords)
    native = reduce(stacks)
    check_native(stacks, native)
    values = native[:, 0 if weight == "slots" else 1].copy()
    eligible = (count if weight == "slots" else unique) >= minimum
    values[:, ~eligible] = np.nan
    complete = count == 9
    partial = (count > 0) & ~complete
    stats = Counter(sites=count.size, complete=complete.sum(), partial=partial.sum(),
                    empty=(count == 0).sum(), zero_supported_slots=(stacks[:, 0] == 0).sum(),
                    complete_repeated=(complete & (unique < 9)).sum(),
                    complete_zero_only=(complete & np.isnan(native[0, 3])).sum(),
                    output_sites=eligible.sum())
    for method, (slots, once, zeros, positive) in zip(METHODS, native, strict=True):
        stats[method+"_empty_but_numeric_zero_fill"] = ((count == 0) & np.isfinite(zeros)).sum()
        stats[method+"_partial_zero_fill_changes"] = (partial & (slots != zeros)).sum()
        # A lost result (NaN instead of a finite number) is counted as changed.
        stats[method+"_complete_drop_zero_changes"] = (complete & (slots != positive)).sum()
        stats[method+"_complete_unique_changes"] = (complete & (slots != once)).sum()
    outputs = dict(zip(METHODS, values, strict=True))
    outputs.update(supported_slots=count, distinct_voxels=unique, valid=eligible.astype("u1"))
    return outputs, {k: int(v) for k, v in stats.items()}


def process(group, dest, reduce, weight, minimum):
    _, rows, cols = group["ct"].shape
    if not (rows > 0 and 0 < cols <= 100_000):
        raise ValueError("Expected nonempty ordered VCPS data within the sampler's width limit")
    step = max(1, 64000//cols)
    counts = Counter()
    arrays = {}
    for start in range(0, rows, step):
        idx = slice(start, min(rows, start+step))
        fields = [group[k][:, idx] for k in ("ct", "provenance", "tile_valid", "nearest_zyx")]
        output, stats = project(reduce, *fields, weight, minimum)
        if not np.array_equal(output["supported_slots"] == 9, group["complete"][idx]):
            raise ValueError("Input complete flag disagrees with active slots")
        counts.update(stats)
        if dest is None:
            continue
        for k, val in output.items():
            if not start:
                arrays[k] = dest.create_array(
                    k, shape=(rows, cols), chunks=(min(rows, step, 16), min(cols, 512)),
                    dtype=val.dtype, fill_value=np.nan if k in METHODS else 0, compressors=None,
                    attributes={"_ARRAY_DIMENSIONS": ["row", "column"]})
            arrays[k][idx] = val
            if not np.array_equal(arrays[k][idx], val, equal_nan=True):
                raise RuntimeError(f"Output readback failed for {k}")
    return counts


def run(args, dest=None):
    source = zarr.open_group(str(args.profiles.resolve(strict=True)), mode="r")
    if (source.attrs.get("format") != "PHerc1667 ordered profiles" or
            source.attrs.get("version") != 1 or
            source.attrs.get("offsets_voxels") != list(range(-4, 5))):
        raise ValueError("Expected a native v1 profiles.zarr bundle")
    info = dict(villa=COMMIT, weight=args.weight, min_valid=args.min_valid,
                axes=["row", "column"], outputs=list(METHODS), missing="NaN")
    if dest is not None:
        dest.attrs.update(info)
    totals = {d: Counter() for d in ("axial", "normal")}
    per_segment = {}
    with cpu(args.villa, args.compiler, args.scratch) as reduce:
        for segment in sorted(source.group_keys()):
            grid = source[segment]
            target = None
            if dest is not None:
                attrs = {k: grid.attrs[k] for k in ("segment", "scan", "z", "stop", "columns", "pitch_um")}
                target = dest.create_group(segment, attributes=attrs)
            per_segment[segment] = {}
            for d in totals:
                out = None if target is None else target.create_group(d)
                result = process(grid[d], out, reduce, args.weight, args.min_valid)
                totals[d].update(result)
                per_segment[segment][d] = result
    if not per_segment:
        raise ValueError("No ordered segments")
    return dict(**info, totals=totals, segments=per_segment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--villa", type=Path, required=True, help="Pinned Villa checkout root")
    parser.add_argument("--profiles", type=Path, required=True, help="Local private profiles.zarr")
    parser.add_argument("--out", type=Path, help="New private projection Zarr directory")
    parser.add_argument("--report", type=Path, help="New aggregate JSON file")
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--scratch", type=Path, help="Existing directory for temporary compiler files")
    parser.add_argument("--weight", choices=("slots", "voxels"), default="slots")
    parser.add_argument("--min-valid", type=int, choices=range(1, 10), default=9)
    args = parser.parse_args()
    if any(path and path.exists() for path in (args.out, args.report)):
        parser.error("Choose fresh destinations")
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1,
                          "array.read_missing_chunks": False, "array.write_empty_chunks": True}):
        if args.out:
            with TemporaryDirectory(dir=args.out.parent) as temp:
                path = Path(temp) / "projection.zarr"
                stats = run(args, zarr.open_group(str(path), mode="w", zarr_format=2))
                path.rename(args.out)
        else:
            stats = run(args)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(stats, f, allow_nan=False, indent=2)
            f.write("\n")
    print(json.dumps(stats["totals"], indent=2))


if __name__ == "__main__":
    main()
