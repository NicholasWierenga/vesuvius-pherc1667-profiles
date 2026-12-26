"""Replay selected nine-row PHerc1667 illustrations from an existing private cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
import zarr

SEGMENT = "20231122192640"


def run(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from trace_core import ROWS, Readers, grid_for, DIRECTIONS
    from trace_sample import sample_grid, metrics
    from overlay_compare import COMMIT, reference

    spec, = [s for s in ROWS if s[1] == SEGMENT]
    ref = reference(args.bands)
    lo, hi = args.columns
    trace, xyz, normals, pts, _ = grid_for(spec, args.cache, True, 9, (lo, hi), False)
    readers = Readers(args.cache, offline=True)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            values, active, provenance = sample_grid(readers, ref, pool, trace, pts, False)
    finally:
        readers.close()
    root = zarr.open_group(str(args.bundle.resolve(strict=True)), mode="r")
    group = root[SEGMENT]
    if not root.attrs["overlay"].endswith(COMMIT) or not np.array_equal(
            xyz, group["xyz"][:]) or not np.array_equal(normals, group["normal_xyz"][:]):
        raise ValueError("Different revision or surface geometry")
    if list(group.attrs["columns"]) != [lo, hi]:
        raise ValueError("Supplied bounds differ from the saved strip")
    report = dict(commit=COMMIT, segment=SEGMENT, rows=9, columns=hi-lo,
                  column_bounds=[lo, hi], scope="selected illustration, no independent masked target",
                  first_z=trace["z"], stop=trace["stop"])
    for i, name in enumerate(DIRECTIONS):
        v = {k: x[i] for k, x in values.items()}
        valid = {k: x[i] for k, x in active.items()}
        result = metrics(v, valid, pts[i], False, np.ones((9, hi-lo), bool))
        full = valid["union"].all(0)
        checks = dict(ct=v["union"], tile_valid=valid["union"], provenance=provenance[i],
                      complete=full, nearest_zyx=pts[i])
        for field, actual in checks.items():
            if not np.array_equal(actual, group[name][field][:]):
                raise ValueError(f"Saved strip differs at {name}/{field}")
        result.update(verified_slots=v["union"].size, verified_profiles=full.size)
        if name == "normal" and args.tifxyz:
            import tifffile
            for field, prefix in [("ct", "d"), ("tile_valid", "support"), ("provenance", "source")]:
                for layer, actual in enumerate(checks[field]):
                    path = args.tifxyz / f"{prefix}{layer:02d}.tif"
                    saved = tifffile.imread(path, maxworkers=1)
                    if saved.dtype != np.uint8 or not np.array_equal(actual, saved):
                        raise ValueError(f"TIFF differs at {field} offset {layer-4}")
            if not np.array_equal(full, tifffile.imread(args.tifxyz / "complete.tif", maxworkers=1)):
                raise ValueError("TIFF completion mask differs")
            result["verified_normal_sidecars"] = 28
        for method, row in result["methods"].items():
            observed = valid[method].all(0)
            row.update(active_slots=int(valid[method].sum()),
                       min_row_complete=int(observed.sum(1).min()),
                       max_row_complete=int(observed.sum(1).max()),
                       union_only_profiles=int((full & ~observed).sum()),
                       method_only_profiles=int((observed & ~full).sum()),
                       fully_supported_columns=int(observed.all(0).sum()),
                       midpoint_complete=int(observed[4].sum()))
        report[name] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).parent)
    parser.add_argument("--columns", type=int, nargs=2, default=(0, 192), metavar=("START", "STOP"))
    parser.add_argument("--tifxyz", type=Path, help="Optional local exported TIFF sidecars to check")
    for name in ("cache", "bands", "bundle", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        args = parser.parse_args()
        result = run(args)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(result))
