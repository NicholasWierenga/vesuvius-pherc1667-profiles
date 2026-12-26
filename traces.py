"""Batch native axial and normal CT profiles into one private, segmented Zarr store."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import uuid

import numpy as np
import zarr

from cacheio import retry
from overlay_compare import reference, COMMIT
from trace_core import ROWS, Readers, grid_for, OFFSET, DIRECTIONS
from trace_sample import sample_grid

SOURCES = {"0": "unresolved or invalid", "1": "observed masked plane",
           "2": "native guard", "3": "default overlay support", "4": "both rules"}
DESCRIPTION = dict(
    format="PHerc1667 ordered profiles", version=1, offsets_voxels=OFFSET.tolist(),
    profile_axes=["offset", "row", "column"], rounding="floor(x + 0.5)",
    normal="unit cross(column tangent, row tangent), no recto convention",
    provenance=SOURCES, coordinate_frame="native level-0 voxel indices",
    tile_valid="nonempty aligned 8 x 8 XY tile on that native Z plane",
    overlay=f"https://github.com/ckchmod/pherc1667-bands/tree/{COMMIT}",
    data_terms="https://dl.ash2txt.org/LICENSE.txt", data="EduceLab-Scrolls",
)


def write_array(group, name, array, axes):
    sizes = dict(row=16, column=512, offset=9, xyz=3, zyx=3)
    chunks = tuple(min(n, sizes[a]) for a, n in zip(axes, array.shape, strict=True))
    group.create_array(name, data=np.ascontiguousarray(array), chunks=chunks, fill_value=0,
                       compressors=None, attributes={"_ARRAY_DIMENSIONS": axes})


def serialize(root, trace, xyz, normal, pts, v, active, src, checked=None):
    group = root.create_group(trace["segment"], attributes=trace)
    write_array(group, "xyz", xyz, ["row", "column", "xyz"])
    write_array(group, "normal_xyz", normal, ["row", "column", "xyz"])
    counts = {}
    for d, name in enumerate(DIRECTIONS):
        g = group.create_group(name)
        axes = DESCRIPTION["profile_axes"]
        write_array(g, "nearest_zyx", pts[d], axes+["zyx"])
        write_array(g, "ct", v["union"][d], axes)
        write_array(g, "provenance", src[d], axes)
        if checked is not None:
            write_array(g, "guard_checked", checked[d], axes)
        write_array(g, "tile_valid", active["union"][d].astype("u1"), axes)
        complete = active["union"][d].all(0)
        write_array(g, "complete", complete.astype("u1"), ["row", "column"])
        counts[name] = int(complete.sum())
    return dict(segment=trace["segment"], sites=int(xyz.shape[0]*xyz.shape[1]), **counts)


def write_surface(parent, trace, xyz, values, active, source, *, schema=None):
    """Optional tifxyz sidecars. Geometry is unchanged even at unsupported CT sites."""
    import tifffile
    folder = parent / (trace["segment"]+".tifxyz")
    folder.mkdir(parents=True)
    if min(xyz.shape[:2]) < 2:
        raise ValueError("tifxyz needs a rectangular strip, use --rows 3 or more and >=2 columns")
    def tif(name, matrix):
        tifffile.imwrite(folder/(name+".tif"), np.ascontiguousarray(matrix),
                         photometric="minisblack", metadata=None)
    points = xyz.astype("f4")
    for i, coord in enumerate("xyz"):
        tif(coord, points[..., i])
    steps = [np.median(np.linalg.norm(np.diff(xyz, axis=a), axis=-1)) for a in (1,0)]
    if not np.all(np.isfinite(steps)) or min(steps) <= 0:
        raise ValueError("Invalid median surface spacing")
    ident = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(trace, sort_keys=True))
    meta = dict(format="tifxyz", type="seg", uuid=str(ident), volume_uuid=trace["volume"],
                scale_factor=1.0, scale=[1/float(s) for s in steps],
                bbox=[points.min((0,1)).tolist(), points.max((0,1)).tolist()],
                source_trace=trace, profiles=DESCRIPTION if schema is None else schema,
                channels={"d00..d08":"normal CT uint8 at offsets -4..4 in voxel units",
                          "source00..source08":"corresponding provenance code",
                          "support00..support08":"corresponding 8x8 tile validity, 0 or 1",
                          "complete":"all nine normal tiles valid, 0 or 1"})
    (folder/"meta.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    for i in range(9):
        tif(f"d{i:02d}", values[1,i])
        tif(f"source{i:02d}", source[1,i])
        tif(f"support{i:02d}", active[1,i].astype("u1"))
    tif("complete", active[1].all(0).astype("u1"))



def export(options):
    dest = options.out.resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new output folder: {dest}")
    ref = reference(options.bands)
    specs = [s for s in ROWS if not options.segment or s[1] in options.segment]
    if not specs:
        raise ValueError("No matching native trace")
    readers = Readers(options.cache, options.offline)
    quick = getattr(options, "quick", False)
    if quick:
        from quick_profiles import sample_first
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = []
    try:
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            folder = Path(td)/"bundle"
            folder.mkdir()
            with zarr.config.set({"array.write_empty_chunks": True, "async.concurrency": 2}):
                root = zarr.open_group(str(folder/"profiles.zarr"), mode="w", zarr_format=2)
                schema = dict(DESCRIPTION)
                if quick:
                    schema.update(decision_mode="default-first",
                                  guard_checked="0 means the native guard was skipped, not rejected")
                root.attrs.update(schema)
                with ThreadPoolExecutor(options.workers) as executor:
                    for spec in specs:
                        trace, xyz, normal, pts, _ = grid_for(
                            spec, options.cache, options.offline, options.rows, options.columns, False)
                        checked = None
                        if quick:
                            ct, ok, src, checked, stats = sample_first(readers, ref, executor, trace, pts)
                            values, active = {"union": ct}, {"union": ok}
                            trace.update(decision_mode="default-first", columns_examined=stats,
                                         guard_checked="See profile Zarr for per-slot guard checks")
                        else:
                            values, active, src = sample_grid(readers, ref, executor, trace, pts, False)
                        row = serialize(root, trace, xyz, normal, pts, values, active, src, checked)
                        if options.tifxyz:
                            write_surface(folder, trace, xyz, values["union"], active["union"], src, schema=schema)
                        result.append(row)
                        print(json.dumps(row), flush=True)
            audit = dict(schema=schema, results=result, source_objects=readers.versions(),
                         http=[r.stats for r in readers.created])
            (folder/"manifest.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
            retry(lambda: folder.rename(dest))
    finally:
        readers.close()
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bands", type=Path, required=True, help="pinned ckchmod bands.py")
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True, help="new private bundle directory")
    cli.add_argument("--segment", choices=[s[1] for s in ROWS], action="append",
                     help="repeat for several segments (default all six)")
    cli.add_argument("--rows", type=int, default=1, help="odd count of native rows at the intersection midpoint")
    cli.add_argument("--columns", type=int, nargs=2, help="absolute point start and exclusive stop")
    cli.add_argument("--tifxyz", action="store_true", help="also write native geometry and normal layers")
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--quick", action="store_true",
                     help="Skip guard where default suffices. See the guard_checked slot array.")
    cli.add_argument("--workers", type=int, choices=(1,2,3,4), default=3)
    args = cli.parse_args()
    if args.tifxyz and (args.rows < 3 or (args.columns and args.columns[1]-args.columns[0] < 2)):
        cli.error("tifxyz requires at least 3 rows and 2 columns")
    export(args)


if __name__ == "__main__":
    main()
