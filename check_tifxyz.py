"""Verify an ordered traces.py TIFF strip against private Zarr and cached VCPS.

Read only. Compares the saved CT samples with their TIFF copies, without
re-reading the CT volume. Emits aggregate counts only.
"""
import argparse
import json
from pathlib import Path
import uuid

import numpy as np
import tifffile
import zarr

from live import ROWS
from remote import SCANS
from surfaces import surface_row


def require(ok, label):
    if not ok:
        raise ValueError("Strip check failed: " + label)


def read_tif(path, shape, dtype):
    with tifffile.TiffFile(path) as f:
        page = f.pages[0]
        require(len(f.pages) == 1 and page.shape == shape and page.dtype == dtype
                and page.samplesperpixel == 1 and page.photometric == 1
                and page.tags.valueof("Orientation", 1) == 1, path.name + " layout")
        return page.asarray(maxworkers=1)


def check_strip(bundle, cache, segment, rows, columns):
    """Compare a specified native midpoint rectangle, including its original order."""
    spec, = (s for s in ROWS if s[1] == segment)
    key, _, index, first, _ = spec
    scan = SCANS[key]
    a, b = scan.gaps[index]
    mid = (max(first, a) + b) // 2
    start, stop = mid - rows // 2, mid + rows // 2 + 1
    c0, c1 = columns
    shape = (rows, c1 - c0)
    require(rows >= 3 and rows % 2 and start - 4 >= a and stop + 4 <= b
            and 0 <= c0 < c1 - 1, "native selection")
    folder = bundle / (segment + ".tifxyz")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    root = zarr.open_group(bundle / "profiles.zarr", mode="r", use_consolidated=False)
    group, schema = root[segment], dict(root.attrs)
    trace = dict(group.attrs)
    axes = ["offset", "row", "column"]
    offsets = np.arange(-4, 5)
    require(schema == meta["profiles"] == manifest["schema"]
            and schema["profile_axes"] == axes and schema["offsets_voxels"] == offsets.tolist()
            and schema["coordinate_frame"] == "native level-0 voxel indices"
            and schema["rounding"] == "floor(x + 0.5)"
            and "cross(column tangent, row tangent)" in schema["normal"], "profile metadata")
    expected = dict(segment=segment, scan=key, volume=scan.volume, pitch_um=scan.um,
                    band=[a, b], z=start, stop=stop, midpoint=mid, columns=[c0, c1],
                    original=scan.url(True), masked=scan.url(False))
    require(meta["source_trace"] == trace and expected.items() <= trace.items(), "origin")
    require(meta["format"] == "tifxyz" and meta["type"] == "seg" and meta["scale_factor"] == 1
            and meta["volume_uuid"] == scan.volume and str(uuid.UUID(meta["uuid"])) == meta["uuid"],
            "geometry frame")
    require(not (folder / "mask.tif").exists() and not (folder / "valid.tif").exists(),
            "unexpected vertex mask")

    def array(key, dims, dtype):
        data = group[key]
        require(data.attrs["_ARRAY_DIMENSIONS"] == dims and data.dtype == dtype
                and data.nchunks_initialized == data.nchunks, key + " storage")
        return data[:]

    # The tangent at a clipped column needs its neighbor outside the requested strip.
    require((cache / "surfaces" / segment).is_dir(), "offline cache")
    blocks = []
    for z in range(start - 1, stop + 1):
        audit = {}
        row = surface_row(segment, scan.volume, z, cache, offline=True, audit=audit)
        require(c1 <= len(row) and audit["url"] == trace["url"]
                and audit["etag"] == trace["etag"], "VCPS source")
        blocks.append(row[max(c0 - 1, 0):c1 + 1].copy())
    grid = np.stack(blocks)
    col = np.arange(c1 - c0) + int(c0 > 0)
    xyz = grid[1:-1, col]
    dims = ["row", "column", "xyz"]
    require(np.array_equal(xyz, array("xyz", dims, "f8")), "ordered native points")
    points = np.stack([read_tif(folder / (x + ".tif"), shape, "f4") for x in "xyz"], axis=-1)
    require(np.array_equal(points, xyz.astype("f4")), "float32 geometry")
    bounds = [points.min((0, 1)), points.max((0, 1))]
    scale = [1 / np.median(np.linalg.norm(np.diff(xyz, axis=i), axis=-1)) for i in (1, 0)]
    require(np.array_equal(bounds, meta["bbox"]) and np.allclose(scale, meta["scale"],
            rtol=1e-12, atol=0), "XYZ bounds or column/row scale")
    du = grid[1:-1, np.minimum(col + 1, grid.shape[1] - 1)] - grid[1:-1, np.maximum(col - 1, 0)]
    dv = grid[2:, col] - grid[:-2, col]
    normals = np.cross(du, dv)
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    require(np.all(lengths > 0), "undefined tangent")
    normals /= lengths
    require(np.allclose(normals, array("normal_xyz", dims, "f8"), rtol=0, atol=1e-14),
            "normal orientation")
    nearest = np.floor(xyz + offsets[:, None, None, None] * normals + .5).astype("i4")
    require(np.array_equal(nearest[..., ::-1], array("normal/nearest_zyx", axes + ["zyx"], "i4")),
            "normal voxel addresses")

    layers = {}
    for name, prefix in (("ct", "d"), ("provenance", "source"), ("tile_valid", "support")):
        layers[name] = array("normal/" + name, axes, "u1")
        require(layers[name].shape == (9,) + shape, name + " shape")
        for i in range(9):
            path = folder / f"{prefix}{i:02d}.tif"
            require(np.array_equal(read_tif(path, shape, "u1"), layers[name][i]), path.name)
    require(layers["tile_valid"].max() <= 1 and layers["provenance"].max() <= 4, "codes")
    complete = layers["tile_valid"].all(0)
    result, = (r for r in manifest["results"] if r["segment"] == segment)
    require(np.array_equal(complete, read_tif(folder / "complete.tif", shape, "u1"))
            and np.array_equal(complete, array("normal/complete", axes[1:], "u1"))
            and result["normal"] == int(complete.sum()) and result["sites"] == complete.size,
            "profile completion")
    return dict(segment=segment, rows=rows, columns=shape[1], sites=complete.size,
                normal_slots=int(layers["ct"].size), complete=int(complete.sum()), tiffs=31)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--segment", choices=[s[1] for s in ROWS], required=True)
    cli.add_argument("--rows", type=int, required=True)
    cli.add_argument("--columns", nargs=2, type=int, required=True)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        print(json.dumps(check_strip(**vars(cli.parse_args()))))
