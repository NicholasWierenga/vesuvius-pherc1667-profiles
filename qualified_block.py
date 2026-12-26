"""Read a fully qualified block and its nine continuous global XYZ grids, offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import tifffile


def block(q, row, column, height=4, width=128):
    """Window-local inputs. Return display bytes [9,h,w] and global XYZ [9,h,w,3]."""
    if height < 1 or width < 1:
        raise ValueError("Empty block")
    i, j = q.pixel(row, column, window=True)
    q.pixel(row + height - 1, column + width - 1, window=True)
    box = np.s_[i:i+height, j:j+width]
    if not np.all(q.status[box] == 4):
        raise ValueError("The block crosses an unqualified pixel")
    # The native sampler forms coordinates in float32. Widen only the result.
    center = q.xyz[box].astype("f4", copy=False)
    ray = q.direction[box].astype("f4", copy=False)
    delta = np.arange(-4, 5, dtype="f4")[:, None, None, None]
    xyz = (center + delta*ray).astype("f8")
    return q.layers[(slice(None), *box)].copy(), xyz


def audit(folder, read_qualified):
    t = perf_counter()
    q = read_qualified(folder)
    load = perf_counter() - t
    if q.window_yxhw is None:
        raise ValueError("No qualified rectangle")
    top, left, h, w = q.window_yxhw
    if h < 4 or w < 128:
        raise ValueError("No 4 x 128 block fits")
    t = perf_counter()
    direct = tifffile.imread(folder / "window.tif", maxworkers=1)
    tiff = perf_counter() - t
    # A simple baseline. No voxel interpolation or surface recomputation.
    data = np.empty((9, h, w), dtype="u1")
    t = perf_counter()
    for r, c in np.ndindex(h, w):
        for k in range(9):
            data[k, r, c], _ = q.sample(r, c, k - 4, window=True)
    scalar = perf_counter() - t
    if not np.array_equal(data, direct):
        raise ValueError("Window lookup disagrees with the stored TIFF")
    # A centered application block, located entirely in window coordinates.
    row, col = (h - 4)//2, (w - 128)//2
    times = []
    for _ in range(21):
        t = perf_counter()
        display, xyz = block(q, row, col)
        times.append(perf_counter() - t)
    if not np.array_equal(display, direct[:, row:row+4, col:col+128]):
        raise ValueError("Unexpected block data")
    # Compare against a separate read of the producer's saved center and adjusted ray.
    iy, ix = top + row, left + col
    box = np.s_[iy:iy+4, ix:ix+128]
    with np.load(folder / "rays.npz", allow_pickle=False) as raw:
        center = raw["xyz"][box].astype("f4")
        direction = raw["direction"][box].astype("f4")
        if not np.all(raw["status"][box] == 4):
            raise ValueError("Block is not qualified")
        reference = np.stack([np.add(center, np.multiply(direction, d, dtype="f4"), dtype="f4")
                              for d in raw["offsets"]]).astype("f8")
    if not np.array_equal(xyz, reference):
        raise ValueError("Different rays or raster frame")
    restored = q.global_xyz(q.crop_zyx(xyz))
    max_error = float(np.max(np.abs(restored - reference)))
    if max_error > 1e-9:
        raise ValueError("Failed crop-to-global round trip")
    t = perf_counter()
    for k, y, x in np.ndindex(display.shape):
        d = q.signed_offset(row+y, col+x, restored[k,y,x], window=True)
        if d != k - 4:
            raise ValueError("Incorrect signed offset")
    inverse = perf_counter() - t
    return dict(window_rows=h, window_columns=w, qualified_sites=h*w, display_bytes_verified=data.size,
                block_sites=4*128, block_signed_offsets_verified=display.size,
                max_round_trip_error_voxels=max_error,
                milliseconds=dict(validated_open=round(1000*load,3), window_tiff=round(1000*tiff,3),
                                  scalar_all_offsets=round(1000*scalar,3),
                                  block_median_21=round(1000*float(np.median(times)),4),
                                  inverse_all_block_offsets=round(1000*inverse,3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=Path, default=Path(__file__).parent)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reader.resolve(strict=True)))
    from qualified_reader import read_qualified
    print(json.dumps([audit(p, read_qualified) for p in args.folders], indent=2, allow_nan=False))
