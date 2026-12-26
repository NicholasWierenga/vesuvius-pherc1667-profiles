"""Offline reader for a qualified-window export. Requires NumPy and tifffile.

A signed offset names a page along the stored ray. Status 4 is qualified.
Status 3 retains warning pixels for inspection only. This checks consistency
of the exported files, not the source CT or the physical sheet position.
"""
import argparse
from dataclasses import dataclass
import json
from operator import index
from pathlib import Path

import numpy as np
import tifffile


def _check(ok, label):
    if not ok:
        raise ValueError("Invalid qualified window: " + label)


def _max_area(mask):
    """Maximum all-true area using row heights and intersected horizontal runs."""
    w = mask.shape[1]
    x = np.arange(w)
    height, left, right = np.zeros(w, int), np.zeros(w, int), np.full(w, w)
    best = 0
    for row in mask:
        lo = np.maximum.accumulate(np.where(row, 0, x + 1))
        hi = np.minimum.accumulate(np.where(row, w, x)[::-1])[::-1]
        height = np.where(row, height + 1, 0)
        left = np.where(row, np.maximum(left, lo), 0)
        right = np.where(row, np.minimum(right, hi), w)
        best = max(best, int(np.max(height * (right - left))))
    return best


def _tiff(path, pages):
    with tifffile.TiffFile(path) as t:
        _check(len(t.pages) == pages and all(
            page.dtype == np.uint8 and page.samplesperpixel == 1 and page.photometric == 1
            and page.tags.valueof("Orientation", 1) == 1 for page in t.pages), path.name)
        images = [page.asarray(maxworkers=1) for page in t.pages]
        return images[0] if pages == 1 else np.stack(images)


@dataclass
class Qualified:
    layers: np.ndarray
    status: np.ndarray
    xyz: np.ndarray
    direction: np.ndarray
    origin_zyx: np.ndarray
    window_yxhw: tuple | None

    def pixel(self, row, column, *, window=False, allow_warning=False):
        """Return full raster indices. Window-local arguments require window=True."""
        row, column = index(row), index(column)
        if window and self.window_yxhw is None:
            raise ValueError("No qualified rectangle")
        y, x, h, w = self.window_yxhw if window else (0, 0, *self.status.shape)
        if not (0 <= row < h and 0 <= column < w):
            raise IndexError("Outside the selected raster")
        ij = y + row, x + column
        if self.status[ij] != 4 and not (allow_warning and self.status[ij] == 3):
            raise ValueError("Unqualified pixel")
        return ij

    def sample(self, row, column, offset=0, **options):
        """Return display byte and native global XYZ, widened after float32 ray evaluation."""
        i, j = self.pixel(row, column, **options)
        d = index(offset)
        if abs(d) > 4:
            raise IndexError("Offset outside -4 through +4")
        # The renderer multiplies and adds in float32. Widening first can change a display byte.
        point = (self.xyz[i, j] + np.float32(d) * self.direction[i, j]).astype(float)
        return int(self.layers[d + 4, i, j]), point

    def crop_zyx(self, global_xyz):
        return np.asarray(global_xyz, float)[..., ::-1] - self.origin_zyx

    def global_xyz(self, crop_zyx):
        return (np.asarray(crop_zyx, float) + self.origin_zyx)[..., ::-1]

    def signed_offset(self, row, column, global_xyz, **options):
        """Accept an exact native float32 or ideal float64 vector on this same ray."""
        i, j = self.pixel(row, column, **options)
        point = np.asarray(global_xyz, float)
        _check(point.shape == (3,) and np.isfinite(point).all(), "global XYZ")
        center, direction = self.xyz[i, j], self.direction[i, j]
        delta, n = point - center, direction.astype(float)
        d = int(np.rint((delta @ n) / (n @ n)))
        _check(abs(d) <= 4, "off-ray coordinate")
        native = center + np.float32(d) * direction
        ideal = center.astype(float) + d * n
        # Whole-vector equality rejects mixtures of the two rounding conventions.
        _check(np.array_equal(point, native) or np.array_equal(point, ideal), "off-ray coordinate")
        return d


def read_qualified(folder):
    """Open only the self-contained raster files. Reject plain native-window output."""
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    _check(m.get("product") == "qualified-window" and m.get("schema") == 1
           and m.get("accepted_status") == [4], "product or accepted status")
    _check(m["axes"] == ["offset", "raster_row", "raster_column"]
           and m["offsets"] == list(range(-4, 5))
           and m["frame"] == "Global native level-zero XYZ. center + offset * direction in voxel units.",
           "axes, offsets or frame")
    origin = np.asarray(m["origin_zyx"])
    _check(origin.shape == (3,) and origin.dtype.kind in "iu", "origin_zyx")
    state = _tiff(folder / "status.tif", 1)
    layers = _tiff(folder / "layers.tif", 9)
    _check(state.ndim == 2 and state.max() <= 4 and layers.shape == (9, *state.shape)
           and not layers[:, state < 3].any(), "stack or rejected pixels")
    _check(m.get("raster_shape_yx", list(state.shape)) == list(state.shape)
           and m.get("offsets_voxels", m["offsets"]) == m["offsets"], "raster dimensions or offset units")
    with np.load(folder / "rays.npz", allow_pickle=False) as src:
        p, n, valid, limits = (src[k] for k in ("xyz", "direction", "valid", "limits"))
        _check(src["status"].dtype == np.uint8 and np.array_equal(src["status"], state)
               and src["offsets"].dtype == np.float32 and np.array_equal(src["offsets"], m["offsets"]),
               "TIFF and NPZ agreement")
        _check(valid.dtype == bool and np.array_equal(valid, state > 0), "geometric validity")
        for vec in (p, n):
            _check(vec.shape == (*state.shape, 3) and vec.dtype == np.float32
                   and np.isfinite(vec[valid]).all(), "vector field")
        _check(np.all(p[valid] >= 0) and np.allclose(np.linalg.norm(n[valid], axis=-1), 1,
               atol=1e-4, rtol=0), "native centers or unit directions")
        if m["mode"] == "rayguard":
            old = src["original"]
            _check(old.shape == n.shape and old.dtype == np.float32
                   and np.allclose(np.linalg.norm(old[valid], axis=-1), 1, rtol=0, atol=1e-4)
                   and np.all(np.linalg.norm(n[valid] - old[valid], axis=-1) <=
                              2 * np.sin(np.deg2rad(5)) + 1e-5), "RayGuard rotation")
        else:
            _check(m["mode"] in ("linear", "bicubic"), "unknown geometry mode")
        endpoint = np.zeros_like(valid)
        _check(m.get("rounded_endpoints", False) is ("endpoint_warning" in src),
               "rounded endpoint metadata")
        if "endpoint_warning" in src:
            endpoint = src["endpoint_warning"]
            _check(endpoint.dtype == bool and endpoint.shape == state.shape,
                   "rounded endpoint raster")
    if "ct_buffer_shape_zyx" in m:
        extent = np.asarray(m["ct_buffer_shape_zyx"])
        _check(extent.shape == (3,) and extent.dtype.kind in "iu" and np.all(extent > 0), "buffer size")
        measured = state >= 2
        # A straight ray is contained in a rectangular box if both endpoints are.
        for d in (-4, 4):
            pos = (p[measured] + d*n[measured])[:, ::-1] - origin
            _check(np.all((pos >= 0) & (pos <= extent - 1)), "ray outside declared crop")
    full = state >= 3
    clear = state == 4
    _check(limits.shape == (*state.shape, 2)
           and limits.dtype in (np.float32, np.float64) and not np.isnan(limits[full]).any()
           and np.array_equal((limits[full].min(-1) > 4) & ~endpoint[full], clear[full]),
           "local limits vs status 3/4")
    if m.get("rounded_endpoints"):
        _check(type(m.get("rounded_vetoes")) is int and
               m["rounded_vetoes"] == int(((limits[full].min(-1) > 4) & endpoint[full]).sum()),
               "rounded veto count")
    else:
        _check("rounded_vetoes" not in m, "unexpected rounded veto count")
    area = _max_area(clear)
    rect = m["window_yxhw"]
    path = folder / "window.tif"
    if rect is None:
        _check(area == 0 and not path.exists(), "missing or unexpected rectangle")
    else:
        _check(len(rect) == 4 and all(type(k) is int for k in rect), "rectangle dimensions")
        y, x, h, w = rect
        _check(0 <= y < y+h <= state.shape[0] and 0 <= x < x+w <= state.shape[1]
               and h*w == area and clear[y:y+h, x:x+w].all(), "not a largest qualified rectangle")
        _check(np.array_equal(_tiff(path, 9), layers[:, y:y+h, x:x+w]), "window pixels")
        rect = tuple(rect)
    if "results" in m:
        counts = dict(mode=m["mode"], geometry=int(valid.sum()), available=int((state >= 2).sum()),
                      complete=int(full.sum()), warning=int((state == 3).sum()), qualified=int(clear.sum()),
                      verified_display_samples=int(full.sum()) * 9, window_hw=list(rect[2:]) if rect else None)
        _check(all(m["results"].get(k) == v for k, v in counts.items()), "manifest summary")
    return Qualified(layers, state, p, n, origin, rect)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    q = read_qualified(parser.parse_args().folder)
    print(json.dumps(dict(warning=int((q.status == 3).sum()), qualified=int((q.status == 4).sum()),
                          window_hw=q.window_yxhw[2:] if q.window_yxhw else None)))
