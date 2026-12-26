"""Sample two families of nine native voxels at each ordered surface vertex."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import local

import numpy as np

from live import ROWS, select
from overlay_compare import supports
from remote import N, Reader, SCANS
from repair import flanks, guarded
from surfaces import surface_row
from validate import tiles

CONTROL = {("791", 0): (3710, 4094), ("324", 1): (3324, 3708),
           ("324", 2): (9596, 9724)}
OFFSET = np.arange(-4, 5, dtype="i4")
DIRECTIONS = ("axial", "normal")
METHODS = ("masked", "original", "window", "default", "wide", "guard", "union")
BUFFERED = ("default_buffer", "wide_buffer")


def geometry(grid, columns):
    """One row of halo on each side. Central differences, one-sided at trace endpoints."""
    if grid.ndim != 3 or grid.shape[0] < 3 or grid.shape[1] < 2 or grid.shape[2] != 3:
        raise ValueError("Insufficient XYZ rows or columns for tangents")
    du = np.gradient(grid[1:-1], axis=1)
    dv = (grid[2:]-grid[:-2])/2
    normal = np.cross(du, dv)
    length = np.linalg.norm(normal, axis=-1)
    valid = np.isfinite(length) & (length > 1e-8)
    normal = np.divide(normal, length[..., None], where=valid[..., None],
                       out=np.zeros_like(normal))
    xyz = grid[1:-1, columns].copy()
    normal = normal[:, columns]
    valid = valid[:, columns]
    shift = OFFSET[:, None, None, None]
    positions = []
    for vector in (np.array([0., 0., 1.]), normal):
        native = np.floor(xyz + shift*vector + .5).astype("i4")
        positions.append(native[..., ::-1])
    positions[1][:, ~valid] = -1
    return xyz, normal, np.stack(positions)


def grid_for(spec, cache, offline, rows, columns, control):
    key, segment, index, first, _ = spec
    s = SCANS[key]
    a, b = CONTROL[key, index] if control else s.gaps[index]
    mid = (max(a, first)+b)//2
    start, stop = mid-rows//2, mid+rows//2+1
    if rows < 1 or not rows % 2 or start-4 < a or stop+4 > b or start-1 < first:
        raise ValueError("Choose an odd row count leaving a four-slice margin in the gap")
    trace = {}
    blocks = []
    for z in range(start-1, stop+1):
        version = trace.get("etag")
        blocks.append(surface_row(segment, s.volume, z, cache, offline=offline, audit=trace))
        if version is not None and version != trace["etag"]:
            raise ValueError("VCPS version changed between trace rows")
    grid = np.stack(blocks)
    c0, c1 = columns or (0, grid.shape[1])
    if not 0 <= c0 < c1 <= grid.shape[1]:
        raise ValueError("Invalid half-open range of native VCPS columns")
    trace.update(scan=key, band=[a,b], z=start, stop=stop, midpoint=mid,
                 columns=[c0,c1], pitch_um=s.um, masked=s.url(False), original=s.url(True))
    xyz, normal, pts = geometry(grid, slice(c0, c1))
    subset, _ = select(grid[1+rows//2], s.shape)
    yx = pts[0, 4, rows//2, :, 1:]//N
    selected = np.array([tuple(p) in subset for p in yx])
    return trace, xyz, normal, pts, selected


class Readers:
    """One session per thread with bounded reuse of nearby control planes."""
    def __init__(self, cache, offline):
        self.cache, self.offline = cache, offline
        self.local = local()
        self.created = []

    def get(self, key):
        if not hasattr(self.local, "sessions"):
            self.local.sessions = {}
        if key not in self.local.sessions:
            r = Reader(SCANS[key], self.cache, self.offline)
            original = r.read
            flank = lru_cache(maxsize=256)(original)
            r.read = lambda raw,y,x,p,q: (flank if q-p == 4 else original)(raw,y,x,p,q)
            self.created.append(r)
            self.local.sessions[key] = r
        return self.local.sessions[key]

    def versions(self):
        merged = {}
        for reader in self.created:
            for url, etag in reader.versions.items():
                if merged.setdefault(url, etag) != etag:
                    raise ValueError(f"Conflicting source versions across workers: {url}")
        return merged

    def close(self):
        for r in self.created:
            r.session.close()
