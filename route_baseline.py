"""Offline, scan-routed comparison against a saved single-row union profile bundle.

Routing was picked after seeing these acquisitions. Replaying already selected
traces tests output agreement, not generalization or missing-mask accuracy.
Run from the repo or pass --repo when the script resides elsewhere.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import zarr


def offline_reader(key, cache):
    from trace_core import Reader, SCANS

    class Meter(Reader):
        def _get(self, url, span=None, optional=False):
            data = super()._get(url, span, optional)
            item = (url, span)
            n = len(data) if data is not None else 0
            self.loads.update(attempts=1, bytes=n, missing=int(data is None))
            if item not in self.seen:
                self.seen.add(item)
                self.cost.update(objects_or_ranges=1, ranges=int(span is not None),
                                 metadata=int(span is None), missing=int(data is None),
                                 bytes=n, requested_range_bytes=(span[1]-span[0]) if span else 0)
            return data

        def __init__(self):
            self.cost, self.loads, self.seen = Counter(), Counter(), set()
            super().__init__(SCANS[key], cache, offline=True)
            read = self.read
            reuse = lru_cache(maxsize=256)(read)
            self.read = lambda raw, y, x, a, b: (reuse if b-a == 4 else read)(raw, y, x, a, b)

    if not (cache / SCANS[key].volume).is_dir():
        raise FileNotFoundError("Missing volume cache")
    return Meter()


def surface_cost(cache, trace, width):
    """Unique source body sizes for the metadata, header and three XYZ rows."""
    url = trace["url"].rsplit("/", 1)[0] + "/meta.json"
    key = hashlib.sha256(json.dumps([url, None, None]).encode()).hexdigest()
    item = cache / "surfaces" / trace["segment"] / (key + ".bin")
    meta = item.read_bytes()[32:].split(b"\n", 1)[1]
    spans = 512 + width * 24 * 3
    return Counter(objects_or_ranges=5, metadata=1, ranges=4, missing=0,
                   requested_range_bytes=spans, bytes=len(meta) + spans)


def route_group(reader, ref, key, band, span, y, x, preview):
    """L5 default for 791, native guarded replacement for 324. No union reads."""
    from trace_core import flanks, guarded, N
    from repair import decide

    current = reader.read(False, y, x, *span)
    if key == "791":
        mask = ref.project(preview, y*N, x*N, N, N)
        missing = ~np.any(current[:, mask], axis=1)
        if not mask.any() or not missing.any():
            return current
        raw = reader.read(True, y, x, *span)
        return ref.recover(current, raw, ref.SCANS[key], mask)[0]
    ctrl = flanks(reader, y, x, band)
    if not decide(reader.scan, ctrl)[0] or current.any(axis=(1, 2)).all():
        return current
    return guarded(reader, y, x, band, ctrl, current, reader.read(True, y, x, *span))[0]


def gather(reader, ref, key, band, span, flat):
    """Retain order, including repeated points. Read each requested XY column once."""
    from trace_core import N
    from trace_sample import tiles
    from overlay_compare import previews

    if not ((flat >= 0).all() and (flat < reader.scan.shape).all() and
            ((flat[:, 1:]//N + 1)*N <= reader.scan.shape[1:]).all() and
            (span[0] <= flat[:, 0]).all() and (flat[:, 0] < span[1]).all()):
        raise ValueError("Expected complete interior columns within the midpoint slab")
    preview = None
    if key == "791":
        preview = ref.interior(*previews(reader, band), ref.SCANS[key], wide=False)
    labels = (flat[:, 1]//N)*1024 + flat[:, 2]//N
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(labels[order]))+1)
    values = np.empty(len(flat), "u1")
    active = np.empty(len(flat), bool)
    for ids in groups:
        y, x = map(int, flat[ids[0], 1:]//N)
        field = route_group(reader, ref, key, band, span, y, x, preview)
        z, j, i = (flat[ids] - [span[0], y*N, x*N]).T
        values[ids] = field[z, j, i]
        active[ids] = tiles(field)[z, j//8, i//8]
    return values, active, len(groups)


def compare(group, xyz, normal, pts, values, active):
    from trace_core import DIRECTIONS
    from trace_sample import metrics

    if not (np.array_equal(xyz, group["xyz"][:]) and np.array_equal(normal, group["normal_xyz"][:])):
        raise ValueError("Saved native geometry differs")
    results = {}
    for d, name in enumerate(DIRECTIONS):
        g = group[name]
        if not np.array_equal(pts[d], g["nearest_zyx"][:]):
            raise ValueError("Rounded coordinates differ")
        v, t = values[d], active[d]
        entry = metrics({"routed": v}, {"routed": t}, pts[d], False,
                        np.ones(xyz.shape[:2], bool))["methods"]["routed"]
        mismatch = v != g["ct"][:]
        validity = t != g["tile_valid"][:]
        full = t.all(0) != g["complete"][:]
        entry.update(slots=v.size, byte_differences=int(mismatch.sum()),
                     tile_differences=int(validity.sum()), complete_differences=int(full.sum()),
                     any_site_difference=int(((mismatch | validity).any(0) | full).sum()))
        results[name] = entry
    return results


def run_scan(ref, key, cache, bundle):
    from trace_core import ROWS, grid_for
    jobs, sources, results = {}, Counter(), []
    start = time.perf_counter()
    reader = offline_reader(key, cache)
    try:
        for spec in ROWS:
            if spec[0] != key:
                continue
            if not (cache / "surfaces" / spec[1]).is_dir():
                raise FileNotFoundError("Missing surface cache")
            trace, xyz, normal, pts, _ = grid_for(spec, cache, True, 1, None, False)
            sources.update(surface_cost(cache, trace, xyz.shape[1]))
            loc = (tuple(trace["band"]), (trace["z"]-4, trace["stop"]+4))
            jobs.setdefault(loc, []).append((trace["segment"], xyz, normal, pts))
        columns = 0
        for (band, span), traces in jobs.items():
            flat = np.concatenate([p.reshape(-1, 3) for _, _, _, p in traces])
            values, active, count = gather(reader, ref, key, band, span, flat)
            columns += count
            offset = 0
            for sid, xyz, normal, pts in traces:
                size = pts.size // 3
                region = slice(offset, offset + size)
                results.append((sid, xyz, normal, pts, values[region].reshape(pts.shape[:-1]),
                                active[region].reshape(pts.shape[:-1])))
                offset += size
            print("sampled", key, span, count, "columns", flush=True)
        seconds = time.perf_counter() - start
    finally:
        reader.session.close()
    # Load the comparison arrays only after all sampled values and masks are fixed.
    rows = {sid: compare(bundle[sid], *arrays) for sid, *arrays in results}
    return dict(scan=key, method="default" if key == "791" else "guard", columns=columns,
                offline_sampling_seconds=round(seconds, 4), volume_lookups=reader.loads,
                unique_volume=reader.cost, unique_vcps=sources, unique_total=reader.cost+sources,
                rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("bands", "cache", "bundle", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--repo", type=Path, default=Path(__file__).parent)
    cli.add_argument("--scan", choices=["791", "324"])
    args = cli.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from overlay_compare import COMMIT, reference

    ref = reference(args.bands)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        root = zarr.open_group(str(args.bundle.resolve(strict=True)), mode="r")
        if not root.attrs["overlay"].endswith(COMMIT):
            raise ValueError("Different pinned overlay")
        scans = [args.scan] if args.scan else ["791", "324"]
        data = []
        for key in scans:
            report = run_scan(ref, key, args.cache, root)
            print(json.dumps(report), flush=True)
            data.append(report)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(commit=COMMIT, scans=data), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
