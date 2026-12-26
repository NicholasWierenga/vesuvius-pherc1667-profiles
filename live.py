"""Real center checks and pre-specified native surface queries. No label data."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from remote import N, Reader, SCANS
from repair import flanks, guarded, patch
from surfaces import surface_row
from validate import tiles

# Each entry contains scan, segment, real gap index, first available Z and
# a separate intact slab (same width and chunk phase) for a deletion control.
ROWS = [
    ("791", s, 0, 0, 3198) for s in (
        "20231210132040", "20240304141531", "20240304144031", "20240304161941")
] + [("324", "20231122192640", 1, 2698, 4220),
     ("324", "20231111135340", 2, 7891, 10108)]


def center(reader, band):
    """Check all blank planes, both live transitions and actual local readback."""
    a, b = band
    c = reader.scan.shape[1]//256
    ct, src, record = patch(reader, c, c, band, a-4, b+4)
    left, right = flanks(reader, c, c, band)
    target = reader.read(False, c, c, a, b)
    source = reader.read(True, c, c, a, b)
    unchanged = int((ct[:4] != left[0]).sum() + (ct[-4:] != right[0]).sum())
    checks = [record["accepted"], src[4:-4].min() == 2, not unchanged,
              np.array_equal(ct[4:-4], reader.scan.window(source)), not target.any()]
    if not all(checks):
        raise RuntimeError(f"Center no longer matches recovery conditions at {a}")
    return dict(start=a, stop=b, blank_planes=int((~target.any(axis=(1, 2))).sum()),
                voxels=target.size, recovered_nonzero=int(np.count_nonzero(ct[4:-4])),
                changed_context=unchanged, flank_voxels=8*N*N,
                min_negative=min(min(r["negative_mismatch_rates"].values())
                                 for r in record["controls"]),
                gate_disagreement=int(((source >= 16384) != (ct[4:-4] >= 64)).sum()))


def select(xyz, shape):
    """Return unique nearest voxels from eight most populated XY chunks."""
    zyx = np.floor(xyz[:, ::-1]+0.5).astype("i8")
    keep = ((zyx >= 0) & (zyx < shape)).all(1)
    vox = np.unique(zyx[keep], axis=0)
    groups = Counter(map(tuple, vox[:, 1:]//N))
    order = sorted(groups, key=lambda t: (-groups[t], t))
    chosen = {k: vox[((vox[:, 1:]//N) == k).all(1)] for k in order[:8]}
    return chosen, dict(points=len(xyz), oob=int((~keep).sum()), distinct=len(vox),
                        chunks=len(order), selected=sum(map(len, chosen.values())))


def query(spec):
    key, segment, index, z0, control_a, real, cache, offline = spec
    scan = SCANS[key]
    a, b = scan.gaps[index]
    band = (a, b) if real else (control_a, control_a+b-a)
    z = (max(band[0], z0)+band[1])//2
    if not band[0]+4 <= z < band[1]-4:
        raise ValueError("Surface does not span profile")
    xyz = surface_row(segment, scan.volume, z, cache, offline=offline)
    groups, inventory = select(xyz, scan.shape)
    counts = Counter()
    reader = Reader(scan, cache, offline)
    for (y, x), points in groups.items():
        y, x = int(y), int(x)
        ctrl = flanks(reader, y, x, band)
        raw = reader.read(True, y, x, z-4, z+5)
        blank = np.zeros_like(raw, dtype="u1")
        if real:
            before = reader.read(False, y, x, z-4, z+5)
            after, src = guarded(reader, y, x, band, ctrl, before, raw)
        else:
            after, src = guarded(reader, y, x, band, ctrl, blank, raw)
            before = reader.read(False, y, x, z-4, z+5)
        iy, ix = (points[:, 1:] % N).T
        profiles = {}
        for name, data in [("masked", before), ("raw", raw), ("window", scan.window(raw)),
                           ("repair", after)]:
            active = tiles(data)[:, iy//8, ix//8]
            sample = data[:, iy, ix]
            counts[name+"_tile"] += int(active[4].sum())
            counts[name+"_profile"] += int(active.all(0).sum())
            counts[name+"_nonzero"] += int((sample[4] > 0).sum())
            counts[name+"_gate"] += int((sample[4] >= (16384 if name == "raw" else 64)).sum())
            profiles[name] = sample
        used = src[:, iy, ix] == 2
        counts["accepted"] += int(used[4].sum())
        counts["accepted_profile"] += int(used.all(0).sum())
        if not real:
            truth = profiles["masked"]
            for name in ["raw", "window", "repair"]:
                val = profiles[name]
                mask = val >= (16384 if name == "raw" else 64)
                err = np.abs(val.astype("f8")/(257 if name == "raw" else 1)-truth)
                counts[name+"_gate_errors"] += int((mask[4] != (truth[4] >= 64)).sum())
                counts[name+"_abs_error"] += float(err.sum())
                counts[name+"_errors_on_accepted"] += int(((err != 0) & used).sum())
    print(key, segment, "real" if real else "control", z, inventory["selected"],
          "accepted", counts["accepted"], flush=True)
    return dict(scan=key, segment=segment, real=real, z=z, **inventory,
                counts=counts, http=reader.stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    records = []
    for key, scan in SCANS.items():
        reader = Reader(scan, args.cache, args.offline)
        rows = [center(reader, band) for band in scan.gaps]
        records.append(dict(scan=key, centers=rows, http=reader.stats))
        print("Checked", len(rows), "complete gaps on", key, flush=True)
    jobs = [(*s, real, args.cache, args.offline) for real in (True, False) for s in ROWS]
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(query, jobs))
    args.out.write_text(json.dumps(dict(bands=records, surfaces=results), indent=2,
                                   allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
