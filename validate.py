"""Hide intact slabs, run matched comparisons and export aggregate counts only."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from remote import SCANS, Reader
from repair import apply, decide, flanks

WIDTHS = {"791": [384]*4, "324": [512, 384, 128, 256]}


def tiles(data):
    return data.reshape(-1, 16, 8, 16, 8).any(axis=(2, 4))


def expand(t):
    return np.repeat(np.repeat(t, 8, axis=0), 8, axis=1)


def columns(reader, start):
    """Use only the last intact plane. Select an edge by a fixed binary search."""
    c = reader.scan.shape[1]//256
    far = reader.scan.shape[2]//128 - 1
    lo, hi = c, far
    probes = []
    while lo <= hi:
        x = (lo+hi)//2
        ratio = (reader.read(False, c, x, start-1, start) != 0).mean()
        probes.append((abs(ratio-.5), x))
        if ratio < .5:
            hi = x-1
        else:
            lo = x+1
    mid = c+c//3
    edge = min((d, x) for d, x in probes if x not in (c, mid, far))[1]
    return [(c, x) for x in (c, mid, edge, far)]


def predict(scan, controls, donor):
    """Does not receive target data. All methods see the same two-sided controls."""
    valid, reports = decide(scan, controls)
    converted = scan.window(donor)
    result, src = apply(scan, valid, np.zeros_like(converted), donor)
    prev, post = [expand(tiles(m).any(0)) for m, _ in controls]
    methods = {"blank": np.zeros_like(result), "native": donor,
               "high_byte": (donor >> 8).astype("u1"), "window": converted,
               "carry": converted*prev, "intersection": converted*(prev & post),
               "repair": result}
    # A clipped local affine, with exactly the conservative mask our method gets.
    local = np.zeros_like(result)
    if valid:
        m, u = [np.concatenate(pair).ravel() for pair in zip(*controls)]
        use = (m > 0) & (m < 255)
        slope, offset = np.polyfit(u[use], m[use], 1)
        local = np.clip(np.rint(donor*slope+offset), 0, 255).astype("u1")
        local[src != 2] = 0
    methods["local_fit"] = local
    return methods, src, reports


def score(data, target, src, controls):
    """All intensity errors in 8-bit units. Treat abstentions as zero in full metrics."""
    positive = target > 0
    real_gate = target >= 64
    gate = data >= (16384 if data.dtype == np.uint16 else 64)
    active = data > 0
    t, d = tiles(target), tiles(data)
    selected = src == 2
    converted = data.astype("f8")/257 if data.dtype == np.uint16 else data
    err = np.abs(converted.astype("f8") - target)
    jump = 0
    for i, ref in ((0, controls[0][0][-1]), (-1, controls[1][0][0])):
        base = ref.astype("f8")
        jump += np.abs(np.abs(converted[i]-base)-np.abs(target[i]-base)).sum()
    return Counter(
        voxels=target.size, positives=int(positive.sum()), predicted=int(active.sum()),
        true_positive=int((active & positive).sum()), true_tiles=int(t.sum()),
        false_tiles=int((d & ~t).sum()), retained_tiles=int((t & d).sum()),
        tiles=t.size, gate_errors=int((real_gate != gate).sum()),
        supported_gate_errors=int(((real_gate != gate) & selected).sum()),
        supported=int(selected.sum()), supported_positive=int((selected & positive).sum()),
        supported_errors=int(((err != 0) & selected).sum()),
        supported_abs=float(err[selected & positive].sum()), positive_abs=float(err[positive].sum()),
        abs=float(err.sum()), seam_abs=float(jump), seam_n=2*target[0].size)


def evaluate(spec):
    key, start, width, cache, offline = spec
    scan = SCANS[key]
    band = start, start+width
    assert all(band[1]+4 <= a or start-4 >= b for a, b in scan.gaps)
    reader = Reader(scan, cache, offline)
    scores = {}
    separation = []
    accepted = 0
    for y, x in columns(reader, start):
        controls = flanks(reader, y, x, band)
        donor = reader.read(True, y, x, *band)
        methods, src, reports = predict(scan, controls, donor)
        if all(r["accepted"] for r in reports):
            accepted += 1
            separation.extend(min(r["negative_mismatch_rates"].values()) for r in reports)
        # No target bytes in the preceding requests, even for a shared chunk key.
        truth = reader.read(False, y, x, *band)
        for name, out in methods.items():
            scores.setdefault(name, Counter()).update(score(out, truth, src, controls))
        del methods, donor, truth, src, out
    print("Scored", key, start, width, "accepted columns", accepted,
          "supported errors", scores["repair"]["supported_errors"], flush=True)
    return dict(scan=key, start=start, width=width, accepted=accepted,
                min_negative=min(separation, default=None), methods=scores, http=reader.stats)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, default=Path(__file__).with_name("holdout.json"))
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    jobs = [(k, a, w, args.cache, args.offline) for k in WIDTHS
            for a, w in zip(plan[k], WIDTHS[k], strict=True)]
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(evaluate, jobs))
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
