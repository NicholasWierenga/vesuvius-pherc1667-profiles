"""Prespecified second test of margin columns and simpler support rules."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from remote import SCANS, Reader
from repair import decide, flanks, guarded
from validate import WIDTHS, columns, expand, tiles
from halo import adjacent, guard, neighborhood

STARTS = {"791": [1790, 4862, 5886, 8446], "324": [5372, 8700, 12412, 17916]}


def locations(reader, a, turn):
    h, w = (s//128 for s in reader.scan.shape[1:])
    c = w//2
    points = []
    for i, y in enumerate([h//5, h//3, 2*h//3, 4*h//5]):
        direction = 1 if (i+turn) % 2 else -1
        lo, hi = 2, (w-1-c if direction > 0 else c)
        probes = []
        while lo <= hi:
            d = (lo+hi)//2
            x = c+direction*d
            support = (reader.read(False, y, x, a-1, a) > 0).mean()
            probes.append((abs(support-.5), x))
            if support < .5:
                hi = d-1
            else:
                lo = d+1
        edge = min(probes, key=lambda p: p[0])[1]
        points.extend([("edge", y, edge), ("near", y, edge-direction)])
        if i in (1, 2):
            points.append(("middle", y, c))
    assert len(set((y, x) for _, y, x in points)) == 10
    return points


def erosion(active):
    """Retain sites farther than eight tiles from any known bad site in this column."""
    bad = np.argwhere(~active)
    out = active.copy()
    for i, j in bad:
        out[max(i-8, 0):i+9, max(j-8, 0):j+9] = False
    return out


def partial_sites(controls, calibrated):
    eligible = np.ones((16, 16), dtype=bool)
    for (m, _), d in zip(controls, calibrated):
        eligible &= tiles(m).all(0) & ~tiles(m != d).any(0)
    keep = erosion(eligible)
    if keep.any():
        mask = expand(keep)
        for m, _ in controls:
            if np.min((m[:, mask] > 0).mean(1)) < .70:
                return np.zeros_like(keep)
            for axis in (0, 1, 2):
                for step in (1, 2):
                    first = [slice(None)]*3
                    second = first.copy()
                    first[axis], second[axis] = slice(step, None), slice(None, -step)
                    first, second = tuple(first), tuple(second)
                    region = np.broadcast_to(mask, m.shape)
                    ok = region[first] & region[second]
                    if not ok.any() or np.mean(m[first][ok] != m[second][ok]) < .2:
                        return np.zeros_like(keep)
    return keep


def predict(scan, controls, raw):
    """Masks are per XY tile, per Z plane or scalar. No target is available here."""
    data = scan.window(raw)
    pairs = [scan.window(u) for _, u in controls]
    prev, post = [tiles(m).any(0) for m, _ in controls]
    every = np.logical_and.reduce([tiles(m).all(0) for m, _ in controls])
    equal = all(np.array_equal(m, d) for (m, _), d in zip(controls, pairs))
    valid, _ = decide(scan, controls)
    strict = valid & ((data > 0).mean((1, 2)) >= .7)
    part = strict[:, None, None]
    if not valid:
        keep = partial_sites(controls, pairs)
        if keep.any():
            fraction = (data > 0).reshape(-1, 16, 8, 16, 8).mean(axis=(2, 4))
            part = keep & (fraction >= .70)
    return data, {"window": True, "carry": prev, "intersection": prev & post,
                  "all_tiles": bool(every.all()), "equality": equal, "erosion8": erosion(every),
                  "strict": strict[:, None, None], "partial": part}


def compare(window, raw, masks, truth):
    """Summarize per-tile counts before masking. Avoid constructing full alternative CTs."""
    def per_tile(data):
        return data.reshape(-1, 16, 8, 16, 8).sum(axis=(2, 4), dtype="i8")

    positive = truth > 0
    predicted = window > 0
    active = tiles(positive)
    present = tiles(predicted)
    threshold = truth >= 64
    terms = dict(
        true_positive=per_tile(positive & predicted), predicted=per_tile(predicted),
        exact_nonzero=per_tile(positive & (window == truth)),
        errors=per_tile(window != truth), false_tiles=present & ~active, hit_tiles=present & active,
        selected_gate_errors=per_tile((window >= 64) != threshold),
        gate_positive=per_tile(threshold))
    totals = Counter(voxels=truth.size, positives=int(positive.sum()), tiles=active.size,
                     valid_tiles=int(active.sum()), gate_positive=int(threshold.sum()),
                     native_false_tiles=int((tiles(raw) & ~active).sum()),
                     native_gate_errors=int(((raw >= 16384) != threshold).sum()))
    scores = {}
    for name, mask in masks.items():
        allowed = np.broadcast_to(mask, active.shape)
        values = Counter({k: int(v[allowed].sum()) for k, v in terms.items()})
        values.update(supplied=int(allowed.sum())*64,
                      gate_errors=values["selected_gate_errors"]+totals["gate_positive"]-values["gate_positive"])
        scores[name] = values
    return totals, scores


def score_job(job):
    key, turn, a, width, cache, offline, replay = job
    reader = Reader(SCANS[key], cache, offline)
    if replay == "stress":
        pts = [("stress", 13, 24)]
    elif replay == "confirm":
        cy, cx = (n//256 for n in reader.scan.shape[1:])
        dy, dx = (round(c*.53) for c in (cy,cx))
        pts = [("central", cy, cx),
               ("north", cy-dy, cx-dx), ("south", cy+dy, cx+dx),
               ("cross", cy+dy, cx-dx), ("opposite", cy-dy, cx+dx)]
    elif replay == "original":
        pts = [("original", y, x) for y, x in columns(reader, a)]
    else:
        pts = locations(reader, a, turn)
    extra = Counter()
    per_column = []
    counts, methods, by_group = Counter(), {}, {}
    for label, y, x in pts:
        b = a+width
        ctrl = flanks(reader, y, x, (a, b))
        raw = reader.read(True, y, x, a, b)
        win, masks = predict(reader.scan, ctrl, raw)
        if replay != "original":
            active = equal = np.zeros((48, 48), bool)
            if masks["partial"].any():
                before = Counter(reader.stats)
                active, equal = neighborhood(reader, y, x, (a, b), ctrl)
                extra.update(Counter(reader.stats)-before)
            masks["adjacent_active"] = masks["strict"] & adjacent(active)
            masks["adjacent_equal"] = masks["strict"] & adjacent(equal)
            for radius in (1, 8, 16):
                safe = guard(active & equal, radius)
                for rule in ("strict", "partial"):
                    masks[rule+str(radius)] = masks[rule] & safe
            # Check the production implementation against the trial mask.
            out, source = guarded(reader, y, x, (a, b), ctrl, np.zeros_like(win), raw)
            expected = masks["strict16"].repeat(8, axis=1).repeat(8, axis=2)
            if not np.array_equal(source == 2, expected) or not np.array_equal(out, win*expected):
                raise RuntimeError("Guarded production outputs differ from trial mask")
            del out, source, expected
        truth = reader.read(False, y, x, a, b)
        n, scores = compare(win, raw, masks, truth)
        per_column.append(dict(role=label, n=n["positives"], results={
            k: [v["supplied"], v["errors"], v["false_tiles"], v["exact_nonzero"]]
            for k, v in scores.items()}))
        counts.update(n)
        for method, values in scores.items():
            methods.setdefault(method, Counter()).update(values)
        group = by_group.setdefault(label, Counter())
        group.update(columns=1, positives=n["positives"], supplied=scores["strict"]["supplied"],
                     strict_errors=scores["strict"]["errors"], partial_errors=scores["partial"]["errors"],
                     strict_positive=scores["strict"]["true_positive"],
                     partial_positive=scores["partial"]["true_positive"])
        for rule, vals in scores.items():
            if vals["errors"]:
                group[rule+"_bad_columns"] += 1
        del raw, win, masks, truth
    print(key, a, "columns", len(pts), "strict errors", methods["strict"]["errors"],
          "partial errors", methods["partial"]["errors"], "extra correct positives",
          methods["partial"]["exact_nonzero"]-methods["strict"]["exact_nonzero"], flush=True)
    return dict(scan=key, start=a, depth=width, columns=len(pts), counts=counts, methods=methods,
                groups=by_group, http=reader.stats, extra_http=dict(extra), details=per_column)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--original", action="store_true", help="Re-score original trial with extra baselines")
    cli.add_argument("--stress", action="store_true", help="Short post-hoc boundary counterexample")
    cli.add_argument("--confirm", action="store_true", help="Six disjoint slabs for the chosen guard")
    args = cli.parse_args()
    starts = STARTS
    if args.original:
        starts = json.loads(Path(__file__).with_name("holdout.json").read_text(encoding="utf-8-sig"))
    mode = "original" if args.original else "replication"
    jobs = [(key, i, a, width, args.cache, args.offline, mode) for key in WIDTHS
            for i, (a, width) in enumerate(zip(starts[key], WIDTHS[key], strict=True))]
    if args.stress:
        jobs = [("791", 0, 2618, 128, args.cache, args.offline, "stress")]
    if args.confirm:
        jobs = [(key, 0, a, width, args.cache, args.offline, "confirm")
                for key, a, width in [
                    ("791", 7166, 384), ("791", 8958, 384),
                    ("324", 6268, 512), ("324", 16252, 256),
                    ("324", 11644, 128), ("324", 19964, 384)]]
    with ThreadPoolExecutor(2 if args.confirm else 3) as pool:
        rows = list(pool.map(score_job, jobs))
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
