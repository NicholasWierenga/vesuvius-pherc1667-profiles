"""Compare published overlay settings, the native guard, and their union on trace sites."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from trace_core import ROWS, Readers, grid_for, DIRECTIONS
from trace_sample import sample_grid, metrics
from overlay_compare import reference, COMMIT


def measure(trace, pts, selected, values, active, control):
    results = {}
    for d, direction in enumerate(DIRECTIONS):
        v = {k: a[d] for k, a in values.items()}
        q = {k: a[d] for k, a in active.items()}
        for label, keep in [("all", np.ones((1, len(selected)), bool)), ("dense", selected[None])]:
            results[direction+"_"+label] = metrics(v, q, pts[d], control, keep)
    print(trace["segment"], trace["z"], "control" if control else "gap",
          [results["axial_all"]["methods"][k]["complete"] for k in
           ("masked","default","wide","guard","union")], flush=True)
    return dict(segment=trace["segment"], scan=trace["scan"], z=trace["z"],
                control=control, results=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bands", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--workers", type=int, choices=(1,2,3,4), default=3)
    args = cli.parse_args()
    ref = reference(args.bands)
    readers = Readers(args.cache, args.offline)
    results = []
    seen = set()
    duplicates = 0
    try:
        with ThreadPoolExecutor(args.workers) as executor:
            for spec in ROWS:
                trace, _, _, pts, subset = grid_for(spec, args.cache, args.offline, 1, None, args.controls)
                for p in pts[0,4,0]:
                    key = (trace["scan"], *p)
                    duplicates += int(key in seen)
                    seen.add(key)
                v, t, _ = sample_grid(readers, ref, executor, trace, pts, args.controls)
                results.append(measure(trace, pts, subset, v, t, args.controls))
        readers.versions()
    finally:
        readers.close()
    args.out.write_text(json.dumps(dict(commit=COMMIT, duplicate_centers=duplicates, rows=results),
                                    indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
