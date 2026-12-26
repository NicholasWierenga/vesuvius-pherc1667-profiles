"""Paired replay of real native requests. Reads existing data privately, no HTTP."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import zarr

from trace_core import ROWS, DIRECTIONS, grid_for
from overlay_compare import reference, COMMIT
from quick_profiles import Metered, sample_first
from route_baseline import surface_cost


def replay(mode, cache, specs, ref, executor, bundle):
    readers = Metered(cache,True)
    per_segment = []
    start = time.perf_counter()
    try:
        for trace, pts in specs:
            v, t, src, checked, stats = sample_first(readers,ref,executor,trace,pts,mode)
            saved = bundle[trace["segment"]]
            arms = {}
            for d, name in enumerate(DIRECTIONS):
                g = saved[name]
                if not np.array_equal(pts[d],g["nearest_zyx"][:]):
                    raise ValueError("Native sample addresses differ")
                vc, vt, vs = g["ct"][:],g["tile_valid"][:],g["provenance"][:]
                full = t[d].all(0)
                diff = src[d]!=vs
                skipped = (mode == "first") & diff & (src[d]==3) & (vs==4) & (checked[d]==0)
                arms[name] = dict(complete=int(full.sum()), slots=vc.size,
                        changed_bytes=int((v[d]!=vc).sum()), changed_valid=int((t[d]!=vt).sum()),
                        changed_profiles=int((full!=vt.all(0)).sum()),
                        source_changes=int(diff.sum()), untested_joint=int(skipped.sum()))
                if mode in ("first","full") and (np.any(diff & ~skipped)
                        or np.any(v[d]!=vc) or np.any(t[d]!=vt)):
                    raise ValueError(f"{mode} failed at {trace['segment']} {name}")
            per_segment.append(dict(segment=trace["segment"],scan=trace["scan"],**stats,arms=arms))
        readers.versions()
    finally:
        readers.close()
    elapsed = time.perf_counter()-start
    print(mode, readers.ledger.counts(),round(elapsed,2),flush=True)
    return dict(mode=mode,seconds=round(elapsed,4),ct=readers.ledger.counts(),segments=per_segment)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","bands","bundle","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--workers",type=int,choices=(1,2,3,4),default=1)
    args = cli.parse_args()
    ref = reference(args.bands)
    source = Counter()
    specs = []
    for spec in ROWS:
        trace, xyz, _, pts, _ = grid_for(spec,args.cache,True,1,None,False)
        specs.append((trace,pts))
        source.update(surface_cost(args.cache,trace,xyz.shape[1]))
    with zarr.config.set({"array.read_missing_chunks":False,"async.concurrency":2}):
        root = zarr.open_group(str(args.bundle),mode="r")
        with ThreadPoolExecutor(args.workers) as executor:
            rows = [replay(mode,args.cache,specs,ref,executor,root) for mode in
                    ("default","wide","five","adaptive","first","route","full","window")]
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(dict(pin=COMMIT,shared_vcps=source,workers=args.workers,rows=rows),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
