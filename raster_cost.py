"""Matched offline CT request costs for actual renderer interpolation corners."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from geometry_consumer import raysets
from native_strip import geometry,reference,counts
from qualified_window import sample_valid
from sparse_raster import materialize
from rayguard.guard import check


def test(folder,cache,ref):
    xyz,source,scale=geometry(folder)
    offsets=np.arange(-4,5,dtype="f4")
    modes,angles=raysets(xyz,scale,offsets)
    results={}
    for mode,(p,n,good) in modes.items():
        clear=check(p,n,good,4,intervals=True)[1].min(-1)>4
        metrics={}
        for policy in ("full","first","route","wide","default"):
            ct,hole,unknown,origin,versions,ledger=materialize(p,n,good,offsets,source,cache,ref,policy)
            known,full,display=sample_valid(p,n,good,ct,hole,unknown,origin,offsets)
            if not np.array_equal(known,good):
                raise RuntimeError("Missing CT corners")
            if policy=="full":
                baseline_mask=full
                baseline_display=display
            changed_mask=int((full!=baseline_mask).sum())
            mismatch=int(((display!=baseline_display).any(0)&full&baseline_mask).sum())
            if mismatch or (policy=="first" and changed_mask):
                raise RuntimeError("Unexpected display or support changes")
            ledger.update(complete=int(full.sum()),qualified=int((full&clear).sum()),
                          changed_support=changed_mask,incorrect_common_display=mismatch)
            metrics[policy]=ledger
            del ct,hole,unknown
        results[mode]=metrics
        print(source["columns"],mode,{k:(v["qualified"],v["payload_bytes"]) for k,v in metrics.items()},flush=True)
    return dict(segment=source["segment"],columns=source["columns"],results=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","bands","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--surface",type=Path,action="append",required=True)
    args=cli.parse_args()
    ref=reference(args.bands)
    data=[test(folder,args.cache,ref) for folder in args.surface]
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
