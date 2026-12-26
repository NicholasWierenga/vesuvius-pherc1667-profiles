"""Evaluate frozen alternatives on the separately reserved full-column panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fast_support import decisions, sample_column
from overlay_compare import previews, reference, facts, COMMIT
from remote import Reader, SCANS
from validate import tiles


def score(data, truth, ref_tiles, middle):
    # Match v1: one nine-slice window per complete 32-slice interval.
    result = facts(data, truth, ref_tiles)

    def full(tile):
        return tile[middle].reshape(-1,9,16,16).all(1)
    actual = full(tiles(data))
    target = full(ref_tiles)
    both = (target & actual).repeat(8,1).repeat(8,2)
    same = (data[middle]==truth[middle]).reshape(-1,9,128,128).all(1)
    result.update(profile_exact=int(np.count_nonzero(same & both)),
                  false_profile=int(np.count_nonzero(actual & ~target))*64,
                  missed_profile=int(np.count_nonzero(target & ~actual))*64)
    return result


def case(reader, ref, job, choose):
    key, a, width = job["scan"],job["start"],job["width"]
    b = a+width
    band = a,b
    outside = previews(reader,band,padding=2)
    columns = choose(job, outside, reader.read)
    options = decisions(ref,key,previews(reader,band))
    options.update({k+"_buffer": v for k,v in decisions(ref,key,outside).items()})
    middle = (np.arange(16,width,32)[:,None]+np.arange(-4,5)).ravel()
    requested = np.stack(np.indices((width,16,16)),axis=-1).reshape(-1,3)*[1,8,8]
    results = []
    for role, y, x in columns:
        y,x = int(y),int(x)
        raw = reader.read(True,y,x,a,b)
        blank = np.zeros(raw.shape,"u1")
        projected = {k: ref.project(mask,y*128,x*128,128,128) for k,mask in options.items()}
        pred = {k:ref.recover(blank,raw,ref.SCANS[key],m)[0] for k,m in projected.items()}
        pred["window"] = reader.scan.window(raw)
        old, _, _ = sample_column(reader,ref,key,band,band,y,x,projected["default"],requested,"full",True)
        pred["first"], _, _ = sample_column(reader,ref,key,band,band,y,x,projected["default"],requested,"first",True)
        if not np.array_equal(old,pred["first"]):
            raise RuntimeError("Full and short circuit differ")
        pred["guard"], _, _ = sample_column(reader,ref,key,band,band,y,x,projected["default"],requested,"route",True)
        if key != "324":
            raise ValueError("Panel designed for the 3.24 scan only")
        for k in ("default","five","adaptive","default_buffer","five_buffer","adaptive_buffer"):
            pred["guard_"+k] = np.maximum(pred["guard"],pred[k])
        if not np.array_equal(pred["first"],pred["guard_default"]):
            raise RuntimeError("Union mismatch")
        # Hidden target is not read until all predictions are materialized.
        truth = reader.read(False,y,x,a,b)
        active = tiles(truth)
        target = active[middle].reshape(-1,9,16,16).all(1)
        scores = {k:score(d,truth,active,middle) for k,d in pred.items()}
        results.append(dict(role=role, voxels=truth.size, positives=int(np.count_nonzero(truth)),
                            empty_tiles=int((~active).sum()), profile_targets=int(target.sum())*64,
                            methods=scores))
        print("Completed", role, flush=True)
    return dict(scan=key, start=a, width=width, columns=results)


def main():
    import panel
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","bands","out","plan"):
        cli.add_argument("--"+k, required=True, type=Path)
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    jobs = panel.load_panel(args.plan,args.sha256)
    ref = reference(args.bands)
    r = Reader(SCANS["324"],args.cache,offline=args.offline)
    rows = [case(r,ref,job,panel.select) for job in jobs]
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(dict(pin=COMMIT, plan=args.sha256, rows=rows, http=r.stats),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
