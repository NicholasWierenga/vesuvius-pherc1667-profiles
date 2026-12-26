"""Separate fine-scan trials with frozen geometry-only selection from buffered previews."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BANDS = [(10492, 384), (14332, 512), (15740, 128), (18684, 256)]
BOUNDARY_BANDS = [(7036, 256), (12796, 512), (16764, 128)]
QUADRANTS = [(-1,-1),(-1,1),(1,1),(1,-1)]


def choose(dist, shape, turn, boundary=False):
    """No truth, source data, candidate support masks or comparisons enter this selection."""
    h,w=(n//128 for n in shape[1:])
    points=[]
    goals = (0.5,4) if boundary else (6,22)
    for label,goal,shift in (("outer",goals[0],0),("inner",goals[1],2)):
        i,j=QUADRANTS[(turn+shift)%4]
        pool=[]
        for y in range(1,h-1):
            for x in range(1,w-1):
                if (y-h//2)*i<=0 or (x-w//2)*j<=0:
                    continue
                block=dist[4*y:4*y+4,4*x:4*x+4]
                pool.append((abs(float(np.median(block))-goal),y,x))
        _,y,x=min(pool)
        points.append((label,y,x))
    return points


def run(args, ref, turn, a, width):
    from remote import Reader,SCANS
    from overlay_compare import previews, supports, baseline, facts
    from repair import flanks,guarded
    from validate import tiles
    key="324"
    r=Reader(SCANS[key],args.cache,offline=not args.fetch)
    band=(a,a+width)
    d=ref.confidence_distance(*previews(r,band,padding=2))
    points=choose(d,r.scan.shape,turn,getattr(args,"boundary",False))
    masks=supports(ref,r,key,band)
    details=[]
    for label,y,x in points:
        raw=r.read(True,y,x,*band)
        blank=np.zeros(raw.shape,"u1")
        ctrl=flanks(r,y,x,band)
        ours,_=guarded(r,y,x,band,ctrl,blank,raw)
        pred=baseline(ref,key,masks,y,x,blank,raw)
        pred["window"]=r.scan.window(raw)
        pred["guard"]=ours
        pred["switch"]=ours  # Entire experiment on fine grid
        for suffix in ("","_buffer"):
            pred["union"+suffix]=np.maximum(ours,pred["default"+suffix])
        # All predictions in this column fixed before opening the target.
        truth=r.read(False,y,x,*band)
        active=tiles(truth)
        stats={name:facts(data,truth,active) for name,data in pred.items()}
        z=(np.arange(16,width,32)[:,None]+np.arange(-4,5)).ravel()
        def complete(mask):
            return mask[z].reshape(-1,9,16,16).all(1)
        true_full=complete(active)
        for name,data in pred.items():
            rec=complete(tiles(data))
            both=(rec & true_full).repeat(8,1).repeat(8,2)
            exact=(data[z]==truth[z]).reshape(-1,9,128,128).all(1)
            stats[name].update(profile_exact=int((exact&both).sum()),
                               profile_false_complete=int((rec&~true_full).sum())*64,
                               profile_complete=int(rec.sum())*64)
        clearance=float(np.median(d[4*y:4*y+4,4*x:4*x+4]))
        details.append(dict(role=label,buffered_median_cells=clearance,voxels=truth.size,
                            positives=int(np.count_nonzero(truth)),empty_tiles=int((~active).sum()),
                            profile_targets=int(true_full.sum())*64,profile_sites=true_full.size*64,
                            methods=stats))
        print(a,label,"median",clearance,"correct/incorrect",{
            k:[v["exact"],v["incorrect"]] for k,v in stats.items()},flush=True)
        del pred,data,raw,ours,blank,truth
    r.session.close()
    return dict(scan=key,start=a,width=width,details=details,http=r.stats)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo",type=Path,default=Path(__file__).parent)
    cli.add_argument("--cache",type=Path,required=True)
    cli.add_argument("--bands",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--fetch",action="store_true",help="Allow filling a new private cache")
    cli.add_argument("--boundary",action="store_true",help="Separate three-slab boundary stress test")
    args=cli.parse_args()
    sys.path.insert(0,str(args.repo.resolve()))
    from overlay_compare import reference, COMMIT
    ref=reference(args.bands)
    cases=BOUNDARY_BANDS if args.boundary else BANDS
    rows=[run(args,ref,i,a,w) for i,(a,w) in enumerate(cases)]
    args.out.write_text(json.dumps(dict(commit=COMMIT,blocks=rows),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
