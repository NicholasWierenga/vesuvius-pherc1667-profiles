"""Combine independent RayGuard orientation limits and the native Villa CT consumer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import oracle
from rayguard.guard import check, correct

from native_strip import (geometry, raster_geometry, touched, volumes, reference,
                          Readers, counts, COMMIT, NATIVE)


def unit_directions(n,valid):
    data = n[valid]
    if not np.isfinite(data).all() or not np.allclose(np.linalg.norm(data,axis=-1),1,atol=1e-4,rtol=0):
        raise ValueError("A raster direction is non-finite or not unit length")


def raysets(xyz,scale,offsets,halo=None):
    groups={}
    for mode in ("bicubic","linear"):
        if halo is None:
            _,p,n,valid=raster_geometry(xyz,scale,mode)
        else:
            from halo_probe import padded_raster
            _,p,n,valid=padded_raster(xyz,scale,mode,halo)
        unit_directions(n,valid)
        p=np.where(valid[...,None],p,0)
        n=np.where(valid[...,None],n,0)
        groups[mode]=p,n,valid
    p,n,valid=groups["bicubic"]
    depth=float(np.max(np.abs(offsets)))
    before=check(p,n,valid,depth)[0].copy()
    tuned,_=correct(p.copy(),n.copy(),valid.copy(),depth)
    unit_directions(tuned,valid)
    groups["rayguard"]=p,tuned,valid
    delta=np.linalg.norm(tuned-n,axis=-1)
    peak=float(np.degrees(2*np.arcsin(np.minimum(1,delta/2))).max())
    if not np.isfinite(peak) or peak>10:
        raise RuntimeError("RayGuard exceeded 10-degree bound")
    after=check(p,tuned,valid,depth)[0]
    if np.any(after & ~before):
        raise ValueError("Refusing a correction that adds flagged triangles")
    return groups,dict(max_rotation_deg=peak,changed=int((delta!=0).sum()),
                       previously_passing_now_failed=int(np.count_nonzero(after & ~before)))


def evaluate(folder,cache,ref):
    xyz,source,scale=geometry(folder)
    span=source["z"]-4,source["stop"]+4
    offsets=np.arange(-4,5,dtype="f4")
    sets,angles=raysets(xyz,scale,offsets)
    requested=set()
    for p,n,val in sets.values():
        requested |= touched(p,n,val,offsets)
    readers=Readers(cache,offline=True)
    try:
        reader=readers.get(source["scan"])
        v,m,u,origin,unknown=volumes(reader,ref,source,requested,span)
        if reader.stats["requests"]:
            raise RuntimeError("Unexpected network access")
    finally:
        readers.close()
    results={}
    masks={}
    for name,(p,n,good) in sets.items():
        def sample(vol,fill=0):
            return oracle.reslice(p,n,vol,origin=origin,offsets=offsets,fill=fill)
        absent,_,inside=sample(u,fill=1)
        common=good & inside & (absent==0).all(0)
        if not np.array_equal(good,common):
            raise RuntimeError("Require complete underlying crop across all ray variants")
        flags,limits=check(p,n,good,4,intervals=True)
        clear=common & (limits.min(-1)>4)
        report=dict(geometry=int(good.sum()),orientation_clear=int(clear.sum()),
                    affected_cells=int((flags!=0).sum()),methods={})
        ref_ct=sample(v["window"])[1]
        for method in v:
            bad,_,_=sample(m[method],fill=1)
            complete=common & (bad==0).all(0)
            keep=complete & clear
            ct=sample(v[method])[1]
            if not np.array_equal(ct[:,complete],ref_ct[:,complete]):
                raise RuntimeError("Display disagreement with the calibrated source")
            masks[name,method]=keep
            row=counts(keep)
            row.update(supported=int(complete.sum()),geometric_exclusions=int((complete & ~clear).sum()))
            if name!="bicubic":
                prior=masks["bicubic",method]
                row.update(gained_over_bicubic=int((keep & ~prior).sum()),lost_to_bicubic=int((prior & ~keep).sum()))
            report["methods"][method]=row
        results[name]=report
    print(source["columns"],angles,{k:v["methods"]["union"] for k,v in results.items()},flush=True)
    return dict(segment=source["segment"],columns=source["columns"],cache_misses=unknown,correction=angles,
                results=results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","bands","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--surface",type=Path,action="append",required=True)
    args=cli.parse_args()
    ref=reference(args.bands)
    report=dict(overlay=COMMIT,villa=NATIVE,rayguard="87d7fd9214cfc2f396fa0edd2a9102c53b5ae137",
                rows=[evaluate(folder,args.cache,ref) for folder in args.surface])
    with args.out.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
