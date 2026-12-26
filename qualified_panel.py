"""Three direction fields, single common coverage mask, no new remote data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import zarr
import oracle

from geometry_consumer import raysets
from native_strip import (NATIVE, COMMIT, counts, touched, reference, volumes,
                          SCANS, Readers)
from native_panel import windows128
from rayguard.guard import check
from surfaces import surface_row
from trace_core import CONTROL

SEGMENT="20231122192640"
SCAN=SCANS["324"]
DEPTH=4
OFFS=np.arange(-DEPTH,DEPTH+1,dtype="f4")


def load_exclusion(bundles):
    points=[]
    versions=set()
    for bundle,cols in zip(bundles,([0,192],[6178,6370]),strict=True):
        with zarr.config.set({"array.read_missing_chunks":False}):
            group=zarr.open_group(str(bundle/"profiles.zarr"),mode="r")[SEGMENT]
            if group.attrs["columns"]!=cols or group.attrs["z"]!=2751 or group.attrs["stop"]!=2760:
                raise RuntimeError("Unexpected illustration")
            versions.add(group.attrs["etag"])
            points.append(group["xyz"][:].reshape(-1,3)[:,:2])
    if len(versions)!=1:
        raise RuntimeError("Different source VCPS revisions")
    return cKDTree(np.vstack(points)*SCAN.um/1000),versions.pop()


def strip(cache,z,version):
    meta=[{} for _ in range(3)]
    grid=np.stack([surface_row(SEGMENT,SCAN.volume,i,cache,offline=True,audit=m)
                   for i,m in zip(range(z-1,z+2),meta,strict=True)])
    if grid.shape!=(3,7686,3) or any(m["etag"]!=version for m in meta):
        raise RuntimeError("Unexpected source segment dimensions or version")
    scale=[1/float(np.median(np.linalg.norm(np.diff(grid,axis=a),axis=-1))) for a in (1,0)]
    return grid.astype("f4"),scale


def apply(cache,z,ref,tree,version):
    xyz,scale=strip(cache,z,version)
    control=(z==3516)
    source=dict(scan="324",segment=SEGMENT,band=CONTROL["324",1] if control else SCAN.gaps[1])
    rays,angles=raysets(xyz,scale,OFFS)
    valid=np.logical_and.reduce([ok for _,_,ok in rays.values()])
    distant=valid.copy()
    clear={}
    for k,(p,n,ok) in rays.items():
        if not control and k!="rayguard":
            far=np.zeros_like(ok)
            dist=tree.query(p[ok,:2].astype(float)*SCAN.um/1000,workers=1)[0]
            far[ok]=dist>.5
            distant &= far
        flags,limits=check(p,n,ok,DEPTH,intervals=True)
        clear[k]=ok & (limits.min(-1)>DEPTH)
    readers=Readers(cache,True)
    common=valid.copy()
    stored=valid.copy()
    methods=["default","wide","guard","union","window"]+(["target"] if control else [])
    complete={k:{m:np.zeros_like(valid) for m in methods} for k in rays}
    incorrect={k:{m:np.zeros_like(valid) for m in methods} for k in rays}
    try:
        reader=readers.get("324")
        for x in range(0,valid.shape[1],640):
            sl=np.s_[:,x:x+640]
            need=set()
            for p,n,ok in rays.values():
                need |= touched(p[sl],n[sl],ok[sl],OFFS)
            v,m,u,origin,missed=volumes(reader,ref,source,need,(z-4,z+5),control)
            for mode,(p,n,ok) in rays.items():
                def read(a,fill=0):
                    return oracle.reslice(p[sl],n[sl],a,origin=origin,offsets=OFFS,fill=fill)
                absent,_,bounds=read(u,1)
                common[sl] &= bounds & (absent==0).all(0)
                stored[sl] &= bounds
                expected=read(v["target" if control else "window"])[1]
                for method in methods:
                    weight=read(m[method],1)[0]
                    accepted=ok[sl] & bounds & (weight==0).all(0)
                    complete[mode][method][sl]=accepted
                    actual=read(v[method])[1]
                    incorrect[mode][method][sl]=accepted & (expected!=actual).any(0)
            del v,m,u
        readers.versions()
        if reader.stats["requests"]:
            raise RuntimeError("Unexpected network access")
    finally:
        readers.close()
    report=dict(z=z,control=control,canvas=list(valid.shape),geometry=int(valid.sum()),
                outside_crop=int((valid & ~stored).sum()),uncached=int((stored & ~common).sum()),
                common=int(common.sum()),angles=angles,regions={})
    regions=dict(all=common)
    if not control:
        regions["far"]=common & distant
    for region,subset in regions.items():
        outcome={}
        for mode in rays:
            profiles={m:subset & complete[mode][m] for m in methods}
            passed={m:profiles[m] & clear[mode] for m in methods}
            results={}
            for method,keep in passed.items():
                row=counts(keep)
                row.update(supported_before_orientation=int(profiles[method].sum()),window128=windows128(keep),
                           changed_display=int((keep & incorrect[mode][method]).sum()),
                           gained_vs_default=int((keep & ~passed["default"]).sum()),
                           lost_vs_default=int((~keep & passed["default"]).sum()),
                           gained_vs_wide=int((keep & ~passed["wide"]).sum()),
                           lost_vs_wide=int((~keep & passed["wide"]).sum()))
                if control:
                    row["false_support"]=int((keep & ~passed["target"]).sum())
                base=subset & complete["bicubic"][method] & clear["bicubic"]
                row.update(gained_vs_bicubic=int((keep & ~base).sum()),lost_vs_bicubic=int((~keep & base).sum()))
                results[method]=row
            outcome[mode]=dict(eligible=int((subset & clear[mode]).sum()),methods=results)
            print(z,region,mode,int(subset.sum()),[row["rays"] for row in results.values()],flush=True)
        report["regions"][region]=dict(common=int(subset.sum()),modes=outcome)
    return report


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",type=Path,required=True)
    cli.add_argument("--other",type=Path,required=True)
    cli.add_argument("--bands",type=Path,required=True)
    cli.add_argument("--bundle",type=Path,action="append",required=True)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    tree,version=load_exclusion(args.bundle)
    ref=reference(args.bands)
    args.out.mkdir()
    rows=[]
    for z in (2710,2800,2755,3516):
        record=apply(args.other if z in (2710,2800) else args.cache,z,ref,tree,version)
        rows.append(record)
        (args.out/f"{z}.json").write_text(json.dumps(record,indent=2)+"\n")
    (args.out/"summary.json").write_text(json.dumps(dict(segment=SEGMENT,overlay=COMMIT,villa=NATIVE,
                    rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
