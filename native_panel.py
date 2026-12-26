"""Full-width, private CPU raster replay over the fixed PHerc.1667 trace panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import oracle

from live import ROWS
from surfaces import surface_row
from trace_core import CONTROL, SCANS, Readers
from native_strip import COMMIT, NATIVE, counts, reference, raster_geometry, touched, volumes


def surface(spec,cache,control):
    key,segment,index,first,_=spec
    scan=SCANS[key]
    band=tuple(CONTROL[key,index] if control else scan.gaps[index])
    mid=(max(band[0],first)+band[1])//2
    versions=[{} for _ in range(3)]
    grid=np.stack([surface_row(segment,scan.volume,row,cache,offline=True,audit=meta)
                   for row,meta in zip(range(mid-1,mid+2),versions,strict=True)])
    if len({v["etag"] for v in versions})!=1:
        raise ValueError("Mixed surface versions")
    scale=[1/float(np.median(np.linalg.norm(np.diff(grid,axis=a),axis=-1))) for a in (1,0)]
    source=dict(scan=key,segment=segment,band=band,mid=mid)
    return grid.astype("f4"),scale,source


def geometry_and_boxes(xyz,scale,mode,offsets,blocksize):
    box,p,n,good=raster_geometry(xyz,scale,mode)
    w,h=box[2:]
    def parts():
        for x in range(0,w,blocksize):
            sl=np.s_[:,x:x+blocksize]
            sub=(x,0,min(blocksize,w-x),h)
            pts,normals=p[sl],n[sl]
            compare=oracle.raster(xyz,scale,sub,mode=mode)
            if not all(np.array_equal(f,b,equal_nan=True) for f,b in zip((pts,normals),compare)):
                raise RuntimeError("Crop changed global coordinates")
            if not good[sl].any():
                continue
            yield sub,sl,pts,normals,good[sl],touched(pts,normals,good[sl],offsets)
    return good,parts()


def windows128(good):
    h,w=good.shape
    return int(good[:,:w//128*128].reshape(h,w//128,128).all(2).sum())


def study(spec,cache,ref,control,blocksize=640):
    xyz,scale,source=surface(spec,cache,control)
    mode="bicubic"
    mid=source["mid"]
    span=(mid-4,mid+5)
    offsets=np.arange(-4,5,dtype="f4")
    good,parts=geometry_and_boxes(xyz,scale,mode,offsets,blocksize)
    names=("masked","default","wide","guard","union","window")+(("target",) if control else ())
    state={}
    for layers in (9,7):
        state[layers]=dict(common=np.zeros_like(good),inside=np.zeros_like(good),
                           complete={m:np.zeros_like(good) for m in names},
                           mismatch={m:np.zeros_like(good) for m in names},
                           partial_light={m:np.zeros_like(good) for m in names})
    truth="target" if control else "window"
    readers=Readers(cache,offline=True)
    visited=set()
    boxes=0
    try:
        reader=readers.get(source["scan"])
        for sub,sl,p,n,ok,requested in parts:
            boxes+=1
            visited.update(requested)
            v,m,u,origin,skipped=volumes(reader,ref,source,requested,span,control)
            def render(vol,fill=0,offs=offsets):
                native=oracle.sample(xyz,scale,sub,vol,mode=mode,origin=origin,offsets=offs,fill=fill)
                replay=oracle.reslice(p,n,vol,origin=origin,offsets=offs,fill=fill)
                if not all(np.array_equal(a,b,equal_nan=True) for a,b in zip(native,replay)):
                    raise RuntimeError("Consumer native raster parity failure")
                return native
            weights,_,inside=render(u,fill=1)
            inner,_,inside7=render(u,fill=1,offs=offsets[1:-1])
            if not np.array_equal(weights[1:-1],inner,equal_nan=True):
                raise RuntimeError("Different common 7-layer availability")
            for layers,footprint,leak in ((9,inside,weights),(7,inside7,inner)):
                state[layers]["inside"][sl]=ok & footprint
                state[layers]["common"][sl]=ok & footprint & (leak==0).all(0)
            expected=render(v[truth])[1]
            for name in names:
                missing,_,_=render(m[name],fill=1)
                raw,byte,_=render(v[name])
                for layers,slice_ in ((9,slice(None)),(7,slice(1,-1))):
                    bundle=state[layers]
                    common=bundle["common"][sl]
                    accepted=common & (missing[slice_]==0).all(0)
                    if not np.isfinite(raw[slice_,accepted]).all():
                        raise RuntimeError("Non-finite value inside claimed support")
                    bundle["complete"][name][sl]=accepted
                    bundle["mismatch"][name][sl]=accepted & (byte[slice_]!=expected[slice_]).any(0)
                    bundle["partial_light"][name][sl]=common & ~accepted & byte[slice_].any(0)
            del v,m,u
        readers.versions()
        if reader.stats["requests"]:
            raise RuntimeError("Unexpected network access")
    finally:
        readers.close()
    result=dict(segment=source["segment"],scan=source["scan"],control=control,mid=mid,
                vertices=int(np.prod(xyz.shape[:2])),canvas_hw=list(good.shape),
                geometry=int(good.sum()),source_blocks=len(visited),subboxes=boxes,panel={})
    for layers,bundle in state.items():
        ok=bundle["common"]
        accepted=bundle["complete"]
        scores={}
        for name,mask in accepted.items():
            bad=bundle["mismatch"][name]
            row=counts(mask)
            row.update(one_by_128=windows128(mask),mismatched_display=int(bad.sum()),
                       false_support=int((mask & ~accepted[truth]).sum()),
                       exact_supported=int((mask & accepted[truth] & ~bad).sum()),
                       extra_over_default=int((mask & ~accepted["default"]).sum()),
                       extra_over_wide=int((mask & ~accepted["wide"]).sum()),
                       lost_to_wide=int((~mask & accepted["wide"]).sum()),
                       incomplete_with_signal=int(bundle["partial_light"][name].sum()))
            scores[name]=row
        result["panel"][str(layers)]=dict(reference=truth,common=int(ok.sum()),
              outside=int((good & ~bundle["inside"]).sum()),uncached=int((bundle["inside"] & ~ok).sum()),
              reference_invalid=int((ok & ~accepted[truth]).sum()),methods=scores)
        print(source["segment"],"control" if control else "real",layers,good.sum(),ok.sum(),
              [r["rays"] for r in scores.values()],flush=True)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("cache","bands","out"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--blocksize",default=640,type=int)
    args=cli.parse_args()
    if not 32<=args.blocksize<=768:
        cli.error("Choose a block size between 32 and 768")
    args.out.mkdir()
    ref=reference(args.bands)
    rows=[]
    for control in (False,True):
        for spec in ROWS:
            row=study(spec,args.cache,ref,control,args.blocksize)
            rows.append(row)
            (args.out/(str(len(rows))+".json")).write_text(json.dumps(row,indent=2)+"\n")
    (args.out/"panel.json").write_text(json.dumps(dict(villa=NATIVE,overlay=COMMIT,
                           same_full_and_local_geometry=True,same_surface_vs_points=True,
                           rows=rows),indent=2)+"\n")


if __name__=="__main__":
    main()
