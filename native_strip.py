"""Consume an exported tifxyz strip with Villa's compiled CPU sampling kernels.

Private, offline replay. Place the parent profile sampler and the pinned
native oracle wrapper on PYTHONPATH. No interpolation occurs in the repair.
The downstream CPU renderer applies trilinear CT sampling as usual.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

import oracle
from overlay_compare import COMMIT, reference, supports
from repair import guarded, flanks
from trace_core import N, SCANS, Readers
from trace_sample import combine
from validate import tiles

NATIVE = "54e1f07ad8097953035351f4b1db834ee1d59c99"
METHODS = ("masked","default","wide","guard","union","window")
MODES = ("bicubic","linear")


def rectangle(mask):
    """Largest all-true rectangle, deterministic first maximizer, height and width."""
    height = np.zeros(mask.shape[1]+1,dtype=np.int64)
    best = (0,0,0)
    for row in mask:
        height[:-1] = (height[:-1]+1)*row
        stack = []
        for i,h in enumerate(height):
            start = i
            while stack and stack[-1][1] > h:
                start,prev = stack.pop()
                if (i-start)*prev > best[0]:
                    best = ((i-start)*prev,prev,i-start)
            if h and (not stack or stack[-1][1] < h):
                stack.append((start,int(h)))
    return dict(area=best[0],height=best[1],width=best[2])


def counts(good):
    h,w=good.shape
    blocks=good[:h//4*4,:w//128*128].reshape(h//4,4,w//128,128).all((1,3))
    return dict(rays=int(good.sum()),rectangle=rectangle(good),
                full_blocks_4x128=int(blocks.sum()))


def geometry(folder):
    meta = json.loads((folder/"meta.json").read_text(encoding="utf-8"))
    xyz = np.stack([tifffile.imread(folder/(k+".tif"),maxworkers=1) for k in "xyz"],axis=-1)
    source = meta.get("source_trace",{})
    if ("columns" not in source or "parameterization" in meta or (folder/"native_u.tif").exists()
            or "row_start_columns" in source or (folder/"sample_nx.tif").exists()):
        raise ValueError("Only original traces.py grids are supported. Do not resample shifted ribbons.")
    scan = SCANS[source["scan"]]
    a,b = source["band"]
    if (a,b) not in scan.gaps or not a+4<=source["z"]<source["stop"]<=b-4:
        raise ValueError("Invalid native Z range")
    if (xyz.dtype!=np.float32 or xyz.ndim!=3 or xyz.shape[-1]!=3 or meta["format"]!="tifxyz"
          or meta["volume_uuid"]!=SCANS[source["scan"]].volume or meta["scale_factor"]!=1
          or (folder/"mask.tif").exists() or not np.all(np.isfinite(xyz) & (xyz>=0))):
        raise ValueError("Require an original global-coordinate, unmasked native strip")
    if xyz.shape[:2]!=(source["stop"]-source["z"],source["columns"][1]-source["columns"][0]):
        raise ValueError("Source trace dimensions differ")
    if not np.all(xyz[...,2]==np.arange(source["z"],source["stop"])[:,None]):
        raise ValueError("Native trace Z order differs")
    return xyz,source,meta["scale"]


def raster_geometry(xyz,scale,mode):
    sx,sy = map(float,np.asarray(scale,dtype="f4"))
    if not (np.isfinite([sx,sy]).all() and sx>0 and sy>0):
        raise ValueError("Invalid grid scale")
    w,h = (max(1,int(np.floor(n/s+.5))) for n,s in zip(xyz.shape[1::-1],(sx,sy)))
    if w*h>4_000_000:
        raise ValueError("Choose a smaller surface strip")
    box = (0,0,w,h)
    p,n = oracle.raster(xyz,scale,box,mode=mode)
    good = np.isfinite(p).all(-1) & np.isfinite(n).all(-1) & (p>=0).all(-1)
    return box,p,n,good


def touched(p,n,good,offsets):
    """All horizontal source blocks touched by nonzero interpolation weights."""
    coords = p[good,:2][None] + offsets[:,None,None]*n[good,:2][None]
    lower = np.floor(coords).astype(np.int64)
    upper = np.ceil(coords).astype(np.int64)
    out=set()
    for xs in (lower,upper):
        for ys in (lower,upper):
            if np.any(ys[...,1]<0) or np.any(xs[...,0]<0) or np.any(xs[...,0]>=N*1024):
                raise ValueError("Raster corner outside the XY grid")
            keys = (ys[...,1]//N)*1024 + xs[...,0]//N
            out.update(divmod(int(k),1024) for k in np.unique(keys))
    return out


def volumes(reader,ref,source,requested,span,control=False):
    key = source["scan"]
    _,sy,sx=SCANS[key].shape
    if not requested or any(not (0<=y<sy//N and 0<=x<sx//N) for y,x in requested):
        raise ValueError("Require a nonempty set of complete XY chunks")
    band = tuple(source["band"])
    masks = supports(ref,reader,key,band,sensitivity=False)
    origin = np.r_[span[0],np.min(list(requested),axis=0)*N]
    stop = np.r_[span[1],(np.max(list(requested),axis=0)+1)*N]
    shape = tuple(stop-origin)
    methods = METHODS + (("target",) if control else ())
    if np.prod(shape)*(2*len(methods)+1)>800_000_000:
        raise ValueError("Use a bounded strip to keep dense CPU memory under 800 MB")
    values={k:np.zeros(shape,"u1") for k in methods}
    missing={k:np.ones(shape,"u1") for k in methods}
    unavailable=np.ones(shape,"u1")
    skipped=0
    for y,x in sorted(requested):
        try:
            raw=reader.read(True,y,x,*span)
            current=np.zeros_like(raw,dtype="u1") if control else reader.read(False,y,x,*span)
            g,code=guarded(reader,y,x,band,flanks(reader,y,x,band),current,raw)
            data=dict(masked=current,window=reader.scan.window(raw),guard=g)
            projected={}
            for name in ("default","wide"):
                projected[name]=ref.project(masks[name],y*N,x*N,N,N)
                data[name],_=ref.recover(current,raw,ref.SCANS[key],projected[name])
            data["union"],src=combine(current,g,code,data["default"],projected["default"])
            if control:
                data["target"]=reader.read(False,y,x,*span)
        except FileNotFoundError as exc:
            if "Offline cache miss" not in str(exc):
                raise
            skipped+=1
            continue
        oy,ox=y*N-origin[1],x*N-origin[2]
        ix=np.s_[:,oy:oy+N,ox:ox+N]
        unavailable[ix]=0
        for name,vol in data.items():
            valid=tiles(vol).repeat(8,1).repeat(8,2)
            if name=="union" and (valid & (src==0)).any():
                raise ValueError("Active tile contradicts provenance")
            values[name][ix]=vol
            missing[name][ix]=~valid
    return values,missing,unavailable,tuple(map(int,origin)),skipped


def evaluate(xyz,scale,geo,mode,offsets,values,missing,unavailable,origin):
    box,p,n,good=geo
    def render(vol,fill=0):
        out=oracle.sample(xyz,scale,box,vol,mode=mode,origin=origin,offsets=offsets,fill=fill)
        via_points=oracle.reslice(p,n,vol,origin=origin,offsets=offsets,fill=fill)
        for a,b in zip(out,via_points):
            if not np.array_equal(a,b,equal_nan=True):
                raise AssertionError("Native Surface and Points results differ")
        return out
    leaked,_,inside=render(unavailable,fill=1)
    common=good & inside & (leaked==0).all(0)
    complete={}
    display={}
    coverage={}
    for name in values:
        absent,_,bounds=render(missing[name],fill=1)
        raw,byte,recheck=render(values[name])
        if not np.array_equal(bounds,inside) or not np.array_equal(recheck,inside):
            raise ValueError("Native source volume bounds differ")
        ok=common & (absent==0).all(0)
        if not np.all(np.isfinite(raw[:,ok])):
            raise ValueError("A valid ray produced a non-finite CT sample")
        complete[name]=ok
        display[name]=byte
        coverage[name]=counts(ok)
        coverage[name]["rejected_with_some_light"]=int((common & ~ok & byte.any(0)).sum())
    truth="target" if "target" in values else "window"
    for name,ok in complete.items():
        same=(display[name]==display[truth]).all(0)
        coverage[name].update(mismatch_vs_reference=int((ok & ~same).sum()),
                              unsupported_reference=int((ok & ~complete[truth]).sum()),
                              fully_matching=int((ok & complete[truth] & same).sum()))
    report=dict(mode=mode,canvas_wh=list(box[2:]),geometry=int(good.sum()),common=int(common.sum()),
                outside=int((good & ~inside).sum()),uncached=int((good & inside & ~common).sum()),
                reference=truth,methods=coverage,native_surface_points_match=True)
    return report,display,complete,common


def measure(xyz,source,scale,span,offsets,ref,cache,control=False):
    geos={mode:raster_geometry(xyz,scale,mode) for mode in MODES}
    requested=set()
    for _,p,n,good in geos.values():
        requested |= touched(p,n,good,offsets)
    readers=Readers(cache,offline=True)
    try:
        reader=readers.get(source["scan"])
        v,m,u,origin,skipped=volumes(reader,ref,source,requested,span,control=control)
        if reader.stats["requests"]:
            raise RuntimeError("Unexpected HTTP traffic")
    finally:
        readers.close()
    results=[]
    outputs={}
    for mode,geo in geos.items():
        record,d,c,ok=evaluate(xyz,scale,geo,mode,offsets,v,m,u,origin)
        results.append(record)
        outputs[mode]=(d,c,ok)
        print(source["segment"],source["columns"],mode,record["geometry"],record["common"],
              {k:t["rays"] for k,t in record["methods"].items()},flush=True)
    return dict(segment=source["segment"],columns=source["columns"],rows=[source["z"],source["stop"]],
                control=control,chunks=len(requested),missing_chunks=skipped,results=results),outputs


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","bands","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--surface",type=Path,required=True,action="append")
    args=cli.parse_args()
    ref=reference(args.bands)
    records=[]
    for path in args.surface:
        xyz,source,scale=geometry(path)
        span=(source["z"]-4,source["stop"]+4)
        row,_=measure(xyz,source,scale,span,np.arange(-4,5,dtype="f4"),ref,args.cache)
        records.append(row)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(dict(villa=NATIVE,overlay=COMMIT,rows=records),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
