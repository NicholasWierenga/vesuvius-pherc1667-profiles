"""Render a measured PHerc.1667 tifxyz strip into a private native CPU layer stack.

Inputs are a local traces.py bundle, its exact cache snapshot, and the pinned
overlay code. The installed native CPU adapter supplies the upstream grid and
display kernels. This command never downloads source data or a dependency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from check_tifxyz import check_strip
from cacheio import retry
from native_strip import (COMMIT, NATIVE, geometry, measure, raster_geometry, reference)


def largest_window(valid):
    """Return row, column, height, width for a maximum-area all-supported window."""
    if valid.ndim != 2 or valid.dtype != bool:
        raise ValueError("A 2D boolean ray mask is required")
    heights=np.zeros(valid.shape[1]+1,dtype=np.int64)
    area=0
    best=None
    for y,row in enumerate(valid):
        heights[:-1]=(heights[:-1]+1)*row
        stack=[]
        for x,h in enumerate(heights):
            start=x
            while stack and stack[-1][1]>h:
                start,prev=stack.pop()
                pixels=prev*(x-start)
                if pixels>area:
                    area=pixels
                    best=(y+1-prev,start,prev,x-start)
            if h and (not stack or stack[-1][1]<h):
                stack.append((start,int(h)))
    return best


def raster_indices(n,scale):
    """Native raster pixel index to floating source vertex index, CLI scale one."""
    s=float(np.float32(scale))
    size=max(1,int(np.floor(n/s+.5)))
    origin=np.float32((size-1)*(-.5))
    center=np.float32(n/(2*s))
    first=(float(center)+float(origin))*s
    return first+np.arange(size,dtype=float)*s


def baseline(vertex,scale,common,valid):
    """Check transferring the complete.tif mask using nearest and four vertices."""
    h,w=vertex.shape
    u,v=raster_indices(w,scale[0]),raster_indices(h,scale[1])
    near=vertex[np.ix_(np.clip(np.floor(v+.5).astype(int),0,h-1),
                       np.clip(np.floor(u+.5).astype(int),0,w-1))]
    x=np.clip(np.floor(u).astype(int),0,w-2)
    y=np.clip(np.floor(v).astype(int),0,h-2)
    four=np.logical_and.reduce([vertex[np.ix_(y+i,x+j)] for i in (0,1) for j in (0,1)])
    out={}
    for k,method in (("nearest",near),("four_corners",four)):
        out[k]=dict(called_complete=int((common & method).sum()),
                    false_complete=int((common & method & ~valid).sum()),
                    missed_complete=int((common & ~method & valid).sum()))
    return out


def put(path,array):
    tifffile.imwrite(path,np.ascontiguousarray(array),photometric="minisblack",metadata=None)
    actual=tifffile.imread(path,maxworkers=1)
    if not np.array_equal(actual,array) or array.dtype!=actual.dtype:
        raise RuntimeError(f"TIFF round-trip failed for {path.name}")


def export(args):
    dest=args.out.resolve()
    if dest.exists():
        raise FileExistsError("Use a new output directory")
    if len(args.segment)!=14 or not args.segment.isascii() or not args.segment.isdecimal():
        raise ValueError("Expected a native numeric segment ID")
    folder=args.bundle/(args.segment+".tifxyz")
    xyz,source,scale=geometry(folder)
    if source["segment"]!=args.segment:
        raise ValueError("Tifxyz segment identity mismatch")
    check_strip(args.bundle,args.cache,args.segment,xyz.shape[0],source["columns"])
    ref=reference(args.bands)
    offsets=np.arange(-4,5,dtype="f4")
    span=source["z"]-4,source["stop"]+4
    record,outputs=measure(xyz,source,scale,span,offsets,ref,args.cache)
    display,complete,common=outputs[args.mode]
    valid=complete["union"]
    _,_,_,geom=raster_geometry(xyz,scale,args.mode)
    vertex=tifffile.imread(folder/"complete.tif",maxworkers=1).astype(bool)
    if (valid & ~common).any() or not np.array_equal(display["union"][:,valid],display["window"][:,valid]):
        raise RuntimeError("Unexpected disagreement with the calibrated source in this strip")
    metadata=dict(schema=1,product="native-window",accepted_status=[3],
                  source=source,overlay=COMMIT,villa=NATIVE,mode=args.mode,
                  scale_xy=scale,axes=["offset","raster_row","raster_column"],
                  offsets_voxels=offsets.astype(int).tolist(),
                  first_grid_uv=[float(raster_indices(n,s)[0]) for n,s in zip(xyz.shape[1::-1],scale)],
                  convention="Native CPU surface raster at output scale one, no orientation change",
                  status={"0":"outside sampled surface","1":"unavailable native neighbor",
                          "2":"incomplete tile support","3":"complete at all nine offsets"},
                  layers="Nine uint8 display pages. Use only at status 3, where zero is a valid intensity.",
                  data="EduceLab-Scrolls",data_terms="https://dl.ash2txt.org/LICENSE.txt",
                  handoff=baseline(vertex,scale,common,valid),comparison=record,
                  window_yxhw=largest_window(valid))
    status=np.select([valid,common,geom],[3,2,1],default=0).astype("u1")
    layers=np.where(valid[None],display["union"],0).astype("u1")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        stage=Path(td)/"render"
        stage.mkdir()
        put(stage/"layers.tif",layers)
        put(stage/"status.tif",status)
        if metadata["window_yxhw"] is not None:
            y,x,h,w=metadata["window_yxhw"]
            if (min(y,x)<0 or min(h,w)<=0 or y+h>valid.shape[0] or x+w>valid.shape[1]
                    or not valid[y:y+h,x:x+w].all()):
                raise RuntimeError("Unexpected hole in chosen window")
            put(stage/"window.tif",layers[:,y:y+h,x:x+w])
        (stage/"manifest.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        retry(lambda:stage.rename(dest))
    summary=dict(sites=int(geom.sum()),measured=int(common.sum()),complete=int(valid.sum()),
                 fully_supported_hw=(metadata["window_yxhw"] or (0,0,0,0))[2:],handoff=metadata["handoff"])
    return summary


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("cache","bands","bundle","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--segment",required=True)
    cli.add_argument("--mode",choices=("linear","bicubic"),default="bicubic")
    args=cli.parse_args()
    result=export(args)
    print(json.dumps(result,indent=2))
    if min(result["fully_supported_hw"]) == 0:
        raise SystemExit(2)


if __name__=="__main__":
    main()
