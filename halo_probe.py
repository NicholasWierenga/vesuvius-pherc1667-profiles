"""Reproduce renderer normals at clipped vertices, with and without a native halo."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import oracle
import zarr

from check_tifxyz import check_strip
from native_strip import geometry, raster_geometry
from native_window import raster_indices
from surfaces import surface_row


def padded(cache,xyz,source):
    start,stop=source["columns"]
    c0=max(0,start-1)
    rows=[]
    for z in range(source["z"]-1,source["stop"]+1):
        audit={}
        row=surface_row(source["segment"],source["volume"],z,cache,offline=True,audit=audit)
        if audit["etag"]!=source["etag"]:
            raise ValueError("VCPS version mismatch")
        rows.append(row[c0:stop+1].astype("f4"))
    outer=np.stack(rows)
    dx=start-c0
    if not np.array_equal(outer[1:-1,dx:dx+xyz.shape[1]],xyz):
        raise ValueError("The surface is not the same as the cached ordered trace")
    return outer,np.array([dx,1],dtype="f4")


def padded_raster(xyz,scale,mode,halo):
    """Use the original canvas, evaluate in the actual one-cell wider VCPS grid."""
    outer,delta=halo
    box,original,original_normals,valid=raster_geometry(xyz,scale,mode)
    h,w=xyz.shape[:2]
    u,v=np.meshgrid(raster_indices(w,scale[0]),raster_indices(h,scale[1]))
    uv=np.stack([u,v],axis=-1).astype("f4")
    p,n,*_=oracle.points(outer,uv+delta,mode)
    if not (np.isfinite(p[valid]).all() and np.isfinite(n[valid]).all()):
        raise ValueError("Native halo lost a valid surface position")
    return box,p,n,valid


def agreement(a,b,select):
    u=a[select].astype("f8")
    v=b[select].astype("f8")
    u/=np.linalg.norm(u,axis=1)[:,None]
    v/=np.linalg.norm(v,axis=1)[:,None]
    cosine=np.clip((u*v).sum(1),-1.,1.)
    if not np.isfinite(cosine).all():
        raise ValueError("Undefined normal")
    degrees=np.degrees(np.arccos(cosine))
    return dict(tested=len(u),above_1=int((degrees>1).sum()),above_10=int((degrees>10).sum()),
                above_90=int((degrees>90).sum()),max_degrees=round(float(degrees.max()),6))


def compare(bundle,segment,cache):
    xyz,source,scale=geometry(bundle/(segment+".tifxyz"))
    check_strip(bundle,cache,segment,len(xyz),source["columns"])
    with zarr.config.set({"array.read_missing_chunks":False}):
        v=zarr.open_group(str(bundle/"profiles.zarr"),mode="r")[segment]["normal_xyz"][:]
    outer,delta=padded(cache,xyz,source)
    h,w=xyz.shape[:2]
    u,t=np.meshgrid(np.arange(w),np.arange(h))
    uv=np.stack([u,t],axis=-1).astype("f4")
    edge=(u==0)|(t==0)|(u==w-1)|(t==h-1)
    records={}
    for mode in ("bicubic","linear"):
        p0,n0,*_=oracle.points(xyz,uv,mode)
        p1,n1,*_=oracle.points(outer,uv+delta,mode)
        if not np.array_equal(p0,xyz) or not np.array_equal(p1,xyz):
            raise RuntimeError("Grid vertex changed position")
        record=dict(edge=agreement(n0,v,edge),interior=agreement(n0,v,~edge),
                    padded_edge=agreement(n1,v,edge),padded_interior=agreement(n1,v,~edge))
        box,points,normals,valid=raster_geometry(xyz,scale,mode)
        ix,iy=np.meshgrid(raster_indices(w,scale[0]),raster_indices(h,scale[1]))
        queries=np.stack([ix,iy],axis=-1).astype("f4")
        cp,cn,*_=oracle.points(xyz,queries,mode)
        if not np.array_equal(cp[valid],points[valid]) or not np.array_equal(cn[valid],normals[valid]):
            raise RuntimeError("Unpadded query and native raster coordinates differ")
        cp,cn,*_=oracle.points(outer,queries+delta,mode)
        physical=np.linalg.norm(cp[valid]-points[valid],axis=-1)
        record["raster_normal_adjustment"]=agreement(normals,cn,valid)
        record["raster_center_shift"]=dict(
            above_001_voxel=int((physical>.01).sum()),max_voxels=round(float(physical.max()),6))
        records[mode]=record
    print(source["columns"],records,flush=True)
    return dict(segment=segment,columns=source["columns"],modes=records)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache",required=True,type=Path)
    cli.add_argument("--bundle",action="append",required=True,type=Path)
    cli.add_argument("--segment",required=True)
    cli.add_argument("--out",required=True,type=Path)
    args=cli.parse_args()
    results=[compare(b,args.segment,args.cache) for b in args.bundle]
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(results,f,indent=2,allow_nan=False)
        f.write("\n")
