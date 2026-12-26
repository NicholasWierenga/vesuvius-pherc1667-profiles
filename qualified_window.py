"""Export private native CT layers with explicit support and local orientation checks.

Uses the Villa CPU sampler and RayGuard on an existing native strip.
All CT ranges must be local unless --quick --fetch is requested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import oracle
import tifffile

from check_tifxyz import check_strip
from geometry_consumer import raysets
from native_strip import (COMMIT,NATIVE,geometry,reference,touched,volumes,Readers,raster_geometry)
from native_window import largest_window,put,raster_indices
from rayguard.guard import check
from rayguard.blocks import endpoint_warning
import rayguard.guard
from cacheio import retry
from endpoint_audit import FILES, PIN
from rayguard.sample import sample as python_sample,quantize

RAYGUARD = PIN


def sample_valid(p,n,good,values,absent,uncached,origin,offsets):
    """Support follows actual physical footprints, independent of measured brightness."""
    def consume(array,fill):
        return oracle.reslice(p,n,array,origin=origin,offsets=offsets,fill=fill)
    uncached_weight,_,inside=consume(uncached,1)
    absent_weight,_,bounds=consume(absent,1)
    raw,byte,observed=consume(values,0)
    if not np.array_equal(inside,bounds) or not np.array_equal(observed,inside):
        raise RuntimeError("Native bounds disagree")
    known=good & inside & (uncached_weight==0).all(0)
    full=known & (absent_weight==0).all(0)
    if not np.isfinite(raw[:,full]).all():
        raise RuntimeError("Unsupported intensity in a complete native ray")
    # Verify separately with the independent NumPy sampler before saving a TIFF.
    py,b=python_sample(values,origin,p,n,offsets,good)
    if not np.array_equal(b.all(0),good & inside):
        raise RuntimeError("Python and native interpolation bounds differ")
    diff=int((quantize(py,byte.dtype)[:,full]!=byte[:,full]).sum())
    if diff:
        raise RuntimeError(f"Native and independent display bytes differ at {diff} samples")
    py_missing,_=python_sample(absent,origin,p,n,offsets,good)
    py_unknown,_=python_sample(uncached,origin,p,n,offsets,good)
    py_known=good & b.all(0) & (py_unknown==0).all(0)
    if not np.array_equal(known,py_known) or not np.array_equal(py_known & (py_missing==0).all(0),full):
        raise RuntimeError("Python and native CT support disagree")
    return known,full,byte


def export(args):
    core=Path(rayguard.guard.__file__).parent
    source_hashes={f:hashlib.sha256((core/f).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
                   for f in FILES}
    if source_hashes != FILES:
        raise RuntimeError("Unexpected RayGuard sources. Rebuild from pinned " + RAYGUARD)
    out=args.out.resolve()
    if out.exists():
        raise FileExistsError("Use a new private output path")
    if not (args.segment.isascii() and args.segment.isdecimal() and len(args.segment)==14):
        raise ValueError("Choose a native numeric segment ID")
    folder=args.bundle/(args.segment+".tifxyz")
    xyz,source,scale=geometry(folder)
    check_strip(args.bundle,args.cache,args.segment,len(xyz),source["columns"])
    manifest=json.loads((args.bundle/"manifest.json").read_text(encoding="utf-8"))
    ref=reference(args.bands)
    offsets=np.arange(-4,5,dtype="f4")
    halo=None
    if getattr(args,"native_halo",False):
        from halo_probe import padded
        halo=padded(args.cache,xyz,source)
    sets,changes=raysets(xyz,scale,offsets,halo)
    p,n,good=sets[args.mode]
    fast=getattr(args,"quick",False)
    if fast:
        from sparse_raster import materialize
        ct,hole,unknown,origin,versions,ledger=materialize(
            p,n,good,offsets,source,args.cache,ref,policy="first",fetch=getattr(args,"fetch",False))
        missed=0
    else:
        requested=touched(p,n,good,offsets)
        span=source["z"]-4,source["stop"]+4
        readers=Readers(args.cache,offline=True)
        try:
            r=readers.get(source["scan"])
            values,holes,unknown,origin,missed=volumes(r,ref,source,requested,span)
            versions=readers.versions()
            if r.stats["requests"]:
                raise RuntimeError("Unexpected HTTP traffic")
        finally:
            readers.close()
        ct,hole=values["union"],holes["union"]
        ledger=dict(policy="dense")
    manifest_versions=manifest["source_objects"]
    shared=versions.keys() & manifest_versions.keys()
    if not shared or any(versions[k]!=manifest_versions[k] for k in shared):
        raise ValueError("Surface bundle and local CT cache use different source versions")
    known,full,display=sample_valid(p,n,good,ct,hole,unknown,origin,offsets)
    if fast and not np.array_equal(known,good):
        raise RuntimeError("Sparse materialization omitted a required corner")
    _,limits=check(p,n,good,4,intervals=True)
    analytical=full & (limits.min(-1)>4)
    rounded=endpoint_warning(dict(xyz=p,direction=n,valid=good),offsets)
    clear=analytical & ~rounded
    status=np.select([clear,full,known,good],[4,3,2,1],default=0).astype("u1")
    layers=np.where(full[None],display,0).astype("u1")
    rect=largest_window(clear)
    info=dict(schema=1,product="qualified-window",accepted_status=[4],
              expected_villa=NATIVE,overlay=COMMIT,expected_rayguard=RAYGUARD,mode=args.mode,
              rayguard_source_hashes=source_hashes,ct_buffer_shape_zyx=list(ct.shape),
              new_context_objects=len(versions)-len(shared),shared_objects=len(shared),
              raster_shape_yx=list(status.shape),offsets_voxels=offsets.tolist(),
              data="EduceLab-Scrolls",terms="https://dl.ash2txt.org/LICENSE.txt",
              source=source,source_objects=versions,offsets=offsets.tolist(),reader=ledger,
              scale_xy=scale,first_grid_uv=[float(raster_indices(n_,s)[0]) for n_,s in zip(xyz.shape[1::-1],scale)],
              axes=["offset","raster_row","raster_column"],origin_zyx=origin,
              frame="Global native level-zero XYZ. center + offset * direction in voxel units.",
              display="uint8 masked-scale trilinear CT. Zero can be a measurement. Use status 4 for the qualified window.",
              status={"0":"outside native surface","1":"missing crop coverage","2":"incomplete CT support",
                      "3":"complete CT with local orientation warning","4":"complete CT passing local orientation"},
              rounded_endpoints=True,rounded_vetoes=int((analytical & rounded).sum()),
              orientation_scope="Continuous local signed triangle and float32 endpoint tests. No spacing or distant contact guarantee.",
              window_yxhw=rect)
    info["native_halo"]=halo is not None
    if halo is not None:
        base_mode="bicubic" if args.mode=="rayguard" else args.mode
        _,original,_,original_good=raster_geometry(xyz,scale,base_mode)
        both=good & original_good
        shift=np.linalg.norm((p-original)[both],axis=-1)
        info["frame_change"]=dict(newly_valid=int((good & ~original_good).sum()),
                lost_valid=int((~good & original_good).sum()),
                max_center_shift_voxels=float(shift.max()) if shift.size else None)
    if args.mode=="rayguard":
        info["direction_changes"]=changes
    counts=dict(mode=args.mode,geometry=int(good.sum()),cache_misses=missed,available=int(known.sum()),
                complete=int(full.sum()),warning=int((full & ~clear).sum()),qualified=int(clear.sum()),
                verified_display_samples=int(full.sum()*len(offsets)),window_hw=rect[2:] if rect else None)
    info["results"]=counts
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        stage=Path(td)/"raster"
        stage.mkdir()
        put(stage/"layers.tif",layers)
        put(stage/"status.tif",status)
        arrays=dict(xyz=p,direction=n,offsets=offsets,valid=good,limits=limits,status=status,
                    endpoint_warning=rounded)
        if args.mode=="rayguard":
            arrays["original"]=sets["bicubic"][1]
        np.savez_compressed(stage/"rays.npz",**arrays)
        with np.load(stage/"rays.npz",allow_pickle=False) as restored:
            if any(not np.array_equal(v,restored[k]) for k,v in arrays.items()):
                raise RuntimeError("Ray readback failed")
        if rect is not None:
            y,x,h,w=rect
            if (min(y,x)<0 or min(h,w)<=0 or y+h>clear.shape[0] or x+w>clear.shape[1]
                    or not clear[y:y+h,x:x+w].all()):
                raise RuntimeError("Unqualified sample selected in output rectangle")
            put(stage/"window.tif",layers[:,y:y+h,x:x+w])
        (stage/"manifest.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        retry(lambda:stage.rename(out))
    return counts


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ("cache","bundle","bands","out"):
        cli.add_argument("--"+field,required=True,type=Path)
    cli.add_argument("--segment",required=True)
    cli.add_argument("--mode",choices=("bicubic","linear","rayguard"),default="bicubic")
    cli.add_argument("--quick",action="store_true",help="Use A1 default-first checks only at required CT corners")
    cli.add_argument("--fetch",action="store_true",help="With --quick only, allow missing CT ranges to be fetched")
    cli.add_argument("--native-halo",action="store_true",help="Use adjacent VCPS geometry. Subvertex centers can shift.")
    args=cli.parse_args()
    if args.fetch and not args.quick:
        cli.error("--fetch requires --quick")
    result=export(args)
    print(json.dumps(result,indent=2))
    if result["window_hw"] is None:
        raise SystemExit(2)
