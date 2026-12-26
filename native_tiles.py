"""Export independent, complete, addressed 3D work items from a real A1 render pair.

Re-read each original CT footprint to reconstruct *per-layer* support. A1's
ordinary output status is for the entire ray, so simply relabeling that file
could hide a partial-depth difference between matched center layers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile
import oracle
from qualified_reader import read_qualified
from sparse_raster import materialize
from overlay_compare import reference, COMMIT
from endpoint_audit import FILES, PIN
from native_strip import NATIVE
from rayguard import blocks
from rayguard.guard import check


def stage(folder,root,cache,ref,policy):
    q=read_qualified(folder)
    meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if meta["mode"] not in ("bicubic","rayguard"):
        raise ValueError("Require fixed-center bicubic or RayGuard input")
    source=meta["source"]
    with np.load(folder/"rays.npz") as geometry:
        valid,limits,t=(geometry[k] for k in ("valid","limits","offsets"))
        original=geometry["original"] if meta["mode"]=="rayguard" else q.direction
    ct,missing,unknown,origin,versions,ledger=materialize(
        q.xyz,q.direction,valid,t,source,cache,ref,policy)
    shared=meta["source_objects"].keys() & versions.keys()
    if not shared or any(meta["source_objects"][k]!=versions[k] for k in shared):
        raise RuntimeError("Inconsistent CT versions")
    def consume(data,fill=0):
        return oracle.reslice(q.xyz,q.direction,data,origin=origin,offsets=t,fill=fill)
    raw,out,in_bounds=consume(ct)
    if not in_bounds[valid].all() or not (consume(unknown,1)[0][:,valid]==0).all():
        raise RuntimeError("Uncached CT corner")
    provided=valid[None] & (consume(missing,1)[0]==0)
    local=np.stack([limits[...,int(k>=0)]>abs(k) for k in t])
    status=np.where(provided,np.where(local,3,1),0).astype("u1")
    layers=np.where(provided,out,0).astype("u1")
    before=check(q.xyz,original,valid,4)[0]
    after,computed=check(q.xyz,q.direction,valid,4,intervals=True)
    if not np.allclose(computed,limits,rtol=0,atol=1e-8):
        raise ValueError("Orientation limit replay failed")
    if policy=="first":
        complete=provided.all(0)
        passing=(status==3).all(0)
        if meta.get("rounded_endpoints"):
            passing &= ~blocks.endpoint_warning(dict(xyz=q.xyz,direction=q.direction,valid=valid),t)
        if (not np.array_equal(complete,q.status>=3)
                or not np.array_equal(passing,q.status==4)
                or not np.array_equal(layers[:,complete],q.layers[:,complete])):
            raise RuntimeError("Input A1 raster disagrees with private source reconstruction")
    h,w=valid.shape
    identity=dict(source=source,policy=policy,overlay=meta["overlay"],halo=meta["native_halo"])
    doc=dict(source=identity,mode="guard" if meta["mode"]=="rayguard" else "bicubic",
             dtype="uint8",canvas_wh=[w,h],roi_xywh=[0,0,w,h],
             offsets_along_geometric_normal_voxels=t.tolist(),new_triangle_sites=int(np.count_nonzero(after & ~before)),
             supported_samples=int(provided.sum()),locally_positive_samples=int((status==3).sum()))
    (root/"layers").mkdir(parents=True)
    (root/"render.json").write_text(json.dumps(doc),encoding="utf-8")
    np.savez_compressed(root/"geometry.npz",xyz=q.xyz,direction=q.direction,original=original,
                        offsets=t,valid=valid,limits=limits)
    tifffile.imwrite(root/"status.tif",status,photometric="minisblack",metadata=None)
    for i,frame in enumerate(layers):
        tifffile.imwrite(root/"layers"/f"{i:02d}.tif",frame,photometric="minisblack",metadata=None)
    return layers,q.xyz,q.direction,status


def verify(report,root,inputs):
    count=0
    for b in report["blocks"]:
        if b["route"]=="defer":
            continue
        x,y,side=b["x"],b["y"],report["block_side"]
        roi=np.s_[y:y+side,x:x+side]
        layers,p,d,status=inputs[b["route"]]
        image=tifffile.imread(root/b["file"],maxworkers=1)
        with np.load(root/b["geometry"],allow_pickle=False) as geo:
            if (not np.array_equal(image,layers[:,roi[0],roi[1]])
                  or not (status[:,roi[0],roi[1]]==3).all()
                  or not np.array_equal(p[roi],geo["xyz"]) or not np.array_equal(d[roi],geo["direction"])
                  or hashlib.sha256(np.ascontiguousarray(image)).hexdigest()!=b["decoded_sha256"]):
                raise RuntimeError("Saved work item does not reproduce the original sampling rays")
        count+=image.size
    return count


def export(bicubic,guard,cache,ref,policy,out,sides):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Choose an unused private path")
    if not sides or any(x <= 0 for x in sides) or len(set(sides))!=len(sides):
        raise ValueError("Use distinct positive block sizes")
    for folder, role in ((bicubic,"bicubic"),(guard,"rayguard")):
        if out.resolve().is_relative_to(folder.resolve(strict=True)):
            raise ValueError("Choose a destination outside the input bundles")
        meta=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
        if (meta["mode"] != role or meta["expected_villa"] != NATIVE
                or meta["expected_rayguard"] != PIN or meta["overlay"] != COMMIT
                or meta.get("rounded_endpoints") is not True or meta["rayguard_source_hashes"] != FILES):
            raise ValueError("Use the matched current bicubic and RayGuard exports in that order")
    core=Path(blocks.__file__).parent
    if any(hashlib.sha256((core/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=v for k,v in FILES.items()):
        raise ValueError("RayGuard source revision does not match the rendered inputs")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        tmp=Path(td)
        source={}
        for key,folder in (("native",bicubic),("extra",guard)):
            source[key]=stage(folder,tmp/key,cache,ref,policy)
        result={}
        stagepath=tmp/"export"
        for side in sides:
            dest=stagepath/f"side-{side}"
            report=blocks.export(tmp/"native",tmp/"extra",dest,side=side,margin=0,min_spacing=.25)
            count=verify(report,dest,source)
            result[side]=dict(**report["counts"],verified_bytes=count)
        stagepath.rename(out)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ("bicubic","guard","cache","bands","out"):
        cli.add_argument("--"+key,required=True,type=Path)
    cli.add_argument("--side",type=int,nargs="+",default=[8])
    cli.add_argument("--policy",choices=("first","wide","route","default"),default="first")
    args=cli.parse_args()
    print(json.dumps(export(args.bicubic,args.guard,args.cache,reference(args.bands),
                            args.policy,args.out,args.side),indent=2))
