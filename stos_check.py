"""Check the pinned Villa STOS point gate on real CT. No labels or training.

Supply the upstream file locally. Only the pure eligibility code executes.
This leaves package imports, I/O paths and model code outside the experiment.
"""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from live import ROWS
from overlay_compare import COMMIT, reference, supports
from remote import N, Reader, SCANS
from repair import flanks, guarded
from staged_patch import StagedPatch
from surfaces import surface_row
from trace_core import CONTROL
from trace_sample import combine

VILLA = "54e1f07ad8097953035351f4b1db834ee1d59c99"
SHA = "b0b02b26f477b187cf9c2e350e3f0214e643d0afde635adf8ddc9fae41562029"


def load_gate(path):
    source = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SHA:
        raise ValueError(f"Expected Villa {VILLA} vesuvius/src/vesuvius/ink_detection/stos/data.py")
    tree = ast.parse(source)
    wanted = {"_points_valid_in_staged", "_points_valid_in_raw", "_raw_ct_threshold",
              "_check_valid"}
    take = [node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if len(take) != len(wanted) or {n.name for n in take} != wanted:
        raise ValueError("Could not isolate pinned upstream gate")
    constants = {"MASK_TILE","PAPYRUS_THRESHOLD","CATEGORIES","CATEGORY_INDEX"}
    definitions = [n for n in tree.body if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id in constants]
    body = [tree.body[0], *definitions, *take]
    scope = dict(np=np)
    exec(compile(ast.Module(body, type_ignores=[]), str(path), "exec"), scope)
    # Upstream helper reads only theta_34.numpy(). This supplies an identity
    # native coordinate frame with the same float32 dtype as the training code.
    scope["theta_34"] = SimpleNamespace(numpy=lambda: np.eye(3,4,dtype="f4"))
    return scope


def gate(scope, patch, centers, bbox, *, raw=False, tile_only=False):
    """Run the unmodified _check_valid body serially with explicit closure values."""
    k = len(centers)
    side = N
    local = centers - np.asarray(bbox[:3])
    if (local < 0).any() or (local >= side).any():
        raise IndexError("Center outside native test view")
    if raw and (patch.ct.shape != (side,side,side) or not np.array_equal(patch.origin,bbox[:3])):
        raise ValueError("The raw reference requires a full identity cube")
    # No annotations. The only distinction used by this gate is air vs non-air.
    category = "air" if tile_only else "no_ink"
    labels = SimpleNamespace(category_N=np.full(k,scope["CATEGORY_INDEX"][category],dtype=int),
                             points_zyx_N3=centers.astype(float))
    scope.update(self=SimpleNamespace(view_side=side, papyrus_threshold=scope["PAPYRUS_THRESHOLD"]),
                 volume=patch, all_staged=not raw, raw_np_DHW=patch.ct if raw else None,
                 bbox=bbox, label_set=labels)
    return scope["_check_valid"](np.arange(k),local.astype("f4"))


def parity(scope, crop):
    patch = StagedPatch.from_crop(crop)
    if min(patch.ct.shape) < N:
        raise ValueError("Choose a patch containing a 128³ cube")
    start = (patch.ct.shape[0]-N)//2
    sl = np.s_[start:start+N,:N,:N]
    cube = StagedPatch(patch.ct[sl],patch.origin+[start,0,0],patch.provenance[sl])
    bbox = tuple(np.r_[cube.origin,cube.origin+N])
    points = np.stack(np.meshgrid(np.arange(N),np.arange(4,N,8),np.arange(4,N,8),
                                  indexing="ij"),axis=-1).reshape(-1,3) + cube.origin
    result = dict(points=len(points))
    for label, tile_only in (("non_air",False),("tile",True)):
        staged = gate(scope,cube,points,bbox,tile_only=tile_only)
        raw = gate(scope,cube,points,bbox,tile_only=tile_only,raw=True)
        if not np.array_equal(staged,raw):
            raise RuntimeError("Staged and raw STOS eligibility differ")
        result[label] = int(staged.sum())
    return result


def fields(r, ref, key, y, x, band, z, control, selections):
    lo, hi = z-4,z+5
    original = r.read(True,y,x,lo,hi)
    current = np.zeros_like(original,dtype="u1") if control else r.read(False,y,x,lo,hi)
    g, codes = guarded(r,y,x,band,flanks(r,y,x,band),current,original)
    result = dict(masked=current,original=original,window=r.scan.window(original),guard=g)
    masks = {}
    for name in ("default","wide"):
        masks[name] = ref.project(selections[name],y*N,x*N,N,N)
        result[name],_ = ref.recover(current,original,ref.SCANS[key],masks[name])
    result["union"], src = combine(current,g,codes,result["default"],masks["default"])
    if control:
        result["target"] = r.read(False,y,x,lo,hi)
    return result, {"union": src, "guard": codes}


def measure(scope, spec, ref, cache, control):
    key, segment, index, first, _ = spec
    scan = SCANS[key]
    band = CONTROL[key,index] if control else scan.gaps[index]
    z = (max(first,band[0])+band[1])//2
    xyz = surface_row(segment,scan.volume,z,cache,offline=True)
    pts = np.floor(xyz[:,::-1] + .5).astype("i8")
    group = pts[:,1]//N * 1024 + pts[:,2]//N
    order = np.argsort(group, kind="stable")
    splits = np.split(order,np.flatnonzero(np.diff(group[order]))+1)
    reader = Reader(scan, cache, offline=True)
    read = reader.read
    controls = lru_cache(256)(read)
    reader.read = lambda raw,y,x,p,q: (controls if q-p == 4 else read)(raw,y,x,p,q)
    outcomes = {}
    try:
        selections = supports(ref,reader,key,band,sensitivity=False)
        for ix in splits:
            y, x = map(int,pts[ix[0],1:]//N)
            data, provenance = fields(reader,ref,key,y,x,band,z,control,selections)
            origin = np.array([z-4,y*N,x*N])
            base = np.array([z-N//2,y*N,x*N])
            bbox = tuple(np.r_[base,base+N])
            for name, ct in data.items():
                p = StagedPatch(ct,origin,provenance.get(name))
                seen = gate(scope,p,pts[ix],bbox)
                # Independent check in the aligned identity frame. A positive
                # intensity gate implies a nonempty 8x8 tile at that voxel.
                expected = ct[tuple((pts[ix]-origin).T)] >= (16384 if name=="original" else 64)
                if not np.array_equal(seen,expected):
                    raise RuntimeError("Identity center and staged gate disagree")
                if name not in outcomes:
                    outcomes[name] = np.zeros(len(pts),bool)
                outcomes[name][ix] = seen
    finally:
        controls.cache_clear()
        del reader.read
        reader.session.close()
    if reader.stats["requests"]:
        raise RuntimeError("Offline execution expected")
    report = {}
    for name, flags in outcomes.items():
        item = dict(accepted=int(flags.sum()),declined=int((~flags).sum()))
        if control:
            item.update(extra=int((flags & ~outcomes["target"]).sum()),
                        missed=int((~flags & outcomes["target"]).sum()))
        report[name] = item
    for other in ("default","wide"):
        report["union_vs_"+other] = dict(extra=int((outcomes["union"] & ~outcomes[other]).sum()),
                                           lost=int((~outcomes["union"] & outcomes[other]).sum()))
    print(key,segment,z,"control" if control else "real",len(pts),
          {k:int(v.sum()) for k,v in outcomes.items()},flush=True)
    return dict(segment=segment,scan=key,z=z,control=control,sites=len(pts),methods=report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("data","bands","cache","out"):
        cli.add_argument("--"+field,required=True,type=Path)
    cli.add_argument("--crop",type=Path,action="append",default=[])
    args = cli.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        cli.error("Choose a new output file in an existing folder")
    ref = reference(args.bands)
    scope = load_gate(args.data)
    cubes = [parity(scope,path) for path in args.crop]
    rows = [measure(scope,spec,ref,args.cache,control) for control in (False,True) for spec in ROWS]
    doc = dict(villa=VILLA,overlay=COMMIT,threshold=scope["PAPYRUS_THRESHOLD"],tile=scope["MASK_TILE"],
               cube_parity=cubes,rows=rows)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(doc,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
