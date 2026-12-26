"""Geometry-only checks of complete A1 rays. Reads no CT layers or label files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


PIN = "87d7fd9214cfc2f396fa0edd2a9102c53b5ae137"
FILES = {"endpoint.py":"980462a05702ab8e2eb17c024fcebfbe2e0999f3acd852a495fd4524f0b43794",
         "profiles.py":"7315252b6348a9ada6158a8d3b0a556ef386d8a057d2861cefa9c2ec1b4ee7b4",
         "blocks.py":"64a7c688872da740b8724adce675f989dbc12c43b9ec6b1d88af1e185229d23f",
         "kernel.cpp":"53798a5e37155ea417f7e983928c3df11964be49407acb3eb36fe1a27d2c0188",
         "guard.py":"ea00d0225bc074db7b14c44286012fb99b3dc72109bed2497ef50beba05b0794",
         "sample.py":"c76d677ce540711245c093e4d2b00eb4690c9bab76e915c38d26da1e1e2e06af"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def area(mask):
    """Maximum all-true rectangle area; this independent diagnostic expects short strips."""
    if min(mask.shape)>256:
        raise ValueError("Use a short strip")
    matrix=mask.T if mask.shape[0]>mask.shape[1] else mask
    best=0
    for i in range(len(matrix)):
        live=matrix[i].copy()
        for j in range(i,len(matrix)):
            live &= matrix[j]
            stops=np.flatnonzero(~np.r_[False,live,False])
            best=max(best,(j-i+1)*int((np.diff(stops)-1).max()))
    return best


def check(root):
    from rayguard.blocks import crowded, endpoint_warning
    from rayguard.endpoint import rounded_endpoint_flags
    from rayguard.profiles import endpoint_pixels
    meta=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    require(meta["product"]=="qualified-window" and meta["accepted_status"]==[4],"Expected an A1 qualified-window export")
    require(all(meta["rayguard_source_hashes"][k]==FILES[k] for k in ("kernel.cpp","guard.py","sample.py")),
            "Renderer source hashes differ")
    with np.load(root/'rays.npz',allow_pickle=False) as packed:
        xyz,d,valid,off,status,limits=[packed[k] for k in ("xyz","direction","valid","offsets","status","limits")]
        prior=packed["original"] if "original" in packed else None
    require(xyz.dtype==d.dtype==off.dtype==np.float32 and np.array_equal(off,np.arange(-4,5)),
            "Unrecognized precision or offsets")
    require(np.isfinite(xyz).all() and np.isfinite(d).all() and valid.dtype==bool and
            np.array_equal(valid,status>=2) and np.isin(status,[0,2,3,4]).all(),
            "Need all geometrically valid rays in bounds at every depth, no uncached locations")
    keep=status==4
    analytical=(status>=3)&(limits.min(-1)>4)
    bits=rounded_endpoint_flags(xyz,d,off,valid)
    lo,hi=[endpoint_pixels(b) for b in bits]
    endpoint=endpoint_warning(dict(xyz=xyz,direction=d,valid=valid),off)
    require(np.array_equal(endpoint,lo|hi),"Rounded endpoint mask mismatch")
    expected = analytical & ~endpoint if meta.get("rounded_endpoints") else analytical
    require(np.array_equal(keep,expected) and keep.sum()==meta['results']['qualified'],
            "Stored accepted status mismatch")
    # Every valid ray is inside at all nine layers. Include its neighbors even when CT is unsupported.
    inside=np.broadcast_to(valid,(len(off),)+valid.shape)
    close=crowded(xyz,d,off,inside,.25)
    rect=np.zeros_like(keep)
    window=meta['window_yxhw']
    if window:
        y,x,h,w=window
        rect[y:y+h,x:x+w]=True
        require(rect.sum()==h*w and np.all(keep[rect]),"Unexpected stored rectangle")
    require(area(keep)==rect.sum(),"Invalid maximum rectangle")
    count=lambda mask: int(mask.sum())
    answer=dict(mode=meta["mode"],halo=meta["native_halo"],expected=meta["expected_rayguard"],
                geometry=count(valid),accepted=count(keep),window_area=count(rect),
                analytical=count(analytical),rounded_vetoes=count(analytical & endpoint),
                endpoint_any=count(endpoint),endpoint_accepted=count(endpoint&keep),
                low_accepted=count(lo&keep),high_accepted=count(hi&keep),
                spacing_any=count(close),spacing_accepted=count(close&keep),
                joint_accepted=count(close&endpoint&keep),
                endpoint_in_window=count(rect&endpoint),spacing_in_window=count(rect&close),
                retained=count(keep&~(endpoint|close)),
                best_after_endpoint=area(keep&~endpoint),best_after_spacing=area(keep&~close),
                best_after_both=area(keep&~(endpoint|close)))
    if prior is not None:
        before=rounded_endpoint_flags(xyz,prior,off,valid)
        added=bits&~before
        answer.update(new_endpoint_cells=count(np.any(added!=0,axis=0)),
                      new_endpoint_accepted=count(keep&endpoint_pixels(added[0]|added[1])))
    return answer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rayguard",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("rasters",type=Path,nargs="+")
    args=parser.parse_args()
    for k,v in FILES.items():
        digest=hashlib.sha256((args.rayguard/'rayguard'/k).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        require(digest==v,"Pin mismatch "+k)
    sys.path.insert(0,str(args.rayguard.resolve()))
    reports=[check(root) for root in args.rasters]
    for report in reports: print(json.dumps(report))
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(dict(pin=PIN,spacing_voxels=.25,offsets=[-4,4],strips=reports),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
