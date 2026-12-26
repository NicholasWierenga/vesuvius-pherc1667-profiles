"""Independent round-trip stress test for the native 32-bit renderer coordinate frame."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from qualified_reader import read_qualified
from overlay_compare import reference
from sparse_raster import materialize
from rayguard.sample import sample as display_sample,quantize


def compare(folder,cache,ref):
    q=read_qualified(folder)
    info=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    offsets=np.arange(-4,5,dtype="f4")
    ct,hole,unknown,origin,_,_=materialize(q.xyz,q.direction,q.status>0,offsets,info["source"],
                                           cache,ref,policy="first")
    if not np.array_equal(q.origin_zyx,origin):
        raise RuntimeError("Reconstructed crop origin changed")
    keep=q.status==4
    p=q.xyz[keep]
    n=q.direction[keep]
    target=q.layers[:,keep]
    recovered,inside=display_sample(ct,origin,q.xyz,q.direction,offsets,keep)
    assert np.array_equal(quantize(recovered,ct.dtype)[:,keep],target)
    assert inside[:,keep].all()
    double=p[None].astype(float)+offsets[:,None,None]*n.astype(float)
    single=p[None]+offsets[:,None,None]*n
    miss=np.linalg.norm(single-double,axis=-1)
    def resample(coordinates):
        zyx=coordinates.astype(float)[...,::-1]-np.array(origin)
        return map_coordinates(ct,np.moveaxis(zyx,-1,0),order=1,output=np.float64)
    scipy_native=resample(single)
    predicted,rounded=np.rint(resample(double)),np.rint(scipy_native)
    mismatch=rounded!=target
    raw=recovered[:,keep]
    half=(raw-np.floor(raw))==.5
    rows,cols=np.nonzero(keep)
    bad=0
    mismatched_reader=0
    test=0
    for j in range(0,len(rows),32):
        for i,s in enumerate(offsets):
            test+=1
            value,position=q.sample(rows[j],cols[j],int(s))
            mismatched_reader+=int(value!=target[i,j] or not np.array_equal(position,single[i,j].astype(float)))
            try:
                if q.signed_offset(rows[j],cols[j],single[i,j])!=int(s):
                    bad+=1
            except ValueError:
                bad+=1
    report=dict(mode=info["mode"],halo=info["native_halo"],rays=len(p),slots=target.size,
                largest_coordinate_delta=float(miss.max()),exceeds_one_microvoxel=int((miss>=1e-6).sum()),
                wrong_display_float64_coords=int((predicted!=target).sum()),
                wrong_display_float32_coords=int((rounded!=target).sum()),
                wrong_exactly_half_native=int((mismatch & half).sum()),
                max_difference_at_mismatch=float(np.max(np.abs(scipy_native[mismatch]-raw[mismatch]),initial=0)),
                only_coordinate_precision_changes=int((predicted!=rounded).sum()),
                signed_offset_tests=test,signed_offset_rejected=bad,reader_mismatches=mismatched_reader)
    print(report,flush=True)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,action="append",required=True)
    for name in ("out","bands","cache"):
        cli.add_argument("--"+name,required=True,type=Path)
    args=cli.parse_args()
    ref=reference(args.bands)
    reports=[compare(p,args.cache,ref) for p in args.folder]
    with args.out.open("x") as f:
        json.dump(reports,f,indent=2)
        f.write("\n")
