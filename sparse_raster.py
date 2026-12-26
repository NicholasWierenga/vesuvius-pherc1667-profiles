"""Fetch exact trilinear corners through A1's full, quick, or comparison sampler."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np

from remote import SCANS


def corners(p,n,good,offsets,shape):
    """Unique native voxel addresses contributing to any requested output layer."""
    if (good.dtype != np.bool_ or good.ndim != 2 or p.shape != good.shape+(3,) or n.shape != p.shape
            or offsets.ndim != 1 or not 1 <= len(offsets) <= 128 or not np.isfinite(offsets).all()):
        raise ValueError("Expected valid XYZ rays, a boolean grid and finite offsets")
    if good.sum()>150_000 or good.sum()*len(offsets)>1_350_000:
        raise ValueError("Use a bounded demonstration strip of at most 150,000 spatial rays")
    if not good.any():
        raise ValueError("The surface has no usable raster points")
    xyz=p[good][None] + offsets[:,None,None]*n[good][None]
    zyx=xyz[...,::-1]
    if (not np.isfinite(zyx).all() or (zyx<0).any() or (zyx>(np.array(shape)-1)).any()):
        raise ValueError("Requested footprint extends outside the source grid")
    lo=np.floor(zyx).astype(np.int32)
    hi=np.ceil(zyx).astype(np.int32)
    ids=[]
    for iz,iy,ix in product((lo,hi),repeat=3):
        ids.append(np.ravel_multi_index((iz[...,0],iy[...,1],ix[...,2]),shape).ravel())
    result=np.unique(np.concatenate(ids))
    return np.array(np.unravel_index(result,shape)).T


def materialize(p,n,good,offsets,source,cache,ref,policy="first",*,fetch=False):
    from quick_profiles import Metered, sample_first
    scan=SCANS[source["scan"]]
    a,b=source["band"]
    if ((a,b) not in scan.gaps or source["z"]>=source["stop"]
            or not a<=source["z"]-4<source["stop"]+4<=b):
        raise ValueError("The requested native strip must fit in one documented gap")
    pts=corners(p,n,good,offsets,scan.shape)
    if pts[:,0].min()<source["z"]-4 or pts[:,0].max()>=source["stop"]+4:
        raise ValueError("Interpolation exceeds the measured native Z range")
    if ((pts[:,1:]//128+1)*128>scan.shape[1:]).any():
        raise ValueError("Interpolation reaches an unsupported partial XY chunk")
    origin=pts.min(0)-1
    shape=tuple((pts.max(0)-origin+2).tolist())
    if np.prod(shape)*3>500_000_000:
        raise ValueError("Choose a physically smaller strip for this dense CPU consumer")
    readers=Metered(cache,offline=not fetch)
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            ct,active,src,tested,stats=sample_first(readers,ref,worker,source,pts,policy=policy)
        versions=readers.versions()
        ledger=readers.ledger.counts()
        if not fetch and any(r.stats["requests"] for r in readers.created):
            raise RuntimeError("Unexpected network access")
    finally:
        readers.close()
    if (any(a.shape != (len(pts),) for a in (ct,active,src,tested)) or active.dtype!=np.bool_
        or ct.dtype!=np.uint8 or src.dtype!=np.uint8 or tested.dtype not in (np.bool_,np.uint8)
        or np.any(src>4) or np.any(tested>1)
        or (policy in ("first","full") and np.any((src==0)&(tested==0)))
        or ((src==0)&active).any() or ((ct>0)&~active).any()):
        raise RuntimeError("Invalid point provenance or 8x8 support")
    index=tuple((pts-origin).T)
    values=np.zeros(shape,np.uint8)
    absent=np.ones(shape,np.uint8)
    unknown=np.ones(shape,np.uint8)
    values[index]=ct
    absent[index]=~active
    unknown[index]=0
    details=dict(policy=policy,unique_voxels=len(pts),checked_voxels=int(tested.sum()),
                 requests=ledger["requests"],payload_bytes=ledger["payload_bytes"],
                 sparse=ledger["sparse"],logical_reads=ledger["logical_reads"],**stats)
    return values,absent,unknown,tuple(map(int,origin)),versions,details
