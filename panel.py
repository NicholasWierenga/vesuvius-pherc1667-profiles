"""Blind fine-grid panel. This module reads only exterior masked controls via a callback."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random

import numpy as np

VERSION = 1
SHAPE = (26132, 7960, 8120)
H, W = (n//128 for n in SHAPE[1:])
PREVIEW_SHAPE = tuple((n+31)//32 for n in SHAPE[1:])
WIDTHS = (128, 256, 384, 512)
ROLES = ("edge_left", "edge_right", "near_left", "near_right")
LATITUDES = ((15,25),(32,40),(60,68),(75,85))

# Prior target slabs plus all fine-grid real bands, including previous controls.
# Apply the same padded outer envelope even if a prior experiment used fewer flanks.
PRIOR = {
    "real": ((1788,512),(2428,384),(11132,128),(19324,256)),
    "initial": ((4220,512),(7676,384),(13564,128),(17148,256)),
    "margin": ((5372,512),(8700,384),(12412,128),(17916,256)),
    "confirmation": ((6268,512),(16252,256),(11644,128),(19964,384)),
    "surface": ((4220,384),(10108,128),(3324,384),(9596,128)),
    "fresh": ((10492,384),(14332,512),(15740,128),(18684,256)),
    "boundary": ((7036,256),(12796,512),(16764,128)),
}
# Central probes, historical pilot and preview calibration bins.
RAW_EXCLUSIONS = ((1664,2944),(11008,11392),(14976,15616),(19200,19712))
PREVIEW_CHECK = (1664,2336,11008,19264)


def extent(a, width):
    """Include the full outward bins, plus a possible 64 native planes of pooling spill."""
    lo = (a//32-3)*32-64
    hi = ((a+width+31)//32+3)*32+64
    assert 32*(a//32-2)+64 <= a
    assert 32*((a+width+31)//32+2)-64 >= a+width
    return lo, hi


def previous():
    out = [extent(a,w) for blocks in PRIOR.values() for a,w in blocks]
    out += [(a-64,b+64) for a,b in RAW_EXCLUSIONS]
    out += [(a-64,a+32+64) for a in PREVIEW_CHECK]
    return out


def feasible(width):
    prior = previous()
    for a in range(124,SHAPE[0],128):
        lo,hi = extent(a,width)
        if lo < SHAPE[0]*8//100 or hi > SHAPE[0]*92//100:
            continue
        if not any(lo < q and hi > p for p,q in prior):
            yield a


def schedules():
    starts = {w:tuple(feasible(w)) for w in WIDTHS}
    def extend(prefix, limit, lengths):
        if not lengths:
            yield prefix
            return
        w,*tail = lengths
        for a in starts[w]:
            lo,hi = extent(a,w)
            if lo>=limit:
                yield from extend(prefix+((a,w),), hi, tail)
    for sizes in permutations(WIDTHS):
        yield from extend((),0,sizes)


def design(seed_hex):
    """Replay the precommitted PRNG sequence on CPython 3.12. No scan inputs."""
    if len(seed_hex)!=64 or bytes.fromhex(seed_hex).hex()!=seed_hex:
        raise ValueError("Expected 32 bytes of lower-case hex")
    rng = Random(int(seed_hex,16))
    chosen = None
    # Reservoir sample one of the feasible ordered, disjoint schedules.
    for number, candidate in enumerate(schedules(), 1):
        if rng.randrange(number)==0:
            chosen = candidate
    if chosen is None:
        raise ValueError("No disjoint schedule")
    roles = list(ROLES)
    shifts = list(range(4))
    rng.shuffle(roles)
    rng.shuffle(shifts)
    jobs = []
    for (a,w),shift in zip(chosen,shifts,strict=True):
        order = roles[shift:]+roles[:shift]
        percent = [rng.randint(low,high) for low,high in LATITUDES]
        jobs.append(dict(scan="324",start=a,width=w,roles=order,latitudes=percent))
    for i in range(4):
        assert Counter(j["roles"][i] for j in jobs)==Counter(ROLES)
    return dict(version=VERSION,seed=seed_hex,jobs=jobs)


def encode(doc):
    return (json.dumps(doc,indent=2,sort_keys=True,ensure_ascii=True)+"\n").encode("ascii")


def load_panel(path, expected_sha256):
    """Authenticate the canonical LF manifest and reproduce all choices from its seed."""
    payload = Path(path).read_bytes().replace(b"\r\n",b"\n")
    if sha256(payload).hexdigest()!=expected_sha256:
        raise ValueError("Panel commitment mismatch")
    doc = json.loads(payload)
    if encode(design(doc["seed"]))!=payload:
        raise ValueError("Manifest disagrees with the frozen generator")
    return doc["jobs"]


def _run(row):
    """Longest contiguous nonempty X run, ties favor lower X. Inclusive endpoints."""
    changes = np.flatnonzero(np.diff(np.r_[False,row,False]))
    if not len(changes):
        return None
    pairs = changes.reshape(-1,2)
    i = int(np.argmax(pairs[:,1]-pairs[:,0]))
    return int(pairs[i,0]),int(pairs[i,1]-1)


def _rows(job, footprint):
    available = []
    for y in range(1,H-1):
        r = _run(footprint[y])
        if r is not None and r[1]-r[0]>=2:
            available.append(y)
    if len(available)<5:
        available = list(range(1,H-1))
    q = list(job["latitudes"])
    q.insert(2,50)
    labels = list(job["roles"])
    labels.insert(2,"interior")
    prev = -1
    for index,(percent,label) in enumerate(zip(q,labels,strict=True)):
        rank = ((len(available)-1)*percent+50)//100
        rank = min(max(prev+1,rank),len(available)-5+index)
        prev = rank
        yield label, available[rank]


def select(job, pair, read):
    """Return [(role, y_chunk, x_chunk), ...] in increasing Y order.

    pair must be previews(reader,(a,b),padding=2), and read is reader.read.
    No native coordinates or full scan arrays need be saved.
    """
    if job["scan"]!="324" or len(pair)!=2 or tuple(sorted(job["roles"]))!=tuple(sorted(ROLES)):
        raise ValueError("Invalid job or flank count")
    a,w = job["start"],job["width"]
    if a not in feasible(w) or w not in WIDTHS:
        raise ValueError("Not a reserved-grid candidate")
    b = a+w
    seen = []
    for preview in pair:
        if preview.dtype!=np.uint8 or preview.shape!=PREVIEW_SHAPE:
            raise ValueError("Expected complete fine-grid level-5 plane")
        seen.append(preview[:H*4,:W*4].reshape(H,4,W,4).any(axis=(1,3)))
    footprint = seen[0] | seen[1]
    points = []
    for role,y in _rows(job,footprint):
        span = _run(footprint[y])
        if role=="interior":
            x = W//2 if span is None else sum(span)//2
        else:
            left = role.endswith("_left")
            candidates = set()
            for row in seen:
                outline = _run(row[y])
                if outline is not None:
                    edge = outline[0 if left else 1]
                    candidates.update(j for j in range(edge-1,edge+2) if 1<=j<=W-2)
            if not candidates:
                candidates.add(1 if left else W-2)
            def objective(j):
                count = 0
                for z in (a-1,b):
                    plane = read(False,y,j,z,z+1)
                    if plane.shape!=(1,128,128) or plane.dtype!=np.uint8:
                        raise ValueError("Expected one complete native masked flank")
                    count += int(np.count_nonzero(plane))
                return abs(count-128**2),j
            x = min(sorted(candidates),key=objective)
            if role.startswith("near_"):
                x += 1 if left else -1
        points.append((role,y,min(max(x,1),W-2)))
    if len(set(y for _,y,_ in points))!=5:
        raise ValueError("Panel rows duplicated")
    return points
