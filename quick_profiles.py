"""Short-circuit redundant native checks while preserving requested union samples.

The 32×32 decision cells are aligned with and completely contain each 8×8
validity tile. A default-supported sample and all its neighbors in that tile
have the same windowed values regardless of the native rule. This shortcut
changes only the *audit*, never the intended sample or tile result.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from threading import Lock

import numpy as np

from fast_support import decisions, sample_column
from overlay_compare import previews
from remote import Reader, SCANS, N
from trace_core import Readers
from validate import tiles


class Ledger:
    """Cold response sizes reconstructed from verified, identical cached byte ranges."""
    def __init__(self):
        self.seen = {}
        self.lock = Lock()
        self.metrics = Counter()

    def add(self, url, span, value):
        with self.lock:
            size = None if value is None else len(value)
            key = url, span
            prior = self.seen.setdefault(key, size)
            if prior != size:
                raise ValueError("Same range returned a different length")
            self.metrics["logical_reads"] += 1

    def counts(self):
        sparse = sum(n is None for n in self.seen.values())
        return dict(requests=len(self.seen), sparse=sparse,
                    payload_bytes=sum(n or 0 for n in self.seen.values()),
                    logical_reads=self.metrics["logical_reads"])


class Metered(Readers):
    def __init__(self, cache, offline):
        super().__init__(cache, offline)
        self.ledger = Ledger()

    def get(self, key):
        if not hasattr(self.local, "sessions"):
            self.local.sessions = {}
        if key not in self.local.sessions:
            ledger = self.ledger

            class Logged(Reader):
                def _get(self, url, span=None, optional=False):
                    value = super()._get(url,span,optional)
                    ledger.add(url,span,value)
                    return value
            r = Logged(SCANS[key], self.cache, self.offline)
            original = r.read
            flank = lru_cache(maxsize=256)(original)
            r.read = lambda raw,y,x,p,q: (flank if q-p==4 else original)(raw,y,x,p,q)
            self.created.append(r)
            self.local.sessions[key] = r
        return self.local.sessions[key]

    def close(self):
        for reader in self.created:
            del reader.read
        super().close()


def sample_first(readers, ref, executor, trace, pts, policy="first"):
    key, span = trace["scan"], (trace["z"]-4, trace["stop"]+4)
    band, s = tuple(trace["band"]), SCANS[key]
    if not band[0] <= span[0] < span[1] <= band[1]:
        raise ValueError("Requested span must lie inside the declared band")
    native_only = (policy == "route" and key == "324") or policy == "window"
    if not native_only:
        pair = previews(readers.get(key),band)
        if policy in ("five","adaptive"):
            mask = decisions(ref,key,pair)[policy]
        else:
            mask = ref.interior(*pair,ref.SCANS[key],wide=policy=="wide")
    else:
        mask = None
    flat = pts.reshape(-1,3)
    ok = (flat>=0).all(1) & (flat<s.shape).all(1)
    ok &= ((flat[:,1:]//N+1)*N <= s.shape[1:]).all(1)
    if np.any(ok & ((flat[:,0] < span[0]) | (flat[:,0] >= span[1]))):
        raise ValueError("Position outside expected rows")
    ids = np.flatnonzero(ok)
    labels = flat[ids,1]//N*1024+flat[ids,2]//N
    order = np.argsort(labels,kind="stable")
    groups = np.split(ids[order],np.flatnonzero(np.diff(labels[order]))+1)
    ct = np.zeros(len(flat),"u1")
    active = np.zeros(len(flat),bool)
    src = np.zeros(len(flat),"u1")
    checked = np.zeros(len(flat),"u1")

    def one(group):
        y,x = map(int,flat[group[0],1:]//N)
        subset = flat[group] - [span[0], y*N, x*N]
        local_mask = (ref.project(mask,y*N,x*N,N,N) if mask is not None
                      else np.zeros((N,N),bool))
        if policy == "window":
            # Benchmark-only unconditional donor. Code 5 never enters an exported profile.
            data = s.window(readers.get(key).read(True, y, x, *span))
            code, used = np.full(data.shape, 5, "u1"), False
        else:
            data, code, used = sample_column(readers.get(key),ref,key,band,span,
                                             y,x,local_mask,subset,policy)
        z,j,i = subset.T
        ct[group] = data[z,j,i]
        active[group] = tiles(data)[z,j//8,i//8]
        src[group] = code[z,j,i]
        checked[group] = used
        return int(used)

    calls = list(executor.map(one, [group for group in groups if len(group)]))
    arrays = [field.reshape(pts.shape[:-1]) for field in (ct,active,src,checked)]
    return (*arrays, dict(groups=len(calls), native_checks=sum(calls)))
