"""Reproduce the two pinned pherc1667-bands support modes on matched data."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from remote import SCANS, Reader
from repair import flanks, guarded
from replicate import STARTS, WIDTHS, locations
from validate import tiles

COMMIT = "e03a2fffb50004caf2e5eaf953438f618c00b5d3"
DIGEST = "552965940dc5ea1c50c9227d1b6b0e1c1db4de372bcf990e255bfb622639c867"
CONFIRM = [("791", 7166, 384), ("791", 8958, 384), ("324", 6268, 512),
           ("324", 16252, 256), ("324", 11644, 128), ("324", 19964, 384)]


def reference(path):
    """Require the exact MIT upstream file, supplied separately, with no imports from its checkout."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"Expected ckchmod/pherc1667-bands at {COMMIT}")
    name = "ckchmod_pinned_bands"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None:
        raise ValueError("Expected a Python source path ending in .py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module


def preview(reader, z):
    """Fetch only one masked level-5 plane by exact ranges."""
    root = reader.scan.url(False)+"/5"
    shape = [(v+31)//32 for v in reader.scan.shape]
    meta = json.loads(reader._get(root+"/.zarray"))
    expected = dict(zarr_format=2, chunks=[128]*3, shape=shape, dtype="|u1",
                    order="C", filters=None, compressor=None, fill_value=0, dimension_separator="/")
    if meta != expected or not 0 <= z < shape[0]:
        raise ValueError("Unexpected level-5 grid or index")
    h, w = [(v+127)//128 for v in shape[1:]]
    result = np.zeros((h*128, w*128), np.uint8)
    offset = z%128*16384
    for i in range(h):
        for j in range(w):
            payload = reader._get(f"{root}/{z//128}/{i}/{j}",
                                  (offset, offset+16384, 128**3), optional=True)
            if payload is not None:
                result[128*i:128*i+128, 128*j:128*j+128] = np.frombuffer(payload, "u1").reshape(128, 128)
    return result[:shape[1], :shape[2]]


def previews(reader, band, padding=0):
    a, b = band
    p, q = a//32-1-padding, (b+31)//32+padding
    if 32*(p+1) > a-32*padding or 32*q < b+32*padding or padding < 0:
        raise ValueError("A coarse bin intersects the hidden slice range")
    return preview(reader, p), preview(reader, q)


def supports(ref, reader, key, band, sensitivity=True):
    if ref.Interval(*band).flanks != (band[0]//32-1, (band[1]+31)//32):
        raise ValueError("Upstream flank convention differs")
    result = {}
    for padding in ([0, 2] if sensitivity else [0]):
        pair = previews(reader, band, padding)
        for wide, name in [(False, "default"), (True, "wide")]:
            tag = name+("_buffer" if padding else "")
            result[tag] = ref.interior(*pair, ref.SCANS[key], wide=wide)
    return result


def baseline(ref, key, masks, y, x, current, raw):
    return {name: ref.recover(current, raw, ref.SCANS[key], ref.project(mask, y*128, x*128, 128, 128))[0]
            for name, mask in masks.items()}


def facts(out, truth, active):
    good = (out == truth) & (truth > 0)
    return Counter(exact=int(good.sum()), incorrect=int(((out != truth) & (out > 0)).sum()),
                   false_tiles=int((tiles(out) & ~active).sum()),
                   missed_tiles=int((~tiles(out) & active).sum()),
                   incorrect_gate=int(((out >= 64) & (truth < 64)).sum()))


def compare(ref, key, start, width, coords, reader, prefix):
    band = start, start+width
    masks = supports(ref, reader, key, band)
    n, tallies = Counter(), {}
    for _, y, x in coords:
        raw = reader.read(True, y, x, *band)
        blank = np.zeros_like(raw, dtype="u1")
        controls = flanks(reader, y, x, band)
        ours, _ = guarded(reader, y, x, band, controls, blank, raw)
        pred = baseline(ref, key, masks, y, x, blank, raw)
        pred["guard"] = ours
        pred["union"] = np.maximum(ours, pred["default"])
        pred["wide_union"] = np.maximum(ours, pred["wide"])
        pred["both"] = np.minimum(ours, pred["default"])
        # Only now request the native target.
        truth = reader.read(False, y, x, *band)
        active = tiles(truth)
        n.update(positives=int(np.count_nonzero(truth)), voxels=truth.size,
                 empty_tiles=int((~active).sum()), columns=1)
        for name, data in pred.items():
            tallies.setdefault(name, Counter()).update(facts(data, truth, active))
        del pred, raw, blank, ours, data, truth
    print(prefix, key, start, {k: v["incorrect"] for k,v in tallies.items()}, flush=True)
    return dict(trial=prefix, scan=key, start=start, width=width, counts=n, methods=tallies)



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bands", type=Path, required=True, help="Local path to pinned upstream bands.py")
    cli.add_argument("--margins", type=Path, required=True)
    cli.add_argument("--confirmation", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    ref = reference(args.bands)
    rows = []
    for key in SCANS:
        r = Reader(SCANS[key], args.margins, args.offline)
        for i, (a, w) in enumerate(zip(STARTS[key], WIDTHS[key], strict=True)):
            rows.append(compare(ref, key, a, w, locations(r, a, i), r, "margins"))
        r = Reader(SCANS[key], args.confirmation, args.offline)
        cy, cx = (n//256 for n in r.scan.shape[1:])
        dy, dx = (round(c*.53) for c in (cy, cx))
        pts = [("", cy, cx)] + [("",cy+i*dy,cx+j*dx) for i in (-1,1) for j in (-1,1)]
        for k, a, w in CONFIRM:
            if k == key:
                rows.append(compare(ref, key, a, w, pts, r, "confirm"))
    args.out.write_text(json.dumps(dict(commit=COMMIT, blocks=rows), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
