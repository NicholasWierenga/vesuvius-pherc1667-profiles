"""Stress the actual STOS tile check on a local guard-only partial patch.

Sweep quarter-, half- and three-quarter-voxel XY translations at tile boundaries.
Values come from the real 9x128x128 patch. STOS combines occupancy flags,
not CT intensities. This is a manufactured coordinate test, not label data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from staged_patch import StagedPatch
from stos_check import load_gate, VILLA


def check(scope, patch, phase=.5, stride=16):
    if patch.ct.shape != (9,128,128) or patch.ct.dtype != np.uint8:
        raise ValueError("Use a nine-plane uint8 patch exactly 128x128 in XY")
    if (patch.origin[1:] % 8).any():
        raise ValueError("Need a native tile-aligned patch")
    # Identity 9^3 views with XY origin at [3+phase,3+phase] relative to each
    # local 16x16 tile pair. STOS uses x,y,z transform order.
    theta = np.diag([8/15,8/15,1]).astype("f4")
    delta = 2*(phase-0.5)/15
    theta = np.column_stack((theta,np.asarray([delta,delta,0],"f4")))
    view = np.indices((9,9,9)).reshape(3,-1).T
    idx = np.arange(len(view))
    scope.update(volume=patch, self=SimpleNamespace(view_side=9,
                 papyrus_threshold=scope["PAPYRUS_THRESHOLD"]),
                 theta_34=SimpleNamespace(numpy=lambda: theta))
    totals = dict(phase=phase,stride=stride,sites=0,raw_staged_mismatch=0,eligible_tiles=0,nearest_gate=0,
                  gated=0,neighbor_veto=0,lost_or_added_by_adapter=0)
    for y in range(0,113,stride):
        for x in range(0,113,stride):
            start = patch.origin + [0,y,x]
            bbox = tuple(np.r_[start,start+[9,16,16]])
            native = view + start + np.array([0.,3+phase,3+phase])
            raw = patch.ct[:,y:y+16,x:x+16]
            scope.update(bbox=bbox,raw_np_DHW=raw)
            tests = {}
            for category in ("air","no_ink"):
                scope.update(label_set=SimpleNamespace(
                    category_N=np.full(len(view),scope["CATEGORY_INDEX"][category]),
                    points_zyx_N3=native))
                for staged in (False,True):
                    scope.update(all_staged=staged)
                    tests[category,staged] = scope["_check_valid"](idx,view.astype("f4"))
                totals["raw_staged_mismatch"] += int(np.count_nonzero(
                    tests[category,True] != tests[category,False]))
            nearest = patch.read_voxels(*np.rint(native).astype("i8").T) >= 64
            eligible = tests["air",True]
            gate = tests["no_ink",True]
            totals["sites"] += len(view)
            totals["nearest_gate"] += int(nearest.sum())
            totals["gated"] += int(gate.sum())
            totals["eligible_tiles"] += int(eligible.sum())
            totals["neighbor_veto"] += int((nearest & ~gate).sum())
            totals["lost_or_added_by_adapter"] += int(((eligible & nearest) != gate).sum())
    if totals["raw_staged_mismatch"] or totals["lost_or_added_by_adapter"]:
        raise RuntimeError("Unexpected discrepancy in the STOS eligibility adapters")
    return totals


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--crop", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists() or not args.out.parent.is_dir():
        cli.error("Choose a new output file in an existing folder")
    scope = load_gate(args.data)
    patch = StagedPatch.from_crop(args.crop)
    result = dict(villa=VILLA,initial=check(scope,patch),exploratory=[
        check(scope,patch,phase=phase,stride=8) for phase in (.25,.5,.75)])
    print(result)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
