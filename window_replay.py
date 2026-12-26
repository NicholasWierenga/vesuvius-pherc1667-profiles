"""Offline replay of the two native strips. Keep intermediate exports private."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path

import numpy as np

from endpoint_audit import check, PIN
from qualified_window import export
from qualified_reader import read_qualified


def run(args):
    if len(args.bundle) != 2:
        raise ValueError("Supply two strips in order")
    args.out.mkdir(mode=0o700)
    rows = []
    for directory, start in zip(args.bundle, (0, 6178), strict=True):
        for halo in (False, True):
            baseline = None
            for mode in ("bicubic", "linear", "rayguard"):
                pair = []
                for quick in (True, False):
                    result = args.out / f"{start}-{mode}-{int(halo)}-{'quick' if quick else 'dense'}"
                    options = Namespace(out=result, segment="20231122192640", cache=args.cache,
                                        bands=args.bands, mode=mode, native_halo=halo,
                                        quick=quick, bundle=directory, fetch=False)
                    outcome = export(options)
                    manifest = json.loads((result/"manifest.json").read_text(encoding="utf-8"))
                    src = manifest["source"]
                    if (src["columns"] != [start,start+192] or src["z"]!=2751 or src["stop"]!=2760):
                        raise ValueError("Unexpected strip selection")
                    window = read_qualified(result)
                    pair.append((result, outcome, window.status == 4, manifest))
                root, counts, mask, meta = pair[0]
                other, ref, mask2, _ = pair[1]
                if ref != counts or not np.array_equal(mask,mask2):
                    raise RuntimeError("Quick and dense status differ")
                for name in ["layers.tif","status.tif","window.tif","rays.npz"]:
                    if (root/name).read_bytes() != (other/name).read_bytes():
                        raise RuntimeError(f"Quick and dense exports disagree for {name}")
                if mode == "bicubic":
                    baseline = mask
                row = dict(start=start, results=counts, quick=meta["reader"], audit=check(root),
                           gained=int((mask & ~baseline).sum()), lost=int((baseline & ~mask).sum()),
                           frame_change=meta.get("frame_change"), identical=True)
                rows.append(row)
                print(start,halo,mode,counts["qualified"],row["audit"]["rounded_vetoes"],flush=True)
    with (args.out/"summary.json").open("x",encoding="utf-8") as f:
        json.dump(dict(rayguard=PIN,rows=rows),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("cache","bands","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--bundle",required=True,action="append",type=Path)
    run(parser.parse_args())
