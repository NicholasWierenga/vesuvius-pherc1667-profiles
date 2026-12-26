"""Compare isolated calibration bins with disjoint 2×2×2 pooling hypotheses."""
import argparse
import json
from pathlib import Path

import numpy as np

from remote import SCANS, Reader
from overlay_compare import preview


def pool(data, rounded):
    for _ in range(5):
        d, h, w = data.shape
        avg = data.reshape(d//2,2,h//2,2,w//2,2).mean((1,3,5))
        data = (np.rint(avg) if rounded else np.floor(avg)).astype("u1")
    return data[0]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    for key, starts in [("791", [4128,4160,4640,4672]), ("324", [1664,2336,11008,19264])]:
        r = Reader(SCANS[key], args.cache, args.offline)
        c = r.scan.shape[1]//256
        errors = {}
        for a in starts:
            m = r.read(False,c,c,a,a+32)
            p = preview(r,a//32)[4*c:4*c+4,4*c:4*c+4]
            for tag, guess in [("recursive_round",pool(m,True)), ("recursive_floor",pool(m,False)),
                               ("rounded_mean", np.rint(m.reshape(32,4,32,4,32).mean((0,2,4))))]:
                errors[tag] = errors.get(tag,0) + int(np.count_nonzero(p != guess))
        print(key, json.dumps(dict(bins=64, differences=errors)))


if __name__ == "__main__":
    main()
