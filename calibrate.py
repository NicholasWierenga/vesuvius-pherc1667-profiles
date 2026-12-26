"""Reconstruct the intensity window from surviving, unclipped control pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from remote import SCANS, Reader
from repair import flanks


def fit(controls, radius=8):
    """Estimate floor quantization via a half-bin correction, test integer endpoints."""
    masked, original = [np.concatenate(batch).ravel() for batch in zip(*controls)]
    ok = (masked > 0) & (masked < 255)
    x = original[ok].astype("i8")
    y = masked[ok].astype("i8")
    m, c = np.polyfit(x, y+.5, 1)
    low, high = round(-c/m), round((255-c)/m)
    # The extrema within each output bin suffice to check the linear inequalities.
    left = np.full(256, 65536)
    right = np.full(256, -1)
    np.minimum.at(left, y, x)
    np.maximum.at(right, y, x)
    bins = np.flatnonzero(right >= 0)
    answers = []
    for a in range(low-radius, low+radius+1):
        for b in range(high-radius, high+radius+1):
            if (np.all((left[bins]-a)*255 >= bins*(b-a)) and
                    np.all((right[bins]-a)*255 < (bins+1)*(b-a))):
                answers.append([a, b])
    return dict(nonclipped=len(x), bins=len(bins), estimated=[low, high],
                search_radius=radius, exact=answers)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    for key, scan in SCANS.items():
        r = Reader(scan, args.cache, args.offline)
        c = scan.shape[1]//256
        controls = [pair for gap in scan.gaps for pair in flanks(r, c, c, gap)]
        stats = fit(controls)
        stats["all_mismatches"] = sum(int((scan.window(u) != m).sum()) for m, u in controls)
        print(key, json.dumps(stats))
        if [scan.low, scan.low+scan.width] not in stats["exact"] or stats["all_mismatches"]:
            raise SystemExit("Window no longer supported by center controls")


if __name__ == "__main__":
    main()
