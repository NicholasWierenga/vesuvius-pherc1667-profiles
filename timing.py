"""Time two individual global-coordinate lookups against a calibrated direct read."""
from pathlib import Path
from time import perf_counter
import argparse
import json

from remote import Reader, SCANS
from sample import sample


def run(cache):
    scan = SCANS["791"]
    results = []
    for location, x in [("center", 13), ("edge", 25)]:
        pt = (4414, 13*128+64, x*128+64)
        reference = None
        for mode in ("direct", "guarded"):
            for state in ("cold", "warm"):
                t = perf_counter()
                reader = Reader(scan, cache/mode/location)
                if mode == "direct":
                    u = reader.read(True, 13, x, pt[0], pt[0]+1)
                    reference = int(scan.window(u)[0, 64, 64])
                    status = "direct"
                else:
                    answer, = sample(reader, [pt])
                    if answer["abstained"]:
                        status = "abstained"
                    elif answer["ct_uint8"] == reference:
                        status = "matched"
                    else:
                        status = "different"
                elapsed = perf_counter()-t
                results.append(dict(location=location, mode=mode, cache=state, status=status,
                                    seconds=round(elapsed, 4), **reader.stats))
                reader.session.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="New private directory")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=False)
    print(json.dumps(run(args.cache), indent=2))
