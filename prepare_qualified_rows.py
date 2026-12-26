"""Prepare the four nearest-vertex caches used by qualified_panel.py. Offline by default."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from overlay_compare import reference
from surfaces import surface_row
from trace_core import CONTROL, Readers, SCANS, geometry
from trace_sample import sample_grid

SEGMENT = "20231122192640"
SCAN = SCANS["324"]
HEIGHTS = (2710, 2800, 2755, 3516)


def prepare(cache, ref, *, offline=True):
    readers = Readers(cache, offline)
    version = None
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            for z in HEIGHTS:
                grid = []
                for row in range(z - 1, z + 2):
                    audit = {}
                    xyz = surface_row(SEGMENT, SCAN.volume, row, cache, offline=offline, audit=audit)
                    if xyz.shape != (7686, 3) or (version is not None and version != audit["etag"]):
                        raise ValueError("Unexpected VCPS dimensions or changed surface version")
                    version = audit["etag"]
                    grid.append(xyz)
                _, _, positions = geometry(np.stack(grid), slice(None))
                control = z == 3516
                band = CONTROL["324", 1] if control else SCAN.gaps[1]
                if not band[0] <= z - 4 < z + 5 <= band[1]:
                    raise ValueError("Nine-plane span outside the declared interval")
                trace = dict(scan="324", segment=SEGMENT, band=band, z=z, stop=z + 1)
                # Reuse the ordinary profile reader. Deliberately leave raster-only
                # neighbors outside this vertex-based cache selection.
                sample_grid(readers, ref, pool, trace, positions, control)
                print(f"Prepared row {z}", flush=True)
        readers.versions()
        if offline and any(r.stats["requests"] for r in readers.created):
            raise RuntimeError("Unexpected request during offline check")
    finally:
        readers.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--bands", required=True, type=Path, help="Pinned overlay bands.py")
    cli.add_argument("--fetch", action="store_true", help="Allow the standard reader to fill the cache")
    args = cli.parse_args()
    prepare(args.cache, reference(args.bands), offline=not args.fetch)


if __name__ == "__main__":
    main()
