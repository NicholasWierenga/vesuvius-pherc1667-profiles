# Read the TIFF profiles with Vesuvius 0.2.4

Run this check on a private bundle made by `traces.py --tifxyz`. The helper loads all 28 extra channels using the public [Vesuvius 0.2.4 wheel](https://pypi.org/project/vesuvius/0.2.4/#files). It preserves all stored samples, including unsupported zeros. Keep the files and returned arrays private under the [EduceLab-Scrolls terms](https://dl.ash2txt.org/LICENSE.txt).

## Reproduce

Use the project's Python environment with NumPy, tifffile and Zarr. Supply the official Python wheel separately. These commands save the wheel outside the source tree, verify it in the helper before import, and print aggregate results.

```sh
python -m pip download --only-binary=:all: --no-deps --dest .. vesuvius==0.2.4
python tifxyz_consumer.py --wheel ../vesuvius-0.2.4-py3-none-any.whl --bundle ../strip --bundle ../example
```

The helper pins wheel SHA-256 `d251c81b7b5e0bc1cc91589e9fdb6d795f71c4898161fa3b80e9fe52d27539a1`. It imports two unchanged Python modules from the archive in an isolated namespace, without installing the package, starting data services or invoking model code. The modules match the [Villa reader](https://github.com/ScrollPrize/villa/blob/c2449218ef4cc14ee0ea11a8e4b7e47c4e5cf2e0/vesuvius/src/vesuvius/tifxyz/reader.py) and [types](https://github.com/ScrollPrize/villa/blob/c2449218ef4cc14ee0ea11a8e4b7e47c4e5cf2e0/vesuvius/src/vesuvius/tifxyz/types.py) byte for byte at that [MIT-licensed revision](https://github.com/ScrollPrize/villa/blob/c2449218ef4cc14ee0ea11a8e4b7e47c4e5cf2e0/LICENSE). [Villa later migrated TIFF reading to vc_reader](https://github.com/ScrollPrize/villa/commit/baf5e605bb42a3d55a62b7c5c728e0908137225c). The compatibility result applies only to the pinned Python reader. It does not establish support in the later C++ reader or VC3D.

To run the optional upstream-reader fixture, set the environment variable `VESUVIUS_WHEEL` to the local wheel path before running `python -m pytest -q test_tifxyz_consumer.py`.

## Use the arrays

```python
from pathlib import Path
from tifxyz_consumer import load_reader, read_profiles

reader = load_reader("../vesuvius-0.2.4-py3-none-any.whl")
for folder in Path("../example").glob("*.tifxyz"):
    p = read_profiles(reader, folder)
    keep = p.oriented & (p.complete != 0)
    print(int(keep.sum()))
    # All three arrays have shape (9, rows, columns).
    center = p.ct[4, keep]
    plus_one = p.ct[5, keep]
    source = p.provenance[5, keep]
```

The native TIFFs use column tangent × row tangent. The reader computes row tangent × column tangent. The helper reverses CT, provenance and tile validity together. Offsets −4, 0 and +4 in reader order therefore come from `d08`, `d04` and `d00`, respectively. The samples remain at the original writer's nearest voxels. The helper never resamples CT or changes the bundle. No face of the papyrus is inferred. Use the companion Zarr's `nearest_zyx` in reverse offset order for exact integer locations. Recomputing them from float32 TIFF geometry can change rounding.

The audit checks the reader's stored ZYX coordinates against float32 copies of the Zarr XYZ coordinates, verifies absolute Z, and checks the reader's scale in row and column intervals per native voxel. The physical pitch comes from the trace metadata. Each normal offset is in native voxels. Use `p.oriented` for the interior where the reader defines a normal. Use `p.complete` for nine supported CT slots. Geometry alone says nothing about CT support. Provenance 0 means unresolved. A supported CT value of 0 is valid.

## Observed on two 9 × 192 grids at 3.24 µm

| Check | strip | example |
|---|---:|---:|
| Geometric quads accepted | 1,528 | 1,528 |
| Reader-defined normals | 1,330 | 1,330 |
| Boundary normals undefined | 398 | 398 |
| Minimum cosine after reversal | 0.999999992 | 0.999999982 |
| Complete profiles | 1,728 | 1,514 |
| Complete with a reader-defined normal | 1,330 | 1,171 |
| Unresolved slots | 0 | 1,922 |
| Supported zero values | 527 | 705 |

All 15,552 slots per grid matched the companion Zarr exactly after reversing all three arrays back. Both completion masks matched. This verifies format compatibility and orientation on existing data. The companion arrays share a producer, so their agreement cannot validate the missing CT mask.

For [quick exports](QUICK.md), the per-slot check flags are in the companion Zarr. Code 3 alone does not show whether a native check ran. Pair the reversed reader arrays with `group["normal/guard_checked"][:][::-1]`. See the [two complete consumer checks](evidence/consumer.json).
