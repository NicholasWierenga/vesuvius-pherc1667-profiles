# Project surface profiles with Villa's native CPU reducer

Use this optional step to turn an ordered `profiles.zarr` into three row-by-column CT composites per segment and direction. The output retains missing values, the number of supported sample slots and the number of distinct native voxels. Its row and column indices stay aligned with the input surface. This is useful for inspecting layer summaries or choosing a mask for subsequent processing.

A byte of zero can be a measured intensity or a missing sample. In the six native rows, five **fully supported axial profiles** had nine zero-valued measurements each. Separately, 2,511 axial sites had no supported measurements. An ordinary zero-filled maximum assigns the same result to these two cases. The adapter retains a finite zero for the first and returns NaN for the second.

## Run privately

Use the profile sampler's Python environment with NumPy and Zarr 3. A C++20 compiler and standard library are required. Tested on 64-bit Windows with MinGW-w64 GCC 16.1.0. The build uses a GNU-style driver, `-std=c++20 -O2`, and static linking on Windows. Use `--compiler` for a driver path. A recent GCC or Clang on Linux or macOS should suffice but was not tested. MSVC's `cl.exe` command syntax is unsupported. No CUDA, full Villa build, vc_reader Python wheel or model weights are needed.

Starting in this module's directory, choose fresh destinations. The first command retrieves and verifies only three public [Villa](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) source files and the upstream MIT license. Skip it if you have that checkout and point `--villa` at its root. The projection command runs offline.

```sh
python get_vc_reader.py --out ../villa-cpu
python vc_project.py --villa ../villa-cpu --profiles ../six/profiles.zarr --out ../six-projections.zarr --report ../six-scores.json
```

For a strip, replace the input with the strip's `profiles.zarr`. Choose `--min-valid 1` to expose available partial profiles with their support counts. Default `--min-valid 9` excludes partial profiles. Default `--weight slots` counts each ordered offset. With `--weight voxels`, each distinct measured ZYX address gets one vote, and the minimum applies to that count. For this mode the threshold of nine therefore requires nine distinct measured voxels. A duplicate position with conflicting CT values raises an error.

Omit `--out` to compute only aggregate statistics. The program compiles a temporary local executable from verified upstream code and the small binary adapter `vc_layers.cpp`. It exchanges in-memory float32 layers over local process pipes. Use `--scratch` to choose an existing private temporary directory where compiled programs can run. Run `python -m pytest -q test_vc_project.py` with the `VILLA_ROOT` environment variable set to the pinned Villa checkout to include native tests. If required, set `CXX` to a compiler path. Without `VILLA_ROOT`, only the pure Python checks run.

## Use in a local pipeline

```python
import numpy as np
import zarr

with zarr.config.set({"array.read_missing_chunks": False}):
    grid = zarr.open_group("../six-projections.zarr", mode="r")
    normal = grid["20231122192640"]["normal"]
    mean = normal["mean"][:]
    usable = normal["valid"][:].astype(bool)
    independent_addresses = normal["distinct_voxels"][:]
    assert np.array_equal(usable, np.isfinite(mean))
```

Each segment has `axial` and `normal` subgroups. The float32 arrays `mean`, `max` and `median` use the masked 0–255 scale. Three uint8 arrays record `supported_slots`, `distinct_voxels` and `valid`. The first two counts are independent of the selected policy. Segment attributes give the native starting Z, exclusive stop, column bounds and voxel pitch. The ordered UV columns generally have nonuniform physical spacing. The output is a local Zarr v2 analysis grid. It makes no registration or uniform surface pixel-size claim.

## Evidence and comparison

[Six-row aggregate and per-trace counts](evidence/vc_six.json) · [Selected-strip counts](evidence/vc_strip.json)

The adapter invokes the actual [C++ layer reduction](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/composite/reduce.cpp#L14-L23). Its [native rules](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/composite/reducer.hpp#L28-L36) skip NaNs and retain zero at the default cutoff. A pixel without surviving layers returns NaN. For an even count [median selects the upper middle value](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/composite/reducer.hpp#L70-L87). The adapter supplies the previously sampled CT layers directly. It performs no volume resampling or inference.

Before reduction, each depth requires both nonzero provenance and a nonempty aligned 8 × 8 XY tile. Disallowed depths become NaN. The same CPU implementation processes four alternatives together on identical sites. All outputs are checked against independent NumPy arithmetic before applying the minimum count. Any written arrays are read back and checked exactly, including NaNs.

| Measurement | Six axial rows | Six normal rows | Selected strip, normal |
|---|---:|---:|---:|
| Requested sites | 35,149 | 35,149 | 1,728 |
| Complete, nine supported slots | 32,638 | 32,620 | 1,514 |
| Partially supported | 0 | 37 | 2 |
| No support, falsely numeric under zero filling | 2,511 | 2,492 | 212 |
| Partial means changed by zero filling | 0 | 37 | 2 |
| Complete means changed by dropping every zero | 4,694 | 6,072 | 376 |
| Complete upper medians changed by dropping every zero | 4,506 | 5,612 | 350 |
| Complete profiles with repeated voxel addresses | 0 | 12,997 | 612 |
| Complete means changed by counting each voxel once | 0 | 12,976 | 612 |

The missing-depth comparison uses the mean of available supported slots before the default nine-slot requirement. Omitting all zero values is equivalent here to an intensity cutoff of 1. A change includes losing a numeric result altogether. Both zero filling and dropping every zero are diagnostic alternatives, with no claim that other users or Villa always choose them. For complete profiles, zero filling already matches the supported-slot calculation. A support-aware NumPy projection is numerically equivalent when it follows the same median convention. Counting repeated positions once answers a different weighting question. This sensitivity does not establish that either weighting improves downstream recognition.

The six midpoint traces have 32 repeated rounded centers and the surface-normal offsets can revisit native voxels. The strip uses segment `20231122192640`, native Z [2751, 2760), ordered columns [6178, 6370). It was deliberately selected after the coverage study and overlaps the full-row sample. Do not pool these results. None of the real gaps has an intact masked reference. The counts describe preprocessing effects on the supplied profiles. They cannot prove a missing mask, papyrus identity or improved ink detection.

## Source and privacy

Data used for these measurements were obtained from **EduceLab-Scrolls**, © EduceLab / The University of Kentucky. Parsons, Parker, Chapman, Hayashida and Seales (2023), [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt) and keep source files, profile stores, coordinate arrays, projected CT and any derived images private. Only original software and non-reconstructive counts belong in a public release. The separately fetched upstream files remain under [Villa's MIT license](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/LICENSE). Codex AI agents authored and tested this adapter. No human review or external adoption is claimed.
