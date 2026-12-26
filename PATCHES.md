# PHerc.1667 • Recover masked CT patches

Read a local patch through any of five blank bands in the two 2023 EduceLab-Scrolls volumes. The tool checks the grid and intensity scale against intact planes on **both sides** and tests neighboring tiles. It reads the same acquisition at the same indices and writes a positioned uint8 OME-Zarr crop. It never changes the source volumes or interpolates CT.

[Villa issue #3146](https://github.com/ScrollPrize/villa/issues/3146) identified the bands and the intact originals. A chunk-only fix would miss the first two or four blank planes and include live planes at the other end. This tool measures the repair in slices, checks each requested column and leaves every plane with surviving signal alone.

![Aggregate comparison of coverage, incorrect bytes and recovered surface profiles](evidence/comparison.png)

**When to use it.** Use this for a downstream reader that expects masked 8-bit intensity, aligned XY validity tiles and explicit missing-data status. If you only need the original signal at a known interior point, reading the uint16 source directly is simpler. Applying the correct window to that source tied the tool at the accepted interior points.

**What the checks cost.** On a test of 80 columns deliberately concentrated near the margins, checking only the two flanks let through 206,146 incorrect bytes. Checking the surrounding 128 pixels as well removed every observed error but retained just 29.73% of the nonzero reference voxels. We chose the wider check on this test. On six fresh slabs the released rule matched **102,825,984 of 102,825,984 supplied bytes** and retained 79.0% of nonzero voxels. There the simpler check was also exact and retained 87.0%. A boundary can still move inward and back between the controls. Use provenance to identify abstentions.

[Margin test and fresh confirmation](evidence/replication.md) · [Initial trial and actual surface rows](evidence/tables.md) · [Methods and sources](METHODS.md)

## Try a private crop

First read the [data terms](https://dl.ash2txt.org/LICENSE.txt). Access the sources only if authorized. Keep downloaded ranges, VCPS coordinates, crops, images and their derived data private. The repository contains code and aggregate measurements only.

Use a Python 3.12 environment from this directory. The example paths keep data outside the checkout. CPU only.

```sh
python -m pip install -r requirements.txt
python repair.py --scan 791 --yx 13 13 --cache ../private-cache --out ../center.zarr
```

This example reads about 18 MB on a cold cache. It produced a 392 × 128 × 128 crop with 384 restored planes and four original masked context planes per side. Use a new output path for each invocation. For the short gap in the finer scan, or for a small window spanning two XY chunks, run one of these.

```sh
python repair.py --scan 324 --gap 3 --yx 31 31 --cache ../private-cache --out ../fine.zarr
python repair.py --scan 791 --yx 13 13 --size 1 2 --z 4408 4424 --cache ../private-cache --out ../pair.zarr
```

**Place a patch on a published surface.** Pick a native Volume Cartographer segment and a slice that crosses the gap. The command finds the 128 × 128 chunk containing the most distinct rounded trace points. Add `--point 100` to choose a particular zero-based vertex in the ordered row. The default radius is four slices either side.

```sh
python surface_crop.py --scan 791 --segment 20240304141531 --slice 4414 --cache ../private-cache --out ../trace.zarr
python surface_crop.py --scan 324 --segment 20231111135340 --slice 11196 --cache ../private-cache --out ../fine-trace.zarr
```

The first trace example produced a 9 × 128 × 128 patch covering 132 trace positions. The second covered 71. These are native ordered segmentations, without cross-scan registration.

## Select a region

All ranges are zero-based, with exclusive stops. `--yx` is the top-left **chunk** index in Y X order. Divide pixel coordinates by 128 and round down. `--size` gives counts of complete XY chunks, default 1 1. `--z` uses absolute level-0 slice indices. Choose one gap at a time with up to four context planes on either side. Each column is checked independently.

| Scan | Acquisition | Gap | Blank Z range at center | Planes | Center Y X |
|---|---|---:|---|---:|---|
| 791 · 7.91 µm | 20231117161658 | 1 | [4222, 4606) | 384 | 13 13 |
| 324 · 3.24 µm | 20231107190228 | 1 | [1788, 2300) | 512 | 31 31 |
| 324 | 20231107190228 | 2 | [2428, 2812) | 384 | 31 31 |
| 324 | 20231107190228 | 3 | [11132, 11260) | 128 | 31 31 |
| 324 | 20231107190228 | 4 | [19324, 19580) | 256 | 31 31 |

## Read the patch

The local Zarr v2 group contains level `0` in ZYX order and an equally shaped `provenance` array. It uses uncompressed chunks of up to 128 × 128 × 128 (short patches use their actual Z depth), slash separators and a single NGFF 0.4 scale with physical translation in µm. The local voxel at index zero maps to `origin_zyx` in the masked grid. Subtract this origin from global coordinates in readers that ignore NGFF transforms.

```python
import numpy as np
import zarr

crop = zarr.open_group("../center.zarr", mode="r")
audit = crop.attrs["pherc1667"]
local = tuple(np.array([4414, 1700, 1700]) - audit["origin_zyx"])
if not all(0 <= i < n for i, n in zip(local, crop["0"].shape)):
    raise IndexError("Outside this crop")
if crop["provenance"][local] == 2:
    sample = crop["0"][local]  # real donor CT, possibly zero after windowing
```

| Code | Meaning at this voxel |
|---:|---|
| 0 | Unresolved. Exclude it from sampling. |
| 1 | Original masked plane retained verbatim, including zeros. |
| 2 | Original 16-bit measurements converted into the masked intensity window. |

Provenance records the data source. It does not identify papyrus. Keep legitimate windowed zeros. The guard can supply only part of a 128 × 128 plane. It checks every 8 × 8 tile against its entire square neighborhood out to 16 tiles in each direction, including corners. A neighboring tile must have signal on each side of the gap and complete agreement with the calibrated donor in all eight flank planes. An unknown neighbor blocks the tile. The audit includes source URLs, ETags, alignment checks, the window, origin and per-column counts. For in-memory use, call `repair.patch(reader, y, x, band, start, stop)` with a `remote.Reader` and a tuple from `reader.scan.gaps`.

Exit status 2 with a completed crop and a nonzero unresolved count (including partially supplied planes) means the tool abstained in part of the requested area. Inspect provenance. Invalid CLI arguments can also return 2 without a crop. Unavailable original bytes, changed versions and malformed responses abort the export before publication of a local crop. Reusing a cache reuses a snapshot, including confirmed missing masked chunks. Choose a fresh cache to check for upstream repairs. `repair.py --offline` requires all exact ranges to have been cached. The same option is available in both coordinate commands and all data checks except the cold timing experiment.

## Sample global coordinates

For individual positions use a CSV with header `z,y,x` and one global voxel coordinate per row. Example grid points are given below. Coordinates must be inside a known band on the chosen 2023 grid. Perform any cross-scan registration first.

```csv
z,y,x
4414,1728,1728
4414,1728,3264
```

```sh
python sample.py --scan 791 --points ../voxels.csv --cache ../private-cache --out ../voxel-samples.csv
```

The command rounds with NumPy `rint`, keeps input order and returns the intensity, provenance, aligned tile validity, abstention flag and ≥64 intensity proxy. A declined point has blank intensity and threshold fields. The example produced one accepted site and one abstention (exit 2). In Python use `sample.sample(reader, points_zyx)`.

A single cold lookup at the first site took 2.73 s and 3.58 MB with all checks. A calibrated direct plane read matched it and took 0.55 s and 39 kB. Those are single machine observations using a fresh cache and the same metadata validation. Run `python timing.py --cache ../new-timing-cache` to measure both sites locally. Dense crops share neighboring controls via the cache.

## What the surface check shows

At the midpoint of each of six native segment intersections, the test selected the eight most densely sampled XY chunks. This gave 4,266 sites among 35,149 positions across three real gaps. A usable profile requires a nonempty aligned 8 × 8 XY tile on all nine axial slices. The masked input supplied zero such profiles. The released command supplied 4,199 (98.4%), with 4,130 nonzero centers. All 67 abstentions were on segment 20240304161941. Direct and windowed originals each supplied 4,266. There is no surviving reference mask inside the real gaps.

On 4,276 intact control sites, the original's default full-range normalization disagreed with the masked reference at a 0.25 cutoff in 1,040 cases. Windowing alone and the released tool both agreed at every site. Five of the six control rows share Z ranges with two slabs in the first benchmark. The [replication plan](REPLICATION.md) describes how subsequent tests avoided that overlap. This is a compatibility check for workflows using a fixed intensity gate. It does not establish better ink detection, correct segmentation or validity at untested locations. No model or ink labels were used.

## Reproduce the evidence

```sh
python -m pytest -q
python calibrate.py --cache ../repro-cache
python validate.py --cache ../repro-cache --out ../repro-cache/blind.json
python replicate.py --original --cache ../repro-cache --offline --out ../repro-cache/extra.json
python replicate.py --stress --cache ../repro-cache --out ../repro-cache/stress.json
python replicate.py --cache ../repro-cache --out ../repro-cache/margins.json
python replicate.py --confirm --cache ../repro-cache --out ../repro-cache/confirm.json
python live.py --cache ../repro-cache --out ../repro-cache/guarded.json
python report.py --input ../repro-cache --check --out ../repro-report
```

The tests are synthetic and offline. The full benchmark uses up to three workers and about 3 GB of HTTP response bodies combined on cold caches. Allow 4 GB of memory and 4 GB of disk for the checks, plus package installation and any additional crops. `--check` compares measured results against the recorded JSON, ignoring cache and HTTP counters. To rebuild the chart and tables from the bundled counts alone, run `python report.py --out ../report`.

## Credit and scope

Data used for these experiments came from **EduceLab-Scrolls**, © EduceLab / The University of Kentucky. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). See the [data and citation terms](https://scrollprize.org/data#how-to-cite). The [MIT license](LICENSE) covers original software and documentation only. It grants no rights to the scans or segmentations.

Codex AI agents developed the implementation, selected validation intervals, ran the experiments and prepared this report. No human technical review, upstream endorsement, user adoption or prize award is claimed.
