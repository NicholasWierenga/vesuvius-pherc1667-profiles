# Check which CT points pass the Villa STOS gate

This example connects the local patch to the two volume operations used by [Villa's STOS point check](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/data.py#L1736-L1768). It exercises point eligibility on actual CT. The requested sites are public native segmentation vertices assigned a synthetic non-air category for this test. No stroke labels, cross-scan transforms, training or ink inferences enter the experiment. The label-transfer loss in [Villa #3146](https://github.com/ScrollPrize/villa/issues/3146) has not been independently measured.

Read the [data terms](https://dl.ash2txt.org/LICENSE.txt) first. Use only authorized sources and keep all data and derived outputs private. See the [EduceLab-Scrolls credit](README.md#credit-and-scope).

## Use an existing private patch

The adapter loads a bounded, dense native ZYX crop from repair.py. Sparse profile arrays cannot supply all 64 pixels of a native tile. Do not use profiles.zarr as a dense crop. It accepts global, level-0 ZYX coordinates. It checks the on-disk presence of chunks, rejects out-of-bounds voxel or tile requests and declines incomplete tiles. Missing or unresolved samples can have intensity zero. Check tile support before using the bytes.

```python
import numpy as np
from staged_patch import StagedPatch

patch = StagedPatch.from_crop("../gate-center.zarr")
z, y, x = np.array([[4414], [1728], [1728]])
ok = patch.tiles_nonzero(z, y // 8 * 8, x // 8 * 8)
native_bytes = patch.read_voxels(z, y, x)
non_air = ok & (native_bytes >= 64)  # aligned integer centers in this uint8 example
```

Only the point-query methods are supplied. A full STOS volume or training dataset requires other operations. For measured in-memory CT, instantiate StagedPatch(ct, origin_zyx, provenance).

## Compare the same sites

The six complete midpoint rows have 35,149 ordered requests. The identity-frame point test uses the upstream 8 × 8 validity tile and 0.25 papyrus threshold. The native nearest center was rounded once using floor(x + 0.5). Testing integer centers avoids a second rounding mismatch. In this frame, an accepted uint8 value is at least 64 and already guarantees its tile is nonempty.

| Source | Pass on actual gaps | Pass on simulated deletions | Extra / missed vs intact control |
|---|---:|---:|---:|
| Masked input or deletion | 0 | 0 | 0 / 22,256 |
| Original uint16 | 31,332 | 31,997 | 9,741 / 0 |
| Converted original | 18,549 | 22,256 | 0 / 0 |
| Existing default | 18,018 | 22,079 | 0 / 177 |
| Existing wide | 18,305 | 22,256 | 0 / 0 |
| Native guard | 17,951 | 22,138 | 0 / 118 |
| Default plus guard | 18,301 | 22,256 | 0 / 0 |

The combined rule accepted 283 more requests than default in real gaps. All the gain is on segment 20231122192640. Relative to wide it gained three sites and lost seven. On the controls all 35,149 decisions matched the intact reference for the combined, wide and converted-original paths. The real gaps lack a reference. Counts are requested sites, with repeated center coordinates. A positive result here does not establish the presence of papyrus or ink.

These are retrospective checks on the same locations as the profile study. They test integration and the effect of a fixed intensity window. They add no independent holdout.

## Reproduce privately

First read the [EduceLab-Scrolls terms](https://dl.ash2txt.org/LICENSE.txt). Use the environment and pinned overlay in the README. Supply [Villa data.py](https://raw.githubusercontent.com/ScrollPrize/villa/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/data.py) as a separate local file. The script requires SHA-256 `b0b02b26f477b187cf9c2e350e3f0214e643d0afde635adf8ddc9fae41562029` after CRLF normalization. No upstream code needs to be redistributed.

The following commands assume the pinned dependency is in `../overlay-ref` as in the README. Skip a trace_study.py run if the corresponding real or control ranges have already been cached. Use a fresh output path for each command.

```sh
python trace_study.py --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../real.json
python trace_study.py --bands ../overlay-ref/bands.py --cache ../trace-cache --controls --out ../controls.json
python repair.py --scan 791 --yx 13 13 --cache ../trace-cache --out ../gate-center.zarr
python stos_check.py --data ../data.py --bands ../overlay-ref/bands.py --cache ../trace-cache --crop ../gate-center.zarr --out ../point-counts.json
python repair.py --scan 791 --yx 17 21 --z 4410 4419 --cache ../trace-cache --out ../partial.zarr
python stos_boundary.py --data ../data.py --crop ../partial.zarr --out ../boundary-counts.json
```

[Point results](evidence/sts1.json) and [boundary results](evidence/boundaries.json) are aggregate measurements only.

The partial crop intentionally abstains on some tiles. A completed crop with exit code 2 is expected there. Both STOS scripts operate offline.

The compatibility harness checks the source digest and runs the unmodified bodies of `_check_valid`, `_points_valid_in_staged`, `_points_valid_in_raw` and `_raw_ct_threshold` with the constants from the pinned file. It provides the surrounding variables, including the transform's NumPy view. This avoids loading GPU, training and dataset dependencies. It does not launch the STOS training stack. The trace replay passes the nine central native planes to a strict adapter in a 128-voxel identity frame. Every requested tile and voxel must be inside those measured planes. A separate 128³ actual crop verified raw and staged agreement on all 32,768 tile centers for both tile-only and non-air checks.

## Check a boundary

On a partly supported guard-only crop, place artificial 9³ views across pairs of 8 × 8 tiles. Test fractional XY offsets using the upstream occupancy weighting. All intensity reads remain nearest native measurements. The initial half-voxel phase, 16-pixel stride, gave 46,656 sites and no differences between the point threshold alone and the complete non-air gate. Then vary phase at stride 8 to exercise every internal tile boundary in the crop.

| XY phase | Queries | Threshold only | Full non-air gate | Additional vetoes |
|---|---:|---:|---:|---:|
| 0.25 | 164,025 | 44,390 | 43,564 | 826 |
| 0.50 | 164,025 | 43,591 | 43,591 | 0 |
| 0.75 | 164,025 | 43,900 | 43,900 | 0 |

The staged adapter and raw-array path agreed on the measured uint8 parity cube and every manufactured boundary view. This does not establish parity on other frames or uint16. The quarter-phase result was 826 of 44,390 threshold passes vetoed, with the same phase applied along both XY axes. It followed a zero-veto pilot. The other two stride-eight phases gave zero vetoes. A nearest-byte pass by itself can miss an unsupported neighbor. These overlapping, exploratory tests establish a failure mode. They do not estimate its prevalence in the original stroke-label workflow. Keep all CT, coordinates and local crops private.
