# Render a checked CT window from a PHerc.1667 surface strip

A complete profile at a mesh vertex can leave an unsupported pixel between vertices. The optional CPU consumer checks each native interpolation footprint, tests whether nearby sampling rays keep a consistent local orientation and extracts a rectangular window that passes both checks at every depth. It reads a private A1 tifxyz bundle and the same CT cache. All rendering and checks run locally.

The [Villa CPU sampler](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader/src/cpp/grid/grid.cpp) runs through the [RayGuard comparison adapter](https://github.com/NicholasWierenga/vesuvius-rayguard/tree/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137/evidence/native). This executes the pinned grid and display kernels with an in-memory array and a serial worker. It has no GUI dependency. The VC3D application, its command-line renderer, CUDA and the full upstream volume loader were not exercised.

## Try it privately

Read the [EduceLab-Scrolls terms](https://dl.ash2txt.org/LICENSE.txt). Keep all local CT, meshes, sample addresses, layers and derived files private. Start with an authorized 9 × 192 strip, the full source cache used to create it, and the pinned `bands.py` dependency from the A1 README. These examples assume the consumer files are alongside `traces.py`, with Python 3.12 in a virtual environment and GNU g++ with C++20 support.

Use the [CPU setup for Bash or Windows PowerShell](RAY_INTEGRATION.md). It pins RayGuard at `87d7fd9214cfc2f396fa0edd2a9102c53b5ae137` and checks the native kernels. Keep the same shell and use the [two private strips](PROFILES.md#two-rectangular-examples) or a [quick strip](QUICK.md).

```sh
python qualified_window.py --bands ../overlay-ref/bands.py --cache ../trace-cache --bundle ../strip --segment 20231122192640 --mode rayguard --quick --out ../checked-rayguard
python qualified_reader.py ../checked-rayguard
```

Point `--bundle` to the original outer export directory with its manifest, matching Zarr, all 31 TIFFs and metadata. It requires the cached VCPS rows including tangent neighbors. Recreate any missing bundle components together in a fresh directory. The sparse `--quick` path checks the actual trilinear corner addresses and fails on a missing range. Add `--fetch` with `--quick` to retrieve missing CT only. The default dense export marks missing blocks and excludes affected rays. The examples below had all required blocks.

### Interpret a window

- `layers.tif` has nine uint8 display pages, with signed voxel offsets −4 through +4. These are samples along the local ray. Their raster axes differ from native VCPS point columns. The center page index is 4.
- `status.tif` gives a code per ray. Code 0 falls outside the rendered geometry. Code 1 lacks a native neighbor. Code 2 has incomplete CT support. Code 3 has all the CT samples but a local orientation warning. Code 4 passes nine-layer CT support, the continuous local orientation test and orientation at both float32 endpoints. The separate spacing screen is not a requirement here. Codes below 3 have zero-filled layers. A zero intensity at code 3 or 4 remains a valid measurement.
- `window.tif` is the maximum-area rectangle of status 4 rays, across all nine layers. If no ray qualifies, the exporter saves diagnostics, omits this file and returns 2. The rectangle is then null. Its row, column, height and width are in `manifest.json`. A maximum-area rectangle can be thin. Read its dimensions before using it.
- `rays.npz` preserves the actual level-0 XYZ centers, direction, offsets, valid geometry and local depth limits. RayGuard mode also records the original normals. Compute the global sample position at page k as `xyz + offsets[k] * direction`. Compute in float32, then widen before subtracting a crop origin. Reversing that order changed 629 of 344,232 tested display bytes across two frames. The manifest records native source IDs, versions, grid scale and the rendering mode.

```python
from pathlib import Path
import json, numpy as np, tifffile

out = Path("../checked-rayguard")
meta = json.loads((out / "manifest.json").read_text())
if meta["window_yxhw"] is None:
    raise SystemExit("No qualified rectangle")
y, x, h, w = meta["window_yxhw"]
status = tifffile.imread(out / "status.tif")
assert (status[y:y+h, x:x+w] == 4).all()
stack = tifffile.imread(out / "window.tif")
with np.load(out / "rays.npz") as rays:
    center_xyz = rays["xyz"][y:y+h, x:x+w]
    plus_four_xyz = center_xyz + np.float32(4) * rays["direction"][y:y+h, x:x+w]
```

The default `--mode bicubic` preserves Villa's ordinary geometry. `linear` changes both positions and directions. `rayguard` keeps the bicubic centers and limits rotations to 10°. The local triangle test cannot rule out distant collisions, wrong sheets, or errors in a segmentation. It does not detect ink.

## What changed on real inputs

Both examples use nine rows on segment 20231122192640 at Z 2751–2759, with nine depth samples per ray. The first strip begins at native column zero. The second was deliberately chosen after inspecting the midpoint benefits and is an illustration. Individual raster pixels are correlated. Counts are display rays, not unique CT voxels or areas of papyrus.

| Columns | Geometry | All nine supported | Also passes local orientation | Largest passing window H × W |
|---|---|---:|---:|---:|
| 0–191 | Bicubic | 10,644 | 6,759 | 4 × 115 |
| 0–191 | Linear | 10,644 | 9,956 | 12 × 277 |
| 0–191 | RayGuard | 10,644 | 9,963 | 12 × 289 |
| 6178–6369 | Bicubic | 23,354 | 11,792 | 24 × 24 |
| 6178–6369 | Linear | 23,355 | 19,773 | 22 × 100 |
| 6178–6369 | RayGuard | 23,353 | 19,168 | 12 × 304 |

On the selected strip, linear retained the most passing pixels. RayGuard gave the largest passing rectangle and, relative to the bicubic result, gained 7,377 rays and lost one. Linear gained 8,244 and lost 263 at the same pixel indices. Its sampling centers moved. Both original and corrected rays were checked at every offset. The NumPy sampler agreed with the native display on 917,946 supported sample slots across these six exports. The [12 paired exports](evidence/window-replay.json) produced byte-identical layers, status maps, windows and ray files for quick and dense reads. The rounded endpoint check vetoed two linear rays in each clipped strip, two more on the first halo and one on the selected halo. No other mode lost a passing ray to this check. New rounded orientation warnings can still appear among rejected rays.

The support rule matters separately. With ordinary bicubic geometry the selected strip gave **3,181** complete rays for the pinned default overlay, **20,911** for wide, **23,354** for the native guard and combined rule, and **26,610** for the unconditionally calibrated donor. The first strip tied across all five choices at 10,644. No reference mask survives in these real gaps. Transferring the selected strip's vertex completion mask by nearest resizing falsely called 33 rays complete and missed seven. Requiring all four neighboring vertices missed 81 with zero false completions. The footprint check operates directly on the native CT neighbors.

For this comparison, reconstructing the default-first reader's successful CT response bodies from cached ranges gave 9,329,291 vs 23,878,283 bytes for the first strip, and 21,961,355 vs 24,320,651 for the selected strip. This excludes geometry, headers, redirects, retries and unsuccessful response bodies. Wide used 8,493,707 bytes on the second strip and accepted fewer rays. All three direction fields used the same request totals within each strip.

## Clipped edges

The native sampler estimates tangents from its available mesh. Clipping removes neighbors used to compute the original normals. Among 398 edge vertices per strip, 35 and 42 respectively disagreed with the original full-trace normal by over 10°. On the selected strip two differed by over 90°. The 1,330 interior vertices of each strip were within 0.011°.

`--native-halo` restores one already cached VCPS row or column around each side where available. In the two examples every edge normal then agreed within 0.008°. All stored vertex positions were unchanged. Bicubic raster positions between vertices moved by as much as 0.383 voxel. This option creates a new sampling frame. Do not reuse a pixel registration from the clipped grid without checking the saved coordinates. Its net passing counts were mixed. On the selected strip, RayGuard fell from 19,168 to 19,080 and linear rose from 19,773 to 19,817.

The halo gained 46 and lost 134 qualified rays at matched indices relative to the clipped RayGuard export. Of 19,034 common passing sites, 6,039 changed at least one display byte and 5,448 changed mean intensity. [Frame and projection checks](evidence/frame-projections.json) measure sensitivity to context. These frame changes cannot establish which position is anatomically correct.

A separate 0.25-voxel neighbor spacing screen flags 880 of the 19,168 selected RayGuard rays and 871 of 19,080 with the halo. Neither set enters the corresponding maximum rectangle. The same check flags 272 rays inside the selected linear rectangle. Use [independent work items](NATIVE-TILES.md) to enforce this spacing criterion.

## Reproduce the checks

Use the [two full private strips](PROFILES.md#two-rectangular-examples) and their complete cache with the [native environment](RAY_INTEGRATION.md). The first command creates 24 private exports. It compares quick and dense reads for each strip, geometry and halo setting. The second resamples the selected clipped and halo rays using their original CT footprints. The [precision results](evidence/precision.json) include an inverse lookup every 32nd accepted ray and an independent SciPy trilinear comparison at all signed depths. All 344,232 bytes agreed with native float32 coordinates, and all 10,764 sampled inverses passed.

```sh
python window_replay.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bundle ../strip --bundle ../example --out ../windows
python precision_check.py --cache ../trace-cache --bands ../overlay-ref/bands.py --folder ../windows/6178-rayguard-0-quick --folder ../windows/6178-rayguard-1-quick --out ../precision.json
python halo_probe.py --cache ../trace-cache --bundle ../strip --bundle ../example --segment 20231122192640 --out ../halo.json
python native_strip.py --cache ../trace-cache --bands ../overlay-ref/bands.py --surface ../strip/20231122192640.tifxyz --surface ../example/20231122192640.tifxyz --out ../strip.json
python raster_cost.py --cache ../trace-cache --bands ../overlay-ref/bands.py --surface ../strip/20231122192640.tifxyz --surface ../example/20231122192640.tifxyz --out ../cost.json
```

See the separate [halo](evidence/halo.json), [support](evidence/strip1.json) and [transfer](evidence/cost1.json) aggregates. The transfer study counts **analytical** orientation only. For current eligibility use the paired window replay. [Full-width checks](QUALIFIED-PANEL.md) show that wide support won away from both illustrations and that the main gain over linear was geometric. Neither geometry nor CT availability is evidence of ink.

Earlier diagnostic exports lack the rounded endpoint mask. The reader can open those historical files for comparison. For the current criterion require `rounded_endpoints: true` in the manifest and use `read_qualified` to validate its warning map, counts, signed limits, pages and rectangle. Status 4 here describes a whole ray. Profile provenance 4 instead denotes two agreeing support decisions. The support-only `native_window.py` and the upstream per-layer RayGuard CLI both use different codes.
