# Export independent CT work items with RayGuard

This optional follow-up feeds a matched A1 pair into [RayGuard's block exporter](https://github.com/NicholasWierenga/vesuvius-rayguard/blob/87d7fd9214cfc2f396fa0edd2a9102c53b5ae137/rayguard/blocks.py). Each block contains all nine CT display layers, their absolute raster location and their registered sampling geometry. Native blocks are kept when they pass every check. A corrected block is eligible at other positions. A position with insufficient support is deferred.

**Use each item independently. Never stitch blocks together.** The two direction fields can differ at joins. A local orientation and spacing check cannot establish correct sheet identity or rule out distant intersections.

## Run on an existing strip

Use the [CPU environment](RAY_INTEGRATION.md) with RayGuard revision `87d7fd9214cfc2f396fa0edd2a9102c53b5ae137` and the matching native build. Keep the [EduceLab-Scrolls](https://dl.ash2txt.org/LICENSE.txt) inputs, caches, blocks, directions, coordinates and generated images private. The clip, grid, original acquisition, layer offsets and cache must match. Use two current [renders](NATIVE-WINDOW.md) of the same strip including the rounded endpoint flags. The second uses `rayguard` mode so it preserves the first render's centers. Use a new path for each export.

```sh
python qualified_window.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bundle ../strip --segment 20231122192640 --mode bicubic --quick --out ../bicubic
python qualified_window.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bundle ../strip --segment 20231122192640 --mode rayguard --quick --out ../corrected
python native_tiles.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bicubic ../bicubic --guard ../corrected --side 8 12 --out ../work-items
```

The bridge reconstructs per-layer support from the local CT ranges. A single A1 status describes the complete nine-layer ray and cannot recover whether an individual layer of an incomplete ray is supported. The bridge verifies all three status and CT conditions on the original full-depth samples before routing. The RayGuard exporter also checks float32 endpoint geometry and a minimum 0.25-voxel separation between immediate neighbors. Its centered grid here uses zero requested margin because these example strips are thin. Residual rows or columns that do not fit a full block are unused.

Open `side-8/manifest.json`. Each `native` or `extra` entry points to a TIFF stack and an NPZ with the registered center grid, directions, offsets, original and corrected flags, and absolute region. A `defer` entry has no CT payload. The bridge verifies every retained display byte, hash, center and direction before saving the local directory. Comparisons using `--policy default`, `--policy wide` and `--policy route` use those support rules on the same two geometry fields. Use separate output directories. The original `first` policy uses the low-transfer combined reader.

## Measured cases

The two nine-row traces come from one fine-scan segment. Each item is side × side × nine pages. The second strip was chosen after inspecting the midpoint gain. It is a demonstration of use, with no surviving historical mask for scoring a recovery rate. The methods share the same real CT calibration. Results depend on the centered grid, orientation and spacing checks.

| Native point columns | Side | Candidate blocks | Default accepted | Wide accepted | Combined native | Combined extra | Combined deferred |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–191 | 8 | 111 | 79 | 79 | 13 | 66 | 32 |
| 0–191 | 12 | 74 | 0 | 0 | 0 | 0 | 74 |
| 6178–6369 | 8 | 444 | 20 | 136 | 34 | 106 | 304 |
| 6178–6369 | 12 | 148 | 5 | 38 | 4 | 35 | 109 |
| 6178–6369 | 16 | 110 | 2 | 20 | 3 | 17 | 90 |

The scan-specific route tied combined for all five grids. The 16-pixel side does not fit the first strip's 14-pixel canvas height. At the selected strip's 8-pixel side the combined export delivered 140 items, four more than wide. Those 140 independent stacks contain 80,640 verified sample bytes. Different side sizes cover overlapping locations and should be considered separate experiments.

The [aggregate counts](evidence/tiles-result.json) list all four support policies. On the selected grid, every shared accepted item had the same route and bytes as wide. Combined added two native and two corrected 8 × 8 items, one corrected 12 × 12 item and no 16 × 16 items. [Paired counts](evidence/paired-tiles.json) list combined → wide transitions. The 106 corrected items in the selected 8 × 8 row are additional to its 34 native items. Only two of those corrected items were absent from wide.

To repeat that comparison, use the [second strip](PROFILES.md#two-rectangular-examples) with the same commands and new output directories. Pass `--side 8 12 16` and repeat for each support policy. `--policy first` verifies original support and display bytes. Alternative policies reconstruct their own mask on the original geometry. Keep all inputs and work items private. The initial cache must contain the CT neighbors needed by the chosen policy. A separate same-grid check on this strip gave 150 side-8 and 41 side-12 items with the unconditional calibrated donor, above the combined counts of 140 and 39. That comparison has no historical mask criterion. The four bridge policies are limited to selective support.
