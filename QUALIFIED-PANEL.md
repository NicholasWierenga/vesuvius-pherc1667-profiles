# Full-width ray coverage on PHerc.1667

The [archived counts](evidence/qualified-panel.json) use the continuous local triangle test only. They predate the rounded-endpoint veto in the operational window exporter. The numerical kernel and solver source match RayGuard 87d7fd9. No spacing filter was applied.

This retrospective check uses the 3.24 µm EduceLab-Scrolls scan `20231107190228` and segment `20231122192640`. At each listed Z, rasterize three consecutive surface rows centered there, each 7,686 vertices wide. Test offsets −4 through +4 in voxel units. Every contributing CT corner must have support in its aligned 8 × 8 tile, and local orientation must pass through depth four. Linear mode changes the centers and directions. RayGuard keeps the bicubic centers and rotates directions by at most 10°. Matched raster indices can therefore sample different CT locations across modes.

**The main gain came from the orientation check.** Before that check, combined support covered 656,474 rays with RayGuard and 656,465 with linear geometry. The check excluded 105,835 and 175,252 respectively. This left 69,426 more qualified rays with RayGuard. The three heights span 0.292 mm on one segment. The sites are correlated. Holding wide support fixed, RayGuard also exceeded linear by 69,310 rays, only 116 fewer than the contrast using combined support. These counts establish local qualification under the tested rules, without a reference mask in the real gap.

| Central Z | Common sites | Linear combined | RayGuard default | RayGuard wide | RayGuard combined | Far wide | Far combined |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2710 | 233,948 | 131,472 | 122,565 | 147,520 | 147,669 | 118,377 | 118,197 |
| 2755 | 296,088 | 159,339 | 152,400 | 185,214 | 185,713 | 148,556 | 148,368 |
| 2800 | 323,245 | 190,402 | 178,121 | 216,686 | 217,257 | 181,461 | 180,762 |
| Total | 853,281 | 481,213 | 453,086 | 549,420 | 550,639 | 448,394 | 447,327 |

Of 1,009,153 geometrically valid sites, 155,682 exceeded the nine-plane CT crop and 190 more lacked a cached neighbor in at least one mode. All methods use the remaining common sites. Under RayGuard the unrestricted calibrated donor qualified 662,281 rays. The native guard alone, equivalent to the routed choice on this scan, tied the combined counts in every row.

Combined support gained 2,543 qualified rays over wide and lost 1,324. Both yielded 97 complete aligned 4 × 128 blocks. In the nested **far** subset, both bicubic and linear centers had to lie more than 0.50 mm in XY from every vertex in the two example strips. This left 197,191, 248,279 and 276,079 common sites in table order. Wide won on every far row, with 1,067 more qualified rays overall. The combined rule's net gain on the full rows was concentrated near the examples.

**Intact control.** Simulate the missing interval [3324, 3708) at Z 3516. Of 149,040 geometric sites, 1,850 fell outside the crop and 14 lacked cache coverage. All 147,176 common sites had intact support before orientation. Combined, guard, wide and calibrated donor matched all nine displayed bytes on every orientation-eligible ray against the target sampled in the same mode. Counts were 97,166 bicubic, 129,318 linear and 138,055 RayGuard. RayGuard default missed 10,057. This control offered no eligible unsupported rays to test false admissions.

## Replay

Follow [native setup](RAY_INTEGRATION.md) in Python 3.12 and read the [data terms](https://dl.ash2txt.org/LICENSE.txt). Keep caches, meshes and rendered data local. Use the pinned Villa CPU adapter (`54e1f07`) and ckchmod overlay (`e03a2ff`). Run from the source directory with unused sibling paths. The first commands populate a cache selected by nearest-vertex queries. The final scoring command runs offline. A more complete cache can change the common-site counts.

```sh
python get_reference.py --out ../overlay-ref
python prepare_qualified_rows.py --cache ../row-cache --bands ../overlay-ref/bands.py --fetch
python traces.py --bands ../overlay-ref/bands.py --cache ../row-cache --segment 20231122192640 --rows 9 --columns 0 192 --workers 1 --out ../strip-a
python traces.py --bands ../overlay-ref/bands.py --cache ../row-cache --segment 20231122192640 --rows 9 --columns 6178 6370 --workers 1 --out ../strip-b
python qualified_panel.py --cache ../row-cache --other ../row-cache --bands ../overlay-ref/bands.py --bundle ../strip-a --bundle ../strip-b --out ../panel-check
```

The final command writes a per-height file and `summary.json`. The real band is [2428, 2812). Both illustration bundles use Z [2751, 2760), with exclusive column stops. Supply the bundles in the order shown.
