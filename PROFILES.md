# Surface profiles · protocol and replay

This study uses the two 2023 Diamond scans of PHerc.1667 from **EduceLab-Scrolls**. See [citation and scope](README.md#credit-and-scope) and [data terms](https://dl.ash2txt.org/LICENSE.txt). Keep all source bytes, local bundles, images and queries private. Every public result here is an aggregate.

## Two rectangular examples

Start with the [installation and first strip](README.md#start-with-a-private-strip). Both examples use segment 20231122192640, nine native VCPS rows at Z 2751 through 2759, and 192 consecutive columns. This command creates the second, deliberately selected example.

```sh
python traces.py --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../example --segment 20231122192640 --rows 9 --columns 6178 6370 --tifxyz
python check_tifxyz.py --bundle ../example --cache ../trace-cache --segment 20231122192640 --rows 9 --columns 6178 6370
python strip_comparison.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bundle ../example/profiles.zarr --tifxyz ../example/20231122192640.tifxyz --columns 6178 6370 --out ../example-counts.json
```

To replay the first comparison, use the first strip's paths for both the Zarr store and tifxyz folder, change the column bounds to `0 192`, and use a new output filename. Results are [first strip](evidence/strip3_comparison.json) and [selected strip](evidence/stripgain_comparison.json).

| Columns and direction | Masked | Calibrated source | Default | Wide | Guard | Combined |
|---|---:|---:|---:|---:|---:|---:|
| [0,192) axial | 0 | 1,728 | 1,728 | 1,728 | 1,728 | 1,728 |
| [0,192) normal | 0 | 1,728 | 1,728 | 1,728 | 1,728 | 1,728 |
| [6178,6370) axial | 0 | 1,728 | 224 | 1,374 | 1,514 | 1,514 |
| [6178,6370) normal | 0 | 1,728 | 210 | 1,357 | 1,514 | 1,514 |

The second window surrounds the longest contiguous run of added normal profiles on the measured midpoint row. It deliberately overrepresents the effect. Neighboring rows are correlated and this example is **not independent validation**. In the selected strip 902 combined normal profiles were complete with nine distinct voxels. The default had 109 and wide had 800. No reference mask survives here.

## Source and geometry

Each [ordered segmentation](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/) is a VCPS v1 array of XYZ doubles. We verify its volume ID, dimensions, exact file size, byte ranges, ETag and absolute Z values. The midpoint is the floor of the mean of the first available row and exclusive stop of its intersection with the missing band. The six trace inputs are named in [live.py](live.py). These traces cover three gaps. Only the final part of the fine scan's second gap has this native trace. No cross-scan or stroke registration enters the study.

The output preserves absolute point columns, row order and geometry even when CT is unavailable. Each trace uses the native voxel pitch, 7.91 or 3.24 µm. The two sample directions are:

- **Axial.** Fixed XY and nine adjacent Z indices centered on the trace vertex.
- **Normal.** Cross the tangent in increasing column order with the tangent in increasing row order and normalize. Use central differences on the full trace, one-sided differences at native column ends and an extra VCPS row above and below the selected strip. Reject degenerate normals. The sign follows parameter order and does not identify a side of the sheet.

Offsets are −4 through +4 voxels. Nearest indices use floor(value + 0.5) on each component. The arrays contain actual measured samples, including legitimate windowed zeros. Oblique steps can round to the same voxel. A complete profile requires a nonempty aligned 8 × 8 XY tile at every offset. Adjacent offsets often share a tile. Only 21,506 of 35,149 real normal profiles had nine different voxel addresses, of which 19,623 were complete under the combined rule. Varying the row derivative between backward and forward differences changed the normal by at least 90° at 151 sites. This is a [sensitivity check](evidence/trace_geometry.json), without known true normals.

### Bundle contract

The output directory contains a manifest with source identities and segment totals and a Zarr v2 group `profiles.zarr`. One group per native segment keeps attributes for row start `z`, exclusive `stop`, absolute `columns` bounds, native volume, spacing, VCPS URL and ETag. Profile arrays are grid-indexed. Only native XYZ coordinates have a physical scale. This is not a rectangular 3D CT volume.

| Relative to a segment | Axes | Contents |
|---|---|---|
| `xyz`, `normal_xyz` | row, column, XYZ | float64 native position and unit normal |
| `axial/nearest_zyx`, `normal/nearest_zyx` | offset, row, column, ZYX | exact signed integer addresses, −1 triplets for degenerate normals |
| `{direction}/ct` | offset, row, column | uint8 sample on the masked scale |
| `{direction}/provenance` | offset, row, column | 0 unresolved, 1 existing masked plane, 2 native guard only, 3 default only, 4 both |
| `{direction}/tile_valid` | offset, row, column | 1 if the corresponding tile has signal |
| `{direction}/complete` | row, column | 1 if all nine slots pass |

A requested crop with unsupported samples still produces a complete bundle. Read the flags to identify abstentions. Per-segment console messages are progress. A successful process exit and the installed manifest mark a completed export. Re-use a snapshot with `--offline` and the same range requests. Use a fresh directory for a new source snapshot. Local cache files are immutable and checked for corruption. A hard process interruption can leave a temporary staging folder. Readers must not change source files underneath a run.

The optional `.tifxyz` folder uses the [Villa surface layout](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/lasagna/tifxyz_format.md) and global XYZ float32 TIFFs. Scale is the inverse median 3D spacing in native voxels along columns and rows respectively. Normal layers `d00.tif` to `d08.tif` correspond to offsets −4 to +4. Matching `sourceNN` and `supportNN` TIFFs carry the two slot flags. `complete.tif` marks full normal profiles. Validate these files against the native geometry with `check_tifxyz.py`. Both examples were checked by array readback. We have not tested a live VC3D import, a neural model or an ink inference.

## Matching the existing overlay

[ckchmod/pherc1667-bands](https://github.com/ckchmod/pherc1667-bands/tree/e03a2fffb50004caf2e5eaf953438f618c00b5d3) already supplies calibrated CT from the paired originals through a reversible virtual group. Our separate surface sampler calls the pinned [decision functions](https://github.com/ckchmod/pherc1667-bands/blob/e03a2fffb50004caf2e5eaf953438f618c00b5d3/bands.py#L104-L154) in the local Python environment. This compares its actual support, projection and recovery decisions on identical full native planes. It does not benchmark their reader, transfer speed or complete installation. The pinned source and license are fetched separately and verified. The authors independently report their own [calibration and tests](https://github.com/ckchmod/pherc1667-bands/blob/e03a2fffb50004caf2e5eaf953438f618c00b5d3/METHODS.md).

For each gap [a,b) the reference uses whole masked level-5 XY planes at floor(a/32)−1 and ceil(b/32). It intersects both at values above 16, takes the largest four-connected foreground component and requires distance greater than four preview cells on 7.91 µm or twenty on 3.24 µm. Wide uses four for both. The [native guard](METHODS.md#calibration-and-acceptance) checks the original-to-masked match on nearby full-resolution planes and excludes tiles near support uncertainty. We combine default and guard support. Both use the same calibrated integer window. Every supported sample comes from its original native coordinate. The combined path refuses any new addition on a plane that already has signal anywhere in its 128 × 128 column. The upstream-only baselines apply their own rule to the supported portion of that plane. An eligible converted zero is distinct from an actual positive addition.

**No native target input during simulated loss.** Fetch preview planes by byte range. Their nominal 32-slice bins are disjoint from the entire withheld span. Predict from a zeroed target, the original and controls. Only then read the masked reference for that column. In eight separate 128 × 128 × 32 calibration blocks, recursive rounded 2³ averaging matched all 128 tested level-5 values. Direct one-step rounding differed at ten and recursive floor at all 128. This does not prove the unpublished production kernel. For sensitivity we also ran the reference with both previews moved outward by two bins (64 extra native slices). The modified modes are labeled buffered. On the six intact rows this gave 34,437 exact axial profiles for buffered default and 35,144 for buffered wide. The nominal counts were 34,580 and 35,149.

## Which comparisons are independent?

- [All real sites](evidence/all-traces.json) include the original 4,266 dense sites. On that nested subset, default, wide and combined all recovered every axial profile. There were 32 repeated rounded centers across traces in the full set. We keep them because the native point columns are distinct requests. They are not independent observations.
- [New intact controls](evidence/all-controls.json) used the [frozen trace plan](TRACE-PLAN.md), three previously unused target intervals and 35,149 requests with 49 repeated centers. All reference tiles at those sites were active. Default omitted 569 axial and 579 normal profiles. Combined, wide and calibrated original matched all profiles in both directions. A raw uint16 threshold of 0.25 disagreed with the masked reference at 9,741 centers. This concerns a fixed intensity convention. See the [actual bounded STOS gate exercise](STOS.md). No claims about model outcomes follow.
- [Matched column checks](evidence/overlay.json) reuse the earlier 80 margin and 30 confirmation columns. These are retrospective comparisons. Guard selection used the margin tests. [Upstream tuning](https://github.com/ckchmod/pherc1667-bands/blob/e03a2fffb50004caf2e5eaf953438f618c00b5d3/PLAN.md) included preview windows at many of these same heights. Across both sets the combined rule recovered 26,370,535 more exact positive bytes than default. Wide gave higher coverage but 521,630 wrong positive additions, including 466,874 in the slab beginning at 6268. Both default and combined had zero observed incorrect additions. Omissions are excluded from this error count and disclosed separately.
- [Eight further columns](FRESH.md) had only 28 empty tiles, all already empty after calibrated conversion. Windowing alone reproduced all 40,672,461 positives. Wide retained 40,542,996, combined 36,983,963 and default 16,331,994. None made incorrect additions. In a separate [six-column boundary test](BOUNDARY.md) the windowed original made 4,957,685 wrong additions. The combined rule retained 3,363,255 of 23,830,492 reference positives (14.11%) and wide retained 4,485,642. Default abstained everywhere. Both wide and combined abstained entirely on the three columns where the donor introduced errors. This is limited evidence for accepted sites.
- [Trace lengths](evidence/trace_length.json) sum consecutive XYZ edge lengths only when both endpoint profiles qualify. Of 1,012.541 mm across six native rows, default covered 957.099 mm axially, native guard 951.557 mm and combined 972.613 mm. For normals, combined added 15.560 mm over default in eight separate runs. Requiring nine distinct addresses and a positive center reduced that increment to 4.620 mm. Eleven rounded edges repeat across traces. Do not interpret these sums as area or unique material.
- [A simpler alternative](evidence/route_baseline.json) chosen after examining these two scans uses default on 7.91 µm and the native guard on 3.24 µm. It matched **all 632,682 sampled CT bytes and tile flags** and every complete-profile decision. It also tied the combined counts on the test columns. It needed about 597 MB of unique successful response bodies versus about 766 MB for the two-rule sampler. Only the latter records separate decisions at every slot. Neither is proved universally correct.

[Full per-trace, method and boundary-role tables](evidence/profiles.md) accompany the machine-readable counts.

## Reproduce

Use the [README setup](README.md#start-with-a-private-strip) and the six-row export first. Keep the same cache. These commands use only native traces, public CT ranges and the verified external decision file. The full benchmark requires additional downloads beyond the sampler. Reserve several GB for the cache. Use new output filenames.

```sh
python trace_study.py --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../all-traces.json
python trace_study.py --bands ../overlay-ref/bands.py --cache ../trace-cache --controls --out ../all-controls.json
python trace_geometry_check.py --cache ../trace-cache --study ../all-traces.json
python trace_length.py --bundle ../six/profiles.zarr --study ../all-traces.json --out ../trace_length.json
python route_baseline.py --cache ../trace-cache --bands ../overlay-ref/bands.py --bundle ../six/profiles.zarr --out ../route_baseline.json
python preview_check.py --cache ../trace-cache
python overlay_compare.py --bands ../overlay-ref/bands.py --margins ../trace-cache --confirmation ../trace-cache --out ../overlay.json
python fresh.py --fetch --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../fresh-margin.json
python fresh.py --fetch --boundary --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../boundary.json
python trace_report.py --input .. --out ../new-report
```

The trace geometry and routing checks run offline. For repeated evaluation add `--offline` to the two trace studies, preview check and overlay comparison. Omit `--fetch` for offline fresh tests. To render the chart and tables directly from the included totals run `python trace_report.py --out ../report`. The earlier patch experiment remains independently runnable using [its original commands](PATCHES.md#reproduce-the-evidence).
