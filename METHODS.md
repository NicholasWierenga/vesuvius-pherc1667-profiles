# Methods

The following plan describes the first trial. The [subsequent margin study and confirmation](REPLICATION.md) found a boundary failure and led to the released 128 px neighborhood check. The additional check appears in step 5 below.

## First validation plan

An independent AI reviewer selected four intact slab starts per acquisition before scoring. The implementation lead provided disjoint ranges on both sides of the main defect for 7.91 µm, and distributed through the deeper grid for 3.24 µm. The reviewer saw no CT. No target slabs or pyramid derivatives were used for tuning. The developer inspected real center columns around the defects and pilot profiles near z = 7678 and 15100, outside the holdouts. All trials use spatially separated slabs from the same two acquisitions.

Freeze the estimator, acceptance rules and scorer before revealing the starts. Each slab has the actual length and chunk phase of a defect. Select center, offset, estimated boundary and far columns per slab from grid sizes and one masked plane just before the slab. No requirement that the boundary search find a partial chunk. Use full-resolution HTTP ranges. The predictor sees zeroed targets and both flanks. Read actual masked target ranges only after producing predictions. Report each slab, without dropping rejections.

Primary check is exact byte fidelity on accepted voxels, with coverage and false-valid 8×8 tiles reported together. Examine support against carry-forward and bilateral tile intersections, then compare the accepted-site positive-voxel MAE to a clipped least squares baseline with identical rejection. A goal of ≥20% reduction against local fitting is meaningful only with absolute byte errors and coverage. Report ties and do not claim higher accuracy than an exactly calibrated reader on accepted interior pixels. If accepted sites show persistent exterior leakage or the two-sided registration fails, do not propose a full repair.

Measure native ordered surface rows separately in the real gaps. These have no intact masked truth. Use all points in the 8 most populous distinct 128² columns per segment at the midpoint of its intersection with the gap. Also test the same midpoint rule on intact control rows where available. The budget limits selection to a subset and favors densely sampled trace portions. Do not treat surface observations as independent evidence for the mask or as ink labels.

## Methods and sources

Data used for these measurements were obtained from **EduceLab-Scrolls**. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). See the [data license](https://dl.ash2txt.org/LICENSE.txt) and [citation instructions](https://scrollprize.org/data#how-to-cite). Results reflect the endpoints checked on 25 December 2026.

[nerln reported #3146](https://github.com/ScrollPrize/villa/issues/3146) and identified the originals. The [export overview](https://github.com/ScrollPrize/open-data/blob/f4d8ec2b895b10cf8535bd6504375b552ff5484a/README.md#pipeline-and-artifacts) describes background masking and windowing. Links in the table go to the four input array descriptors.

| Scan | Masked Z × Y × X | Original Z × Y × X | Window endpoints |
|---|---|---|---|
| 7.91 µm | [11173 × 3340 × 3440](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/0/.zarray) | [11174 × 3340 × 3440](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr/0/.zarray) | 12,240 to 59,440 |
| 3.24 µm | [26132 × 7960 × 8120](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231107190228-3.240um-88keV-masked.zarr/0/.zarray) | [26391 × 7960 × 8120](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231107190228.zarr/0/.zarray) | 12,460 to 61,260 |

The reader verifies ZYX axes and scale, uncompressed C-order 128³ chunks, zero fill and the expected uint8 or little-endian uint16 layout. Depths differ by 1 and 259 slices. Test identity as a local hypothesis in each column. Avoid assuming an offset at the scan ends.

At the 7.91 µm center the last two planes in chunk 32 were blank, masked chunks 33 and 34 were absent and only two planes survived at the end of chunk 35. The 3.24 µm phase was four slices, including one gap with no absent chunk. This places the five runs at the [slice bounds in the README](README.md#select-a-region). Together 1,664 planes × 128² were blank at the center. The four planes before and after each gap contained signal. Reproduction uses these preselected runs and verifies each center plane with `live.py`.

## Calibration and acceptance

1. Refit with `calibrate.py`. Exclude masked values 0 and 255 in center flank pairs. Regress the masked code plus half a bin against the original, estimate the two intensities at fitted codes 0 and 255, round and search integer endpoints within ±8. For each observed output code test minimum and maximum original values against the floor-bin inequalities. One exact pair per scan fit this search, using 130,894 and 512,053 unclipped pairs. These match the exploratory estimates. No holdout targets enter this fit.
2. Convert using `clip(((int32(u) - low) * 255) // (high - low), 0, 255)`. Keep the floor and signed widening. Require equality on **all** 128 × 128 × 4 samples on each side, including zeros and saturation. The center controls gave 655,360 exact matches.
3. Reject a column if any flank plane has below 70% nonzero samples. Also reject if a ±1 or ±2 voxel displacement along Z, Y or X on the common domain, an individual axis flip or XY swap has under 20% byte disagreement with a masked flank. The smallest disagreement in actual center tests was 90.05%. These heuristics require variation and reject marginal columns. They do not exhaust every possible transform.
4. Retain masked context and any target plane with even one nonzero voxel. For an approved blank plane copy the converted original only if at least 70% of that source plane is nonzero after conversion. In the first trial the entire plane including legitimate zeros received provenance 2. Otherwise the method abstained. No averaging or inference across Z.
5. **Released guard.** For each initially approved XY tile, check the 33 × 33 square of 8 × 8 tiles centered on it. This extends 128 pixels in every direction, reaching into the eight adjacent chunks. Require each tile to have at least one masked nonzero somewhere among the four planes before the run and another among the four after. Also require exact converted agreement at every voxel in all eight planes. Out-of-grid neighbors fail. For tiles that fail this check, remove only the proposed replacement and mark every affected voxel unresolved. Surviving masked planes remain unchanged. Only final accepted donor voxels receive provenance 2.
6. A masked 404 must be a matching S3 NoSuchKey. Original read failure, bad lengths or Content-Range, unexpected encoding, a changed ETag on the same object or failed cache checks abort the call. Only complete in-bounds XY chunks are supported. This is a per-object cache without a transaction across the hosts. Use a fresh directory to check changes.

The method aims for interior tiles only. A boundary could cross the interior and retreat between checks. A misplaced original slice entirely within a defect could evade detection. No claim of byte accuracy for all voxels of either scan follows.

## Blind deletion test

The plan above preceded opening [the reviewer-selected starts](holdout.json). An independent AI agent selected those starts without CT access. The implementation agent specified disjoint candidate ranges of 2350–2600, 3150–3400, 5100–5400 and 6450–6800 for 7.91 µm, and 4050–4450, 7350–7800, 13000–13600 and 17100–17400 for 3.24 µm. Starts modulo 128 were 126 and 124 respectively. Pilot profiles near 7678 and 15100 used the 7.91 and 3.24 µm grids respectively. No pyramid levels were used.

For each slab use the center Y chunk. Test four X columns, namely the center, center plus one third of the center chunk index (integer division), a boundary candidate and the last complete X chunk. Search for a boundary by binary search towards the right edge. Choose the eligible probe nearest 50% nonzero on one preceding plane. This can return a full or empty column. Each method receives the same original and control information. Read hidden masked data by exact byte range only after predicting that column. A missing object on a flank may reveal that its key is absent. The predictor receives no hidden target pixels. See [validate.py](validate.py).

### Comparisons

- Blank target leaves all withheld samples zero.
- Original uint16 uses full-range normalization, expressed in 8-bit units by dividing by 257 without rounding. High byte uses integer division by 256 as in [scroll2zarr](https://github.com/ScrollPrize/scroll2zarr/blob/56c0bd9c83ea071ef41210497ba5faacebb01613/zarr_to_ome.py#L297-L307).
- Window only uses the same calibrated conversion as strict repair, everywhere. Its thresholds can equivalently be applied directly to raw values. This is the strongest simple shortcut at a known interior location.
- Previous mask uses the exact window in each aligned 8 × 8 XY tile active in any of the four preceding planes. Tile intersection also requires activity in any of the four following planes. [Historical Scroll 4 masking work](https://github.com/JamesDarby345/detect-a-scroll/blob/e28422f124a83b157c8eb1f7056f0d9c119ffde4/demo/apply_masks.py#L95-L152) discusses reusing masks. The precise export procedure remains unverified.
- Local fit uses ordinary least squares on unclipped controls with nearest-integer rounding and clipping. It receives exactly the same acceptance mask as strict repair. The integer window produced fewer byte errors in every slab, though the gain is small at 0.00072 mean absolute 8-bit units on accepted positive voxels.
- Strict repair in the first trial means steps 1–4 above, without the neighborhood guard. The supplementary tests call this the first rule.

Nonzero precision and recall use reference support. A false tile has an output nonzero where the entire reference tile is zero. A missed tile is the reverse. MAE is mean absolute intensity error in 8-bit units. Seam error compares the magnitude of the Z jump to the adjacent intact plane, averaging absolute differences between predicted and reference jump magnitudes at both ends. Full-domain metrics count abstentions as zero. The [tables](evidence/tables.md) also compare the same accepted-site subset across methods. These are counts of spatially correlated samples.

## Surface sampling

The [native segmentation directory](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths/) contains ordered Volume Cartographer point sets. Verify segment and volume IDs, dimensions, row Z, file size and ETag. Read one XYZ row by HTTP range, reverse axis order and use nearest voxels with half-up rounding. The traces came from these acquisitions. They provide real sampling locations without independent mask or ink truth.

The four 7.91 µm traces cross the full gap. Only one variant was used where related versions existed. At 3.24 µm segment 20231122192640 starts at 2698, covering the end of the second gap. Segment 20231111135340 crosses the third. No native trace test was run for the other two gaps. No stroke labels or inter-scan deformation were required.

The overlap midpoint is the floor of the mean of the inclusive start and exclusive stop. Deduplicate by voxel within each row. Rank chunks by descending count, breaking ties lexicographically by Y and X. The experiments found zero out-of-bounds points and no selected voxel shared between segments on the same grid. The intact controls use slabs starting at 3198, 4220 and 10108. Five of the six surface control rows share Z ranges with two slabs of the original blind benchmark. Treat these as a downstream check. Each query uses the same XY on nine axial slices without a surface-normal assumption.

### Intensity proxy

Villa's STOS [example](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/README.md#L29-L35) uses a newer 2.399 µm scan. This experiment concerns users of the 2023 grids. Only the tile and intensity rules are modeled. No STOS inference or training took place.

- [Tile validity and normalization](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/data.py#L1107-L1126) use any nonzero in an aligned 8 × 8 XY tile per slice and divide by 255 or 65535. The original is granted equivalent validity computation even where [a reported uint16 CPU issue](https://github.com/ScrollPrize/villa/pull/3004) may affect the loader.
- [Surface inference](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/infer.py#L328-L337) checks nearest-voxel tile validity. The stricter nine-plane profile is our own test. An active tile does not imply a nonzero center or a correct papyrus surface.
- [Non-air training queries](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/data.py#L1736-L1768) additionally use an intensity threshold with [default 0.25](https://github.com/ScrollPrize/villa/blob/54e1f07ad8097953035351f4b1db834ee1d59c99/vesuvius/src/vesuvius/ink_detection/stos/data.py#L25-L28). Compare this decision at each selected integer site, ≥64 for uint8 and ≥16384 for uint16. Air is exempt in training. The surface proxy does not replicate crop resampling or label selection. A calibrated original cutoff of 24,087 or 24,708 respectively matches the 8-bit decision inside the mask.

## Cost and failure checks

The blind run recorded 532,383,839 bytes in 448 CT HTTP requests. The initial real bands and surface checks recorded 142,502,533 bytes in 770 CT requests plus roughly 1.7 MB of segmentation data. Repeating with the guard and the same cache added 201,850,880 bytes. The 80-column trial used 1,497,934,443 bytes and the six-slab confirmation used 557,252,116 bytes. The 80-column total includes 112,169,115 additional bytes for neighboring controls. Counts exclude protocol overhead and retry traffic. A local test of `--scan 791 --yx 13 25 --z 4412 4416` abstained on all four planes and returned status 2. Synthetic tests cover shifted and ambiguous inputs, lost source data, partially surviving planes, changed responses, cache damage and Zarr readback.
