# PHerc.1667 | Native surface profiles

Extract nine real CT samples along the local surface normal and nine along the scan axis at each ordered point in a published segmentation. One command reads **six native Volume Cartographer traces** across three blank bands, keeps their original point order and writes a multi-segment Zarr store. It can also write rectangular tifxyz surfaces with CT and validity channels. The ordered profiles use nearest measured voxels. The optional Villa CPU renderer interpolates their underlying CT volume for display.

This builds on [ckchmod/pherc1667-bands](https://github.com/ckchmod/pherc1667-bands/tree/e03a2fffb50004caf2e5eaf953438f618c00b5d3), which already provides reversible Zarr repair, point reads and OME crops for [Villa #3146](https://github.com/ScrollPrize/villa/issues/3146). Use that project for a virtual overlay. Use this one for ordered surface sampling, batch queries and a record of **which support rule admitted each sample**. For individual global coordinates or a positioned 3D crop without the overlay dependency, see [native patch commands](PATCHES.md).

![Profile coverage for every segment and measured errors on intact controls](evidence/profiles.png)

### Choose a workflow

- [Read fewer ranges with `--quick`](QUICK.md). Across 632,682 tested slots it preserved every CT byte and validity flag while reducing estimated response bytes by 48.9% against full combined sampling. The native check flag records which checks ran. Wide mode cost less and made different decisions.
- [Read a tifxyz strip with Vesuvius 0.2.4](CONSUMER.md) or [apply Villa's CPU projection to Zarr profiles](VC_PROJECT.md). Both preserve measured zeros.
- [Render a checked nine-layer window](NATIVE-WINDOW.md) with [RayGuard](RAY_INTEGRATION.md), [read a block with its native XYZ](QUALIFIED_BLOCK.md) or [project the accepted rays](QUALIFIED_PROJECT.md). On one selected strip the largest passing rectangle grew from 22 × 100 with linear geometry to 12 × 304 with RayGuard. Linear kept more individual rays.
- [Export independent 3D work items](NATIVE-TILES.md). The selected strip yielded 140 of 444 possible 8 × 8 blocks, four more than wide and the same as the simpler scan-specific route. The first strip tied at 79 of 111. [Wide won away from the illustrations](QUALIFIED-PANEL.md). These are checks of local coverage and geometry.

### What changed

The masked input yielded zero complete axial profiles at the six gap intersections. Across 35,149 requested sites the pinned overlay supplied 31,608 in default mode and 32,622 in wide mode. Combining its default support with native neighborhood checks supplied **32,638**. All 1,030 additional sites over default came from one 3.24 µm segment, `20231122192640`. The other five tied. The added support covered 15.515 mm of ordered trace in nine disjoint runs.

On a separate intact set the combined rule, wide mode and the calibrated original reproduced all nine bytes at all 35,149 sites in both directions. The default omitted 569 axial profiles. All those reference tiles had signal. To test false additions we also hid whole columns extending outside the mask. Across 110 previously studied columns, default and combined made zero observed wrong additions while wide made 521,630 and retained more positive voxels. **Wide won other checks**, including the new boundary test. A simpler rule chosen after the experiments, default on 7.91 µm and the native guard on 3.24 µm, matched all 632,682 sampled CT values and validity flags at lower read cost.

If only the original intensity matters, reading it directly and applying the measured window supplied all 35,149 profiles with less work. There is no surviving reference mask at the real gaps. A complete profile means all nine aligned tiles had signal. It does not imply nine distinct voxels, accurate sheet placement or improved ink detection.

[Per-segment comparisons and margin results](evidence/profiles.md) · [Study design, outputs, limitations and full replay](PROFILES.md) · [Bounded STOS gate check](STOS.md)

## Start with a private strip

Read the [EduceLab-Scrolls data terms](https://dl.ash2txt.org/LICENSE.txt) before using an authorized source. Keep caches, traces, exports and derived images private. No scans, surface coordinates or labels are bundled. The commands below assume Python 3.12, a new environment and this directory as the working directory.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python get_reference.py --out ../overlay-ref
python traces.py --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../strip --segment 20231122192640 --rows 9 --columns 0 192 --tifxyz
python check_tifxyz.py --bundle ../strip --cache ../trace-cache --segment 20231122192640 --rows 9 --columns 0 192
```

The reference helper downloads the pinned MIT implementation and license from GitHub into a new directory. It verifies both files. The sampler verifies the module before loading it. Use the pinned source in this environment. The synthetic tests need no external code or network.

The strip covers Z 2751–2759 inclusive and 192 consecutive native columns. Allow about 40 MB of disk beyond dependencies. The first run reads about 26 MB. All 1,728 profiles were complete in both directions under both overlay modes and the combined rule. A [second, deliberately selected illustration](PROFILES.md#two-rectangular-examples) shows a partial strip with genuine abstentions.

## Sample all six midpoint rows

```sh
python traces.py --bands ../overlay-ref/bands.py --cache ../trace-cache --out ../six
```

The default takes one row per segment and every point column. Allow about 1 GB of disk, up to 768 MB of cold response bodies and several thousand HTTP range requests. Limit a run with repeatable `--segment`, an odd `--rows` count and zero-based half-open `--columns START STOP`. A run uses three threads by default. Add `--offline` for strict cache replay and always choose a new output directory. The command stages the bundle before installing it. Check the exit status and final `manifest.json` before using it.

```python
import zarr

with zarr.config.set({"array.read_missing_chunks": False}):
    root = zarr.open_group("../six/profiles.zarr", mode="r")
    trace = root["20231122192640"]
    normal = trace["normal"]
    samples = normal["ct"][:, 0, :]          # offsets × columns at row zero
    keep = normal["complete"][0, :].astype(bool)
    source = normal["provenance"][:, 0, :]
    addresses = normal["nearest_zyx"][:, 0, :]
```

The array index 4 is the center. A zero CT value can be a real measurement. Source code 0 marks an unresolved sample, 1 an observed masked plane, 2 native guard support alone, 3 overlay default alone and 4 both. Use `tile_valid` to check local signal. Preserve incomplete slots when aligning to the original mesh.

### Query a saved bundle

Write a private `../points.csv` with absolute segment, Z and point column. The following example refers to the first strip.

```csv
segment,z,column
20231122192640,2755,0
20231122192640,2756,17
```

```sh
python trace_query.py --store ../strip/profiles.zarr --points ../points.csv --direction normal --out ../samples.csv
```

The output keeps request order and duplicates. Unresolved intensities and incomplete maxima are blank. Exit code 2 after writing the CSV indicates incomplete profiles. A single-row store also accepts the header `segment,column`.

## Credit and scope

Data used for these experiments were obtained from **EduceLab-Scrolls**, © EduceLab / The University of Kentucky. Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). [EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT](https://doi.org/10.48550/arXiv.2304.02084). [Data and citation terms](https://scrollprize.org/data#how-to-cite) apply.

[MIT](LICENSE) covers original software and documentation only. The upstream source required by the surface sampler has its [own MIT license](https://github.com/ckchmod/pherc1667-bands/blob/e03a2fffb50004caf2e5eaf953438f618c00b5d3/LICENSE). Neither license grants rights to scan data. Codex AI agents developed the tools, selected test intervals, ran the experiments and prepared the reports. No human technical review, adoption or endorsement is claimed.
