# Read less CT for the same ordered profiles

Use `--quick` for sampling when the CT values and supported tiles matter more than knowing whether **both** rules would have accepted every sample. Use the ordinary export when the two rules' overlap is itself of interest.

## Private workflow

Start with the [base environment and pinned reference](README.md#start-with-a-private-strip). The paths below are fresh, relative to the source tree. Follow the [data license](https://dl.ash2txt.org/LICENSE.txt). All outputs, including coordinates and TIFFs, stay local.

```sh
python traces.py --quick --tifxyz --cache ../trace-cache --bands ../overlay-ref/bands.py --out ../quick-strip --segment 20231122192640 --rows 9 --columns 6178 6370
python check_tifxyz.py --bundle ../quick-strip --cache ../trace-cache --segment 20231122192640 --rows 9 --columns 6178 6370
```

The selected example produced 1,514 complete normal profiles at 1,728 sites, including 705 supported zero-valued slots. It was chosen after seeing the midpoint comparison. For a smaller first test, change both column ranges to `0 192`. A single command without the row, column, segment and tifxyz options reads the six midpoint rows.

A private CSV with header `segment,z,column` uses absolute native indices. Query without resampling.

```sh
python trace_query.py --store ../quick-strip/profiles.zarr --points ../points.csv --out ../answers.csv --guard-checked
```

The command returns 2 after writing the file if any profile was incomplete. An argument error can also return 2. Inspect the output and summary. A blank maximum indicates incomplete support. A zero can be measured.

For actual raster use, follow the [RayGuard build](RAY_INTEGRATION.md) and keep that environment active. `--fetch` permits the sparse raster reader to fill missing CT ranges. Omit it to require an offline cache. Rendering needs additional trilinear neighbors and uses fractional XYZ rather than nearest-point rounding.

```sh
python qualified_window.py --bundle ../quick-strip --cache ../trace-cache --bands ../overlay-ref/bands.py --segment 20231122192640 --mode rayguard --quick --fetch --out ../qualified
python qualified_reader.py ../qualified
python qualified_block.py ../qualified
```

This produces a maximum-area 12 × 304 passing rectangle in the selected example. [Read a centered block and its global positions](QUALIFIED_BLOCK.md), [project the complete rays with Villa](QUALIFIED_PROJECT.md) or [export independent square work items](NATIVE-TILES.md). Interpret the [geometry and coverage limitations](NATIVE-WINDOW.md) before use.

## Why the shortcut works

The two methods use the same calibrated donor on empty masked XY planes within a declared band. The combined path preserves any plane with observed masked signal in that 128 × 128 column. If every requested tile on blank planes is already admitted by the default overlay, further native flank checks cannot add a measurement at those requests. The projected mask is checked for constancy across each aligned 8 × 8 validity tile. Any uncovered requested tile triggers the usual guard for the group. The shortcut makes no promise about unrequested parts of that column.

In Zarr each direction adds `guard_checked[offset,row,column]`. A zero means skipped. Provenance 3 means default support, with a possible unchecked guard. Code 4 requires both checks. The full and quick exports can therefore differ in their evidence. The same request can have different flags when batched with other points. TIFF readers should consult Zarr for the extra flag. The [Vesuvius Python reader](CONSUMER.md) uses the opposite normal sign.

## Paired results

Six midpoint rows, both directions, nine slots at each of 35,149 positions. The [one-worker replay](evidence/transfer-results.json) budgets 30 common VCPS reads and 2,534,622 VCPS bytes in every row. The slot differences below compare with the full combined export.

| Rule | Distinct reads | Successful response bytes | CT bytes changed | Tile flags changed |
|---|---:|---:|---:|---:|
| Full combined | 7,026 | 766,255,604 | 0 | 0 |
| Default first | 2,550 | 391,520,756 | 0 | 0 |
| Default only | 1,537 | 277,553,652 | 17,850 | 18,543 |
| Wide only | 1,572 | 287,875,572 | 993 | 1,059 |
| Direct calibrated original | 845 | 240,541,726 | 44,860 | 45,198 |

Quick saved **48.9% of response bytes and 63.7% of reads** against full. On 556,655 of 632,682 slots, source 4 became source 3 with the guard skipped. Profile completion did not change. The earlier [scan-specific route](evidence/route_baseline.json) also matched all slot values and flags at 597,336,329 bytes. Quick saved 34.5% against that implementation. The benchmark's diagnostic route reads the donor earlier and costs more. Wide was cheaper and made different decisions. The direct calibrated donor is cheapest and supplies all 70,298 directional profiles. It has no historical mask check. Its 44,860 differences include intensities in locations where the combined sampler abstained. The diagnostic code 5 for direct reads never enters a profile export.

These are distinct object/range requests reconstructed from cached responses. Both combined arms count 399 sparse absences and charge no successful body for them. No header, error body, retry, latency or cache lookup costs enter the byte estimate. Warm single-process replay times were 9.44 s quick, 35.05 s full and 3.68 s direct in fixed order. They include verification and exclude the shared surface read. They are not network benchmarks. A small additional 7.91 µm run on segment 20240304141531, three rows at columns [260,356), recorded 17 CT requests and 1,843,563 body bytes plus seven common geometry requests. Completing both checks on the same cache required another 126 CT requests and 8,257,536 bytes. All 288 profiles agreed in both directions.

To repeat the offline comparison, first build the full six-row bundle in the [README](README.md#sample-all-six-midpoint-rows). Use its complete cache and Zarr as the reference.

```sh
python transfer_bench.py --bundle ../six/profiles.zarr --cache ../trace-cache --bands ../overlay-ref/bands.py --workers 1 --out ../transfer.json
```

## Separately reserved boundary controls

The [method plan](V2-PLAN.md) preceded disclosure of the [sealed selector](PANEL.md). This was a local development freeze, without independent public timestamping. We evaluated 20 whole XY columns on four intact 3.24 µm slabs, one per width. The withheld target was read only after all predictions for its column. The [per-column results](evidence/panel-results.json) include false additions, tile counts, gate errors and profile omissions.

| Method | Exact positives of 82,987,540 | Incorrect additions | Exact supported profiles of 2,637,824 |
|---|---:|---:|---:|
| Default | 20,208,851 | 0 | 652,608 |
| Wide | 26,886,101 | 0 | 869,696 |
| Wide, preview flanks 64 planes farther out | 24,858,113 | 0 | 804,160 |
| Combined, quick or scan-specific guard | 23,706,698 | 0 | 767,040 |
| Five-bin cutoff or adaptive preview | 22,436,727 | 0 | 726,336 |
| Unconditional calibrated donor | 82,987,540 | 19,304,168 | 2,637,824 |

Wide retained the most positives of the selective rules, including under the outward-flank check. The calibrated donor added support on 303,871 of 304,014 inactive tiles. All selective methods abstained on the edge columns. Zero mistakes under abstention tell us little about safety there. Different trials produced [different winners](PROFILES.md). The new selection covers a narrow part of the same acquisition, and neighboring points are correlated.

```sh
python panel_score.py --cache ../panel-cache --bands ../overlay-ref/bands.py --plan reserved.json --sha256 47406e95d27b65237f9a069216c29dbdc44edd2895c34358c46dc69a045b67d9 --out ../panel.json
```

The initial run recorded 343,919,555 response bytes. Add `--offline` for subsequent runs with a fresh output name. The outward flanks test possible pyramid leakage. No unknown aggregation kernel or intact control can certify the actual missing mask.
