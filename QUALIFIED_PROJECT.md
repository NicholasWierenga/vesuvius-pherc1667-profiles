# Project a qualified native window

Given an existing private `qualified_window.py` output, create three float32 TIFF composites and a uint8 validity mask. The program passes **only status 4** to Villa's pinned CPU reduction. A value of zero remains a measurement on an admitted ray. All other sites are NaN in every composite, including status 3 sites with visible intensities.

Use the [native reducer setup](VC_PROJECT.md). With the local source checkout already prepared, the converter runs offline. Choose a fresh output directory in an existing private parent.

```sh
python project_qualified.py --villa ../villa-cpu --window ../qualified --out ../projected
python -m pytest -q test_project_qualified.py
```

The input directory must contain its original `manifest.json`, `layers.tif`, `status.tif`, and `rays.npz`. A nonempty window also requires its matching `window.tif`. This command expects the v1 `qualified-window` schema with accepted status [4], the pinned Villa revision, and nine offsets in order from −4 through +4. It checks the status raster against the stored ray status, geometric validity, both signed orientation limits and reported counts. It does not resample CT or establish independent support beyond the supplied bundle.

Use `valid.tif` before interpreting `mean.tif`, `max.tif` and `median.tif`. They remain on the same full raster as the input. The private output manifest gives the input file digests, raster axes and center offset. The underlying stack contains display intensities, with no single nearest-voxel address per depth. Every signed offset gets one vote.

## Observed effects

The two original [aggregate checks](evidence/vc_windows.json) used segment 20231122192640 and the RayGuard mode. Those runs used the continuous test. The current [rounded-endpoint replay](evidence/window-replay.json) retains all the same RayGuard rays on these strips. [Current projection results](evidence/frame-projections.json) cover both selected frames. Raster sizes differ. The second strip was selected after inspecting profile gains. Results describe preprocessing choices and are unsuitable for estimating prevalence.

| Measurement | First strip | Selected strip |
|---|---:|---:|
| Full raster sites | 12,488 | 29,436 |
| Qualified projections | 9,963 | 19,168 |
| Extra warning rays admitted by accepting status 3 | 681 | 4,185 |
| Outside or incomplete sites | 1,844 | 6,083 |
| Zero values on qualified rays | 549 | 2,626 |
| Qualified means changed by dropping zeros | 447 | 1,866 |
| Qualified medians changed by dropping zeros | 432 | 1,799 |
| Qualified maxima changed by dropping zeros | 0 | 0 |

Every warning ray contained a nonzero display value. Its exclusion follows the supplied local orientation criterion. No claim is made that every warning ray is wrong. For the zero-value comparison the program separately omits zeros within qualified rays, using Villa's upper-middle median convention. Any lost numeric output counts as a change. Both reductions are checked against independent NumPy arithmetic. Saved arrays are reopened and checked exactly, including NaNs.

Data used for these measurements were obtained from **EduceLab-Scrolls**, © EduceLab / The University of Kentucky. Parsons, Parker, Chapman, Hayashida and Seales (2023), [EduceLab-Scrolls](https://doi.org/10.48550/arXiv.2304.02084). Follow the [data terms](https://dl.ash2txt.org/LICENSE.txt) and keep every generated TIFF, data array and bundle private.
