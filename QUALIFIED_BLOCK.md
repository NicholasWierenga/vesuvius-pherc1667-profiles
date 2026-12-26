# Read a qualified 4 × 128 block in native coordinates

Run the examples from the repository root. They use the private `../qualified` directory produced by the [RayGuard integration example](RAY_INTEGRATION.md#use-a-private-strip-offline). Change that path if you chose a different output directory. The block reader only needs NumPy, tifffile and a saved qualified window. No render or network access is needed.

```python
from qualified_reader import read_qualified
from qualified_block import block

q = read_qualified("../qualified")
if q.window_yxhw is None:
    raise ValueError("No qualified window")
_, _, height, width = q.window_yxhw
if height < 4 or width < 128:
    raise ValueError("The window is too small for this example")
row, col = (height - 4) // 2, (width - 128) // 2
display, xyz = block(q, row, col)
# display.shape == (9, 4, 128) and xyz.shape == (9, 4, 128, 3)
point = xyz[6, 0, 0]
local_zyx = q.crop_zyx(point)
assert q.signed_offset(row, col, q.global_xyz(local_zyx), window=True) == 2
```

The starting indices are **window-local**, zero-based row and column. The helper translates them into the full raster, checks both ends of the requested region and requires status 4 at every site. An interior warning invalidates the entire block. Page 6 is offset +2 because pages 0 through 8 correspond to offsets −4 through +4.

The renderer evaluates `center + offset * direction` in float32. The helper preserves that order and widens the result to float64 for conversions. Widening before the calculation can move a point across a voxel boundary. Keep the fractional position and use the saved direction. The display byte comes from the rendered page. The global position uses native level-zero XYZ voxel units. Crop coordinates use ZYX order and the CT origin. Inverting the offset requires the same raster ray. Keep arrays and coordinates private.

## Check a saved window

```sh
python qualified_block.py ../qualified
python -m pytest -q test_qualified_block.py
```

The command compares the entire rectangle against `window.tif`, reconstructs the centered block from the saved `rays.npz` vectors and checks all 4,608 signed-offset inversions after a round trip through local CT coordinates. It prints only counts, maximum coordinate error and elapsed times. The direct TIFF read follows a validated open and omits geometry. In-memory block time is the median of 21 calls. These are different operations. The checks establish agreement with saved files and cannot establish accuracy of the missing CT mask.

The synthetic test needs no saved window. It covers a shifted rectangle, a distinct CT origin, a float32 boundary case, out-of-range blocks and an interior status-3 warning.
