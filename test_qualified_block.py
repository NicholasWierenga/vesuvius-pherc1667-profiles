"""Window-local block extraction with independent raster and CT origins."""
import numpy as np
import pytest

from qualified_block import block
from qualified_reader import Qualified


def test_shifted_block_native_rounding_and_rejection():
    y, x = np.indices((9, 136))
    layers = ((13*np.arange(9)[:, None, None] + 3*y + x) % 256).astype("u1")
    status = np.zeros(x.shape, "u1")
    status[2:7, 3:133] = 4
    xyz = np.stack([2048.25 + x, 200.5 + y, np.full_like(x, 300.125, dtype="f4")], -1).astype("f4")
    ray = np.zeros_like(xyz)
    ray[..., 2] = 1
    # Float32 addition enters the next voxel. Premature float64 promotion stays below it.
    xyz[3, 5, 0] = np.nextafter(np.float32(2048), np.float32(0))
    ray[3, 5, 0] = 3 / 32768
    assert float(xyz[3, 5, 0]) + float(ray[3, 5, 0]) < 2048

    q = Qualified(layers, status, xyz, ray, np.array([280, 190, 2040]), (2, 3, 5, 130))
    display, points = block(q, 1, 2)
    np.testing.assert_array_equal(display, layers[:, 3:7, 5:133])
    assert points.shape == (9, 4, 128, 3) and points.dtype == np.float64
    np.testing.assert_array_equal(points[4], xyz[3:7, 5:133])
    np.testing.assert_array_equal(points[:, -1, -1, 2], np.arange(-4, 5) + 300.125)
    np.testing.assert_array_equal(points[5, 0, 0], [2048., 203.5, 301.125])
    local = q.crop_zyx(points[5, 0, 0])
    np.testing.assert_array_equal(local, [21.125, 13.5, 8.])
    assert q.signed_offset(1, 2, q.global_xyz(local), window=True) == 1
    for row, column in ((-1, 0), (2, 2), (1, 3)):
        with pytest.raises(IndexError):
            block(q, row, column)
    status[4, 64] = 3  # Both corners are still qualified. The block interior is not.
    with pytest.raises(ValueError, match="unqualified"):
        block(q, 1, 2)
