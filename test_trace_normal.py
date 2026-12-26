"""Synthetic regression tests for the geometry used by traces.py."""
import numpy as np

from trace_core import geometry


def test_halo_and_endpoints_preserve_column_cross_row_orientation():
    # The trace turns from +X to +Y. Only the two discarded halo rows tilt.
    grid = np.tile([[10., 20., 0.], [11., 20., 0.], [11., 21., 0.]], (5, 1, 1))
    grid[:, :, 2] = np.arange(30, 35)[:, None]
    grid[0, :, 0] -= 2
    grid[-1, :, 1] += 2
    xyz, normals, samples = geometry(grid, slice(None))
    np.testing.assert_array_equal(xyz, grid[1:4])
    expected = np.array([[[0, -1, 0], [1, -1, -1], [1, 0, -1]],
                         [[0, -1, 0], [1, -1,  0], [1, 0,  0]],
                         [[0, -1, 1], [1, -1,  1], [1, 0,  0]]], dtype=float)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    np.testing.assert_allclose(normals, expected, atol=1e-14, rtol=0)
    # Offset +1 at the two end columns, in ZYX storage order.
    np.testing.assert_array_equal(samples[1, 5, 1, [0, 2]], [[32, 19, 10], [32, 21, 12]])
    # Clipping must retain the original neighbors of the surviving column.
    _, clipped, addresses = geometry(grid, slice(1, 2))
    np.testing.assert_array_equal(clipped, normals[:, 1:2])
    np.testing.assert_array_equal(addresses, samples[:, :, :, 1:2])


def test_zero_tangent_invalidates_only_its_normal_profile():
    grid = np.zeros((3, 4, 3))
    grid[..., 0] = [10, 11, 10, 14]  # the centered column tangent at index 1 vanishes
    grid[..., 1] = 20
    grid[..., 2] = np.arange(29, 32)[:, None]
    _, normals, samples = geometry(grid, slice(None))
    assert np.isfinite(normals).all()
    assert (normals[0, 1] == 0).all()
    assert (samples[1, :, 0, 1] == -1).all()
    assert (samples[1, :, 0, [0, 2, 3]] >= 0).all()
    np.testing.assert_array_equal(samples[0, :, 0, 1, 0], np.arange(26, 35))
    np.testing.assert_array_equal(samples[0, 4, 0, 1], [30, 20, 11])


def test_oblique_normal_keeps_one_repeated_voxel_in_offset_order():
    grid = np.tile([[20.2, 24.6, 0.], [24.2, 27.6, 0.]], (3, 1, 1))
    grid[..., 2] = np.arange(29, 32)[:, None]
    _, normals, samples = geometry(grid, slice(0, 1))
    np.testing.assert_allclose(normals[0, 0], [.6, -.8, 0.])
    profile = samples[1, :, 0, 0]
    np.testing.assert_array_equal(profile[:, 1], [28, 27, 26, 25, 25, 24, 23, 22, 21])
    np.testing.assert_array_equal(profile[:, 2], [18, 18, 19, 20, 20, 21, 21, 22, 23])
    np.testing.assert_array_equal(profile[3], samples[0, 4, 0, 0])
    np.testing.assert_array_equal(profile[4], profile[3])
    assert len(np.unique(profile, axis=0)) == 8
