"""Synthetic tests for the independent geometry audit."""
from types import SimpleNamespace

import numpy as np
import pytest

import trace_geometry_check as check


SHAPE = (32, 48, 64)


def plane():
    z, x = np.mgrid[9:12, 14:20]
    return np.stack([x, np.full_like(x, 20), z], axis=-1).astype(float)


def test_normal_orientation_and_support_tiles():
    record = check.row_metrics(plane(), SHAPE)
    points = np.array(np.unravel_index(record["voxel"][0], SHAPE))
    np.testing.assert_array_equal(points[1], np.arange(24, 15, -1))
    result = check.summary([record, record])
    assert result["voxel_hist_1_to_9"][-1] == 12
    assert result["tile_hist_1_to_9"][1] == 12
    assert result["adjacent_column_degrees"]["pairs"] == 10
    assert result["opposing_row_stencil_degrees"]["maximum"] == 0


def test_diagonal_repeats_and_one_sided_sensitivity():
    xyz = plane()
    xyz[..., 1] = xyz[..., 0]
    result = check.summary([check.row_metrics(xyz, SHAPE)])
    assert result["voxel_hist_1_to_9"][6] == 6
    assert result["repeat_slots"] == 12
    xyz = plane()
    xyz[[0, 2], :, 1] -= 2
    result = check.summary([check.row_metrics(xyz, SHAPE)])
    assert result["adjacent_column_degrees"]["ge90"] == 0
    assert result["opposing_row_stencil_degrees"]["ge90"] == 6


def test_reject_invalid_geometry():
    with pytest.raises(ValueError, match="Unusable"):
        check.row_metrics(np.zeros((3, 5, 3)), SHAPE)
    xyz = plane()
    xyz[..., 1] = 1
    with pytest.raises(ValueError):
        check.row_metrics(xyz, SHAPE)


def test_acquisition_scoped_counts_and_offline_only(tmp_path, monkeypatch):
    def cached_row(segment, volume, z, cache, *, offline):
        assert offline and cache == tmp_path
        return plane()[z - 9]

    scan = SimpleNamespace(volume="v", shape=SHAPE, gaps=[(5, 15)])
    monkeypatch.setattr(check, "SCANS", {"a": scan, "b": scan})
    rows = [("a", "1", 0, 0, 0), ("a", "2", 0, 0, 0), ("b", "3", 0, 0, 0)]
    monkeypatch.setattr(check, "ROWS", rows)
    monkeypatch.setattr(check, "surface_row", cached_row)
    for _, segment, *_ in rows:
        (tmp_path / "surfaces" / segment).mkdir(parents=True)
    total = check.audit(tmp_path)["total"]
    assert total["sites"] == 18
    assert total["unique_center_voxels"] == 12
    assert total["unique_normal_voxels"] == 108
    with pytest.raises(ValueError, match="disagree"):
        check.audit(tmp_path, {"rows": [], "duplicate_centers": 6})
