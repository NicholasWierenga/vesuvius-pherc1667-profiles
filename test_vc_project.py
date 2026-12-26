"""Synthetic guardrails. Set VILLA_ROOT to exercise the pinned native reducer."""
import os
from pathlib import Path
import numpy as np
import pytest

from vc_native import cpu
from vc_project import check_native, prepare, project


def synthetic():
    ct = np.zeros((9, 1, 6), "u1")
    src = np.full_like(ct, 4)
    valid = np.ones_like(ct)
    src[:, :, 0] = 0
    valid[:, :, 0] = 0
    src[2:, :, 2] = 0
    valid[2:, :, 2] = 0
    ct[1, :, 2] = 10
    ct[2:, :, 3] = 10
    ct[:, :, 4] = 20
    src[:, :, 5] = 1
    valid[:, :, 5] = 0
    pts = np.moveaxis(np.indices(ct.shape, dtype="i4"), 0, -1).copy()
    pts[1, 0, 3] = pts[0, 0, 3]
    return ct, src, valid, pts


def test_empty_legitimate_zero_and_repeat():
    layers, slots, unique = prepare(*synthetic())
    assert slots.tolist() == [[0, 9, 2, 9, 9, 0]]
    assert unique.tolist() == [[0, 9, 2, 8, 9, 0]]
    assert np.isnan(layers[:, 0, 0, 0]).all()
    assert (layers[:, 0, 0, 1] == 0).all()
    assert np.isnan(layers[:, 3, 0, 1]).all()
    assert np.isnan(layers[1, 1, 0, 3])


def test_corrupted_support_and_conflicting_voxel():
    data = synthetic()
    data[0][1, 0, 3] = 1
    with pytest.raises(ValueError, match="Different measurements"):
        prepare(*data)
    data = synthetic()
    data[0][0, 0, 0] = 1
    with pytest.raises(ValueError, match="Inconsistent CT"):
        prepare(*data)


def test_guard_independent_reference():
    stacks = prepare(*synthetic())[0]
    with pytest.raises(RuntimeError, match="differs"):
        check_native(stacks, np.zeros((3, 4, 1, 6)))


@pytest.mark.skipif("VILLA_ROOT" not in os.environ, reason="Set VILLA_ROOT for native integration")
def test_pinned_cpu(tmp_path):
    with cpu(Path(os.environ["VILLA_ROOT"]), os.environ.get("CXX", "g++"), tmp_path) as reduce:
        both, stats = project(reduce, *synthetic(), "slots", 1)
        assert np.array_equal(both["mean"], np.array([[np.nan, 0, 5, 70/9, 20, np.nan]], "f4"),
                              equal_nan=True)
        assert both["median"][0, 2] == 10  # upper of two surviving values
        assert stats["complete_zero_only"] == 1
        distinct, _ = project(reduce, *synthetic(), "voxels", 1)
        assert distinct["mean"][0, 3] == 8.75
        strict, _ = project(reduce, *synthetic(), "slots", 9)
        assert strict["valid"].tolist() == [[0, 1, 0, 1, 1, 0]]
        unique, _ = project(reduce, *synthetic(), "voxels", 9)
        assert unique["valid"].tolist() == [[0, 1, 0, 0, 1, 0]]
