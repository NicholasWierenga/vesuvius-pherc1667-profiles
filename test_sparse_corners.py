"""Sparse raster boundaries, with synthetic coordinates and no CT or raster library."""
from dataclasses import replace
from itertools import product
from types import SimpleNamespace
import sys

import numpy as np
import pytest

import sparse_raster as raster


def test_only_nonzero_weight_corners():
    # Repeated offsets, duplicate points and an invalid branch must add no addresses.
    p = np.array([[[6., 5., 4.], [6., 5., 4.], [np.nan]*3]])
    good = np.array([[True, True, False]])
    n = np.broadcast_to([0., 0., 1.], p.shape)

    def addresses():
        pts = raster.corners(p, n, good, np.zeros(2), (9, 10, 11))
        assert len(pts) == len(np.unique(pts, axis=0))
        return set(map(tuple, pts))

    assert addresses() == {(4, 5, 6)}
    p[0, :2, 0] = np.nextafter(6., np.inf)
    assert addresses() == {(4, 5, 6), (4, 5, 7)}
    p[0, :2, 1] = np.nextafter(5., -np.inf)
    p[0, :2, 2] = np.nextafter(4., np.inf)
    assert addresses() == set(product((4, 5), (4, 5), (6, 7)))


def test_reject_ambiguous_masks_and_unbounded_requests():
    p = np.full((1, 1, 3), 3.)
    n = np.array([[[0., 0., 1.]]])
    good = np.ones((1, 1), bool)
    for mask, offsets in ((good.astype("u1"), [0]), (~good, [0]), (good, []),
                          (good, [np.nan]), (good, [[0]]), (good, [0]*129), (good, [6])):
        with pytest.raises(ValueError):
            raster.corners(p, n, mask, np.asarray(offsets), (9, 10, 11))


def test_gap_and_complete_xy_bounds_before_opening_reader(monkeypatch, tmp_path):
    scan = replace(raster.SCANS["791"], shape=(64, 130, 130), gaps=((20, 40),))
    monkeypatch.setitem(raster.SCANS, "791", scan)
    opened = []

    def meter(*args, **kwargs):
        opened.append(True)
        ledger = SimpleNamespace(counts=lambda: dict(requests=0, payload_bytes=0, sparse=0, logical_reads=0))
        return SimpleNamespace(ledger=ledger, created=[], versions=dict, close=lambda: None)

    def sample(readers, ref, worker, source, pts, policy):
        # The last complete XY cell is (127,127). The two remaining rows/columns
        # are present in the volume but unavailable to a full-chunk reader.
        assert np.all(pts[:, 1:] == 127)
        assert pts[:, 0].tolist() == list(range(source["z"] - 4, source["stop"] + 4))
        zero = np.zeros(len(pts), "u1")
        return zero, np.ones(len(pts), bool), zero + 3, zero, dict(groups=1, native_checks=0)

    monkeypatch.setitem(sys.modules, "quick_profiles", SimpleNamespace(Metered=meter, sample_first=sample))

    def run(z=24, x=127., y=127., band=scan.gaps[0]):
        trace = dict(scan="791", volume=scan.volume, z=z, stop=z+1, band=band)
        return raster.materialize(np.array([[[x, y, z]]]), np.array([[[0., 0., 1.]]]),
                                  np.ones((1, 1), bool), np.arange(-4, 5), trace, tmp_path, None)

    for z in (24, 35):  # first and last legal centers
        ct, absent, unknown, *_ = run(z=z)
        known = unknown == 0
        assert known.sum() == 9 and not absent[known].any() and not ct[known].any()
    assert len(opened) == 2
    edge = np.nextafter(127., np.inf)
    for options in (dict(x=edge), dict(y=edge), dict(z=23), dict(z=36), dict(band=(19, 41))):
        with pytest.raises(ValueError):
            run(**options)
        assert len(opened) == 2
