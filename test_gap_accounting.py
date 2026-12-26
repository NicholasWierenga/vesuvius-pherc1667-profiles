"""Synthetic boundary assertions for low-level samplers and the replay proof."""
from types import SimpleNamespace

import numpy as np
import pytest

import fast_support as fs
import quick_profiles as qp
import transfer_bench as bench
from test_shortcut import scene


@pytest.mark.parametrize("band, point", [((101, 110), 0), ((99, 103), 3)])
def test_column_rejects_endpoint_outside_band(monkeypatch, band, point):
    args, current, _, _, calls = scene(monkeypatch)
    current.fill(0)
    reader, ref, key, _, _, y, x, mask = args
    with pytest.raises(ValueError):
        fs.sample_column(reader, ref, key, band, (100, 104), y, x, mask,
                         np.array([[point, 7, 7]]), "first")
    assert not calls


@pytest.mark.parametrize("band, endpoint", [((101, 120), 100), ((96, 108), 108)])
def test_trace_checks_its_entire_halo_before_io(monkeypatch, band, endpoint):
    def no_reader(key):
        pytest.fail("Bound the requested offset span before any source I/O")
    trace = dict(scan="324", band=band, z=104, stop=105)
    with pytest.raises(ValueError):
        qp.sample_first(SimpleNamespace(get=no_reader), None, SimpleNamespace(map=map), trace,
                        np.array([[endpoint, 7, 7]]))


def test_only_first_can_downgrade_joint_to_untested(monkeypatch):
    active = np.ones((2, 9, 1, 1), bool)
    ct = active.astype("u1")
    pts = np.zeros((*ct.shape, 3), "i4")
    spec = [({"segment": "fake", "scan": "324"}, pts)]
    original = {"nearest_zyx": pts[0], "ct": ct[0], "tile_valid": active[0],
                "complete": active[0].all(0), "provenance": 4 * ct[0]}
    bundle = {"fake": {"axial": original, "normal": original}}
    ledger = SimpleNamespace(counts=dict)
    monkeypatch.setattr(bench, "Metered", lambda *args: SimpleNamespace(
        ledger=ledger, versions=dict, close=lambda: None))
    monkeypatch.setattr(bench, "sample_first", lambda *args:
                        (ct, active, 3 * ct, np.zeros_like(ct), dict(groups=1, native_checks=0)))
    bench.replay("first", None, spec, None, None, bundle)
    with pytest.raises(ValueError):
        bench.replay("full", None, spec, None, None, bundle)
