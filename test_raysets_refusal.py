"""Exercise the real raysets() acceptance checks with fake dependencies and no CT.

This test needs NumPy and pytest only. The native raster and correction routines
are not imported. Their mock outputs contain prescribed directions/triangle flags.
"""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest


def _load(raster, correct, check):
    native = ModuleType("native_strip")
    for item in ("geometry", "touched", "volumes", "reference", "Readers", "counts", "COMMIT", "NATIVE"):
        setattr(native, item, None)
    native.raster_geometry = raster
    guard = ModuleType("rayguard.guard")
    guard.correct = correct
    guard.check = check
    parent = ModuleType("rayguard")
    parent.guard = guard
    fake = {
        "native_strip": native,
        "rayguard": parent,
        "rayguard.guard": guard,
        "oracle": ModuleType("oracle"),
    }
    source = Path(__file__).resolve().with_name("geometry_consumer.py")
    spec = importlib.util.spec_from_file_location("_geometry_consumer_review", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake):
        spec.loader.exec_module(module)
    return module


def run_case(before, after, *, initial=(0., 0., 1.), final=(.06, 0., .9981984), mutate=False):
    grid = np.zeros((2, 2, 3), "f4")
    grid[..., 2] = 100
    grid[:, 1, 0] = 1
    grid[1, :, 1] = 1
    mask = np.ones((2, 2), bool)
    calls = []

    def raster(xyz, scale, mode):
        directions = np.broadcast_to(initial, grid.shape).astype("f4")
        return (0, 0, 2, 2), grid.copy(), directions, mask.copy()

    def flags(bits):
        out = np.zeros(mask.shape, "u1")
        out[0, 0] = bits
        return out

    def correct(p, n, valid, depth):
        assert depth == 7
        tuned = n if mutate else n.copy()
        tuned[0, 0] = final
        # Return a deliberately misleading "before": the consumer must check independently.
        return tuned, flags(after)

    def check(p, n, valid, depth, **kwargs):
        assert depth == 7
        baseline = np.array_equal(n[0, 0], np.asarray(initial, "f4"))
        calls.append("baseline" if baseline else "corrected")
        return flags(before if baseline else after), None

    mod = _load(raster, correct, check)
    output = mod.raysets(grid.copy(), [1., 1.], np.array([-7., 0., 2.], "f4"))
    return output, calls


@pytest.mark.parametrize("before,after", [(0, 1), (1, 3), (3, 5), (8, 9)])
def test_refuse_any_new_triangle_bit(before, after):
    # Includes a new bit in an already bad cell and a swap at fixed population.
    with pytest.raises(ValueError, match="adds flagged triangles"):
        run_case(before, after)


@pytest.mark.parametrize("before,after", [(0, 0), (9, 9), (3, 1), (15, 0)])
def test_keep_or_remove_existing_flags(before, after):
    (sets, details), calls = run_case(before, after)
    assert calls == ["baseline", "corrected"]
    assert details["previously_passing_now_failed"] == 0
    assert 0 < details["max_rotation_deg"] < 10
    assert details["changed"] == 1
    assert np.array_equal(sets["bicubic"][0], sets["rayguard"][0])
    assert np.array_equal(sets["bicubic"][2], sets["rayguard"][2])


@pytest.mark.parametrize("where", ["initial", "final"])
@pytest.mark.parametrize("vector", [(0., 0., 0.), (0., np.nan, 1.)])
def test_nonfinite_and_zero_directions_fail(where, vector):
    with pytest.raises(ValueError, match="unit length"):
        run_case(0, 0, **{where: vector})


def test_angle_bound_survives_good_flags():
    with pytest.raises(RuntimeError, match="10-degree bound"):
        run_case(0, 0, final=(1., 0., 0.))


def test_mutating_correction_cannot_hide_new_triangle():
    with pytest.raises(ValueError, match="adds flagged triangles"):
        run_case(1, 3, mutate=True)


def test_mutating_correction_cannot_reset_baseline_angle():
    with pytest.raises(RuntimeError, match="10-degree bound"):
        run_case(0, 0, final=(1., 0., 0.), mutate=True)
