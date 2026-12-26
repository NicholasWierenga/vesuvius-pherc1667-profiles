"""Check default-first lookup against complete guarded sampling on synthetic columns."""
from types import SimpleNamespace

import numpy as np
import pytest

import fast_support as fs


def recover(current, donor, scan, mask):
    # The reference alone treats signal outside its selected area as out of scope.
    empty = ~current[:, mask].any(axis=1)
    change = empty[:, None, None] & mask & (donor > 0)
    return np.where(change, donor, current).astype("u1"), change


def scene(monkeypatch):
    current = np.zeros((4, 128, 128), dtype="u1")
    current[1, 127, 127] = 5  # only signal outside default
    current[2, 0, 0] = 6     # only signal inside default
    current[3] = 7
    donor = np.full(current.shape, 23, dtype="<u2")
    donor[:, :8, :8] = 0
    donor[:, 7, 7] = 31      # zero at the requested point, but the tile is active
    donor[:, 8:16, :8] = 0   # a measured, legitimately empty tile
    y, x = np.indices((128, 128))
    default, native = x < 64, y < 64
    calls = []

    def read(raw, *args):
        calls.append("donor" if raw else "current")
        return (donor if raw else current).copy()

    def guard(reader, y, x, band, controls, observed, raw):
        calls.append("guard")
        live = observed.any((1, 2))[:, None, None]
        src = np.where(live, 1, np.where(native, 2, 0)).astype("u1")
        return np.where(live, observed, np.where(native, raw, 0)).astype("u1"), src

    monkeypatch.setattr(fs, "flanks", lambda *args: ())
    monkeypatch.setattr(fs, "guarded", guard)
    ref = SimpleNamespace(SCANS={"324": None}, recover=recover)
    args = (SimpleNamespace(read=read), ref, "324", (0, 4), (0, 4), 0, 0, default)
    return args, current, donor, native, calls


@pytest.mark.parametrize("case", ["covered", "mixed", "outside_live", "all_live", "hidden"])
def test_default_first_tiles(monkeypatch, case):
    args, current, donor, native, calls = scene(monkeypatch)
    mask = args[-1]
    pts = [(0, 0, 0), (0, 8, 0), (0, 77, 7), (0, 0, 0),
           (1, 0, 1), (1, 127, 127), (2, 0, 0), (2, 96, 96), (3, 127, 127)]
    if case == "mixed":
        pts.extend([(0, 7, 64), (0, 111, 111)])
    if case == "outside_live":
        pts = [(1, 127, 127), (2, 96, 96)]
    if case == "all_live":
        current[0, 127, 127] = 9
    hidden = case == "hidden"
    local = np.array(pts, dtype="i4")
    first, source, ran = fs.sample_column(*args, local, "first", hidden=hidden)
    assert ran == (case in ("mixed", "hidden"))
    assert ("guard" in calls) == ran
    assert ("current" in calls) != hidden
    assert ("donor" in calls) == (case not in ("outside_live", "all_live"))
    full, codes, _ = fs.sample_column(*args, local, "full", hidden=hidden)
    observed = np.zeros_like(current) if hidden else current
    live = observed.any((1, 2))[:, None, None]
    expected = np.where(live, observed, np.where(native | mask, donor, 0))
    # Provenance describes evidence checked. A skipped guard cannot certify code 4.
    expected_codes = np.where(live, 1, np.where(mask, np.where(native, 4, 3),
                                               np.where(native, 2, 0)))
    for z, y, x in pts:
        tile = np.s_[z, y//8*8:y//8*8+8, x//8*8:x//8*8+8]
        np.testing.assert_array_equal(first[tile], full[tile])
        np.testing.assert_array_equal(first[tile], expected[tile])
        assert first[tile].any() == expected[tile].any()
        np.testing.assert_array_equal(codes[tile], expected_codes[tile])
        wanted = codes[tile] if ran else np.where(codes[tile] == 4, 3, codes[tile])
        np.testing.assert_array_equal(source[tile], wanted)


def test_default_first_rejects_partial_support_tile(monkeypatch):
    args, _, _, _, calls = scene(monkeypatch)
    args[-1][7, 7] = False
    with pytest.raises(ValueError, match="constant"):
        fs.sample_column(*args, np.array([[0, 0, 0]]), "first")
    assert not calls
