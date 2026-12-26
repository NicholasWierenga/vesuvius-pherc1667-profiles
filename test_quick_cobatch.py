"""Default-first must be invariant to reordering. Only evidence can change after regrouping."""
from types import SimpleNamespace

import numpy as np

import quick_profiles as qp
from test_shortcut import scene


def test_quick_profiles_cobatching(monkeypatch):
    args, current, donor, _, _ = scene(monkeypatch)
    reader, ref, key, _, _, _, _, mask = args
    current = np.pad(current, ((0, 5), (0, 0), (0, 0)))
    donor = np.pad(donor, ((0, 5), (0, 0), (0, 0)), mode="edge")
    reader.read = lambda raw, *a: (donor if raw else current).copy()
    ref.interior = lambda *a, **kw: mask
    ref.project = lambda m, *a: m
    monkeypatch.setattr(qp, "previews", lambda *a: (None, None))
    readers = SimpleNamespace(get=lambda k: reader)
    serial = SimpleNamespace(map=map)
    trace = dict(scan=key, z=104, stop=105, band=[96, 120])

    def run(points, policy="first"):
        return qp.sample_first(readers, ref, serial, trace, np.array(points, "i4"), policy)

    # A zero-byte center has a positive neighbor in this tile. The other XY
    # column must not influence this one's native check, even at the same Z.
    covered, fallback = (100, 0, 0), (100, 7, 64)
    other, outside = (100, 7, 192), (100, 111, 111)
    live, masked_air = (101, 0, 0), (100, 8, 0)
    unguarded, invalid = (100, 77, 7), (-1, -1, -1)
    pts = [covered, masked_air, live, other, invalid, covered, unguarded]
    a = run(pts)
    assert a[4] == dict(groups=2, native_checks=1)
    assert list(zip(*a[:4])) == [(0, 1, 3, 0), (0, 0, 3, 0), (0, 0, 1, 0),
                                (23, 1, 2, 1), (0, 0, 0, 0), (0, 1, 3, 0), (23, 1, 3, 0)]

    # This column now requires fallback. Some prior 3s become confirmed 4s.
    mixed = pts + [fallback, outside]
    b, full, backward = run(mixed), run(mixed, "full"), run(mixed[::-1])
    assert b[4] == dict(groups=2, native_checks=2)
    for field in range(4):
        np.testing.assert_array_equal(b[field], backward[field][::-1])
        np.testing.assert_array_equal(b[field], full[field])
    assert b[2].tolist() == [4, 4, 1, 2, 0, 4, 3, 2, 0]
    assert b[3].tolist() == [1, 1, 1, 1, 0, 1, 1, 1, 1]
    for i, point in enumerate(mixed):
        singleton = run([point])
        for field in (0, 1):
            assert singleton[field][0] == b[field][i]
        s, t = singleton[2][0], b[2][i]
        assert s == t or (s, t, singleton[3][0], b[3][i]) == (3, 4, 0, 1)
    # A fallback on a different Z in this same XY chunk also triggers the guard.
    c = run([covered, (104, 7, 64), live])
    assert list(zip(*c[:4])) == [(0, 1, 4, 1), (23, 1, 2, 1), (0, 0, 1, 1)]
    # A later request through the same reader must not inherit the prior decision.
    for old, again in zip(a[:4], run(pts)[:4]):
        np.testing.assert_array_equal(old, again)


def test_calibrated_comparator_reads_donor_only():
    scan = qp.SCANS["324"]
    observed = []

    def read(raw, y, x, lo, hi):
        observed.append((raw, y, x, lo, hi))
        data = np.zeros((9, 128, 128), "<u2")
        data[0, 0, 0] = scan.low + scan.width
        return data

    readers = SimpleNamespace(get=lambda k: SimpleNamespace(read=read))
    trace = dict(scan="324", z=104, stop=105, band=[96, 120])
    points = np.array([[100, 0, 0], [100, 1, 0], [108, 0, 0]])
    ct, active, src, checked, _ = qp.sample_first(
        readers, None, SimpleNamespace(map=map), trace, points, "window")
    assert observed == [(True, 0, 0, 100, 109)]
    assert ct.tolist() == [255, 0, 0] and active.tolist() == [True, True, False]
    assert (src == 5).all() and not checked.any()
