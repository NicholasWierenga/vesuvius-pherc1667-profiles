"""Synthetic orientation regression. No wheel, compiler, CT or data server needed."""
import numpy as np
import pytest

from tifxyz_consumer import reverse_slots
from vc_project import prepare, project


def _oracle(layers):
    """Tiny independent CPU oracle for the three order-neutral reductions."""
    out = np.full((3, *layers.shape[1:]), np.nan, dtype="f4")
    for idx in np.ndindex(layers.shape[1:]):
        vals = sorted(float(x) for x in layers[(slice(None), *idx)] if np.isfinite(x))
        if vals:
            out[(slice(None), *idx)] = sum(vals)/len(vals), vals[-1], vals[len(vals)//2]
    return out


def _example():
    # Two complete profiles, one with a repeated address, plus a partial profile.
    ct = np.array([[10, 10, 20, 40, 0, 30, 55, 100, 200],
                   [2, 11, 22, 44, 31, 67, 23, 15, 42],
                   [3, 6, 12, 0, 18, 21, 0, 0, 0]], dtype="u1").T[:, None, :]
    src = np.full_like(ct, 4)
    src[:, 0, 2] = [2, 3, 4, 2, 3, 4, 0, 0, 0]
    support = (src > 0).astype("u1")
    zyx = np.moveaxis(np.indices(ct.shape, dtype="i4"), 0, -1).copy()
    zyx[1, 0, 0] = zyx[0, 0, 0]
    return ct, src, support, zyx


@pytest.mark.parametrize("weight, minimum", [("slots", 1), ("slots", 9), ("voxels", 1), ("voxels", 9)])
def test_aligned_reversal_keeps_composites_but_changes_signed_contrast(weight, minimum):
    ct, src, support, coords = _example()
    rev = (*reverse_slots(ct, src, support), coords[::-1])
    for old, new in zip((ct, src, support, coords), rev, strict=True):
        np.testing.assert_array_equal(new, old[::-1])
        np.testing.assert_array_equal(new[4], old[4])
    out, summary = project(_oracle, ct, src, support, coords, weight, minimum)
    back, after = project(_oracle, *rev, weight, minimum)
    assert summary == after
    for key in out:
        np.testing.assert_array_equal(out[key], back[key])
    assert out["supported_slots"].tolist() == [[9, 9, 6]]
    assert out["distinct_voxels"].tolist() == [[8, 9, 6]]
    assert int(ct[8, 0, 0]) - int(ct[0, 0, 0]) == 190
    assert int(rev[0][8, 0, 0]) - int(rev[0][0, 0, 0]) == -190


def test_stale_support_provenance_or_address_fails_on_asymmetric_examples():
    ct, src, support, coords = _example()
    rc, rs, rv = reverse_slots(ct, src, support)
    # Reversing CT alone keeps the complete flags but misassigns six slots.
    assert np.array_equal(support.all(0), rv.all(0))
    assert np.count_nonzero(rv != support) == 6
    for source, tiles in ((src, support), (src, rv), (rs, support)):
        with pytest.raises(ValueError, match="Inconsistent CT"):
            prepare(rc, source, tiles, coords[::-1])
    with pytest.raises(ValueError, match="Different measurements"):
        prepare(rc, rs, rv, coords)
    # Every support flag can be valid. The scalar output then cannot certify sign.
    a, _ = project(_oracle, ct[:, :, 1:2], src[:, :, 1:2], support[:, :, 1:2],
                   coords[:, :, 1:2], "slots", 9)
    b, _ = project(_oracle, rc[:, :, 1:2], src[:, :, 1:2], support[:, :, 1:2],
                   coords[:, :, 1:2], "slots", 9)
    for key in ("mean", "max", "median"):
        np.testing.assert_array_equal(a[key], b[key])
