"""Synthetic checks. Supply VESUVIUS_WHEEL to run the actual third-party reader test."""
import json
import os

import numpy as np
import pytest

from tifxyz_consumer import NORMAL, load_reader, read_profiles, reverse_slots


def test_reverse_preserves_all_stacks_and_interprets_center():
    original = np.arange(9*2*3, dtype="u1").reshape(9, 2, 3)
    a = (original, original % 5, original % 2)
    b = reverse_slots(*a)
    for old, new, restored in zip(a, b, reverse_slots(*b)):
        assert not np.shares_memory(old, new) and new.flags.c_contiguous
        assert np.array_equal(new[[0, 4, 8]], old[[8, 4, 0]])
        assert np.array_equal(restored, old)
    with pytest.raises(ValueError):
        reverse_slots(a[0], a[1], a[2][1:])


def test_unverified_wheel(tmp_path):
    f = tmp_path / "bad.whl"
    f.write_bytes(b"not a wheel")
    with pytest.raises(ValueError, match="official"):
        load_reader(f)


@pytest.mark.skipif(not os.getenv("VESUVIUS_WHEEL"), reason="Local vesuvius 0.2.4 wheel absent")
def test_official_reader(tmp_path):
    import tifffile

    reader = load_reader(os.environ["VESUVIUS_WHEEL"])
    row, col = np.indices((5, 7), dtype="f4")
    meta = dict(scale=[.5, 1/3], profiles=dict(
        format="PHerc1667 ordered profiles", version=1, offsets_voxels=list(range(-4, 5)),
        profile_axes=["offset", "row", "column"], normal=NORMAL))
    meta_file = tmp_path / "meta.json"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    def save(name, a):
        tifffile.imwrite(tmp_path / (name + ".tif"), a, metadata=None, photometric="minisblack")

    save("x", 100 + 2*col)
    save("y", 200 + 3*row)
    save("z", np.full_like(row, 300))
    ct = np.broadcast_to(np.arange(9, dtype="u1")[:, None, None], (9, 5, 7)).copy()
    src = 1 + ct % 4
    tile = np.ones_like(ct)
    ct[8, 2, 2] = src[8, 2, 2] = tile[8, 2, 2] = 0
    for i in range(9):
        for key, stack in (("d", ct), ("source", src), ("support", tile)):
            save(f"{key}{i:02d}", stack[i])
    save("complete", tile.all(0).astype("u1"))
    data = read_profiles(reader, tmp_path)
    assert data.surface.get_scale_tuple() == (1/3, .5)
    assert data.oriented.sum() == 15 and data.complete.sum() == 34
    assert np.all(data.normal_xyz[data.oriented] == [0, 0, -1])
    assert data.ct[0, 2, 1] == 8 and data.ct[4, 2, 1] == 4
    assert data.ct[8, 2, 2] == 0 and data.provenance[8, 2, 2] != 0
    assert data.ct[0, 2, 2] == 0 and data.provenance[0, 2, 2] == 0
    for a, b in zip((ct, src, tile), reverse_slots(data.ct, data.provenance, data.tile_valid)):
        assert np.array_equal(a, b)

    meta["parameterization"] = "Row-wise integer shifts"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Reindexed"):
        read_profiles(reader, tmp_path)
    del meta["parameterization"]
    meta["profiles"]["normal"] = "unrecognized"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="orientation"):
        read_profiles(reader, tmp_path)
    meta["profiles"]["normal"] = NORMAL
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "source08.tif").rename(tmp_path / "hidden.tif")
    with pytest.raises(ValueError, match="Missing TIFF channel"):
        read_profiles(reader, tmp_path)
