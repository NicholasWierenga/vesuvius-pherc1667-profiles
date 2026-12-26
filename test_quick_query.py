"""The quick CSV path must read native check flags even when they are not printed."""
import csv
import sys

import numpy as np
import pytest
import zarr

import trace_query as tq


SEGMENT = "10000000000001"


@pytest.fixture
def quick(tmp_path):
    path = tmp_path / "profiles.zarr"
    root = zarr.open_group(path, mode="w", zarr_format=2)
    root.attrs.update(format="PHerc1667 ordered profiles", version=1,
                      profile_axes=["offset", "row", "column"], offsets_voxels=list(range(-4, 5)),
                      decision_mode="default-first")
    g = root.create_group(SEGMENT)
    g.attrs.update(segment=SEGMENT, columns=[10, 12], z=20, stop=21, decision_mode="default-first")
    g.create_array("xyz", data=np.full((1, 2, 3), 20.0))
    family = g.create_group("axial")
    ct = np.full((9, 1, 2), 15, dtype="u1")
    src = np.full_like(ct, 3)
    src[0, 0, 1] = 4
    checked = np.zeros_like(ct)
    checked[:, :, 1] = 1
    with zarr.config.set({"array.write_empty_chunks": True}):
        for name, data in (("ct", ct), ("provenance", src), ("tile_valid", np.ones_like(ct)),
                           ("guard_checked", checked)):
            family.create_array(name, data=data, chunks=(9, 1, 1), compressors=None)
    points = tmp_path / "points.csv"
    points.write_text(f"segment,column\n{SEGMENT},11\n{SEGMENT},10\n{SEGMENT},11\n")
    return path, points, tmp_path / "out.csv"


def test_guard_checked_opt_in(quick, monkeypatch):
    store, points, out = quick
    plain = out.with_name("plain.csv")
    tq.export(store, points, plain, "axial")
    monkeypatch.setattr(sys, "argv", ["trace_query.py", "--store", str(store), "--points",
                                    str(points), "--out", str(out), "--direction", "axial",
                                    "--guard-checked"])
    tq.main()
    with plain.open(newline="") as f, out.open(newline="") as extended:
        rows, extra = list(csv.reader(f)), list(csv.reader(extended))
    assert rows[0] == tq.HEADER and len(rows[0]) == 35
    assert [row[:-9] for row in extra] == rows
    assert extra[0][-9:] == [f"guard_checked_{d:+d}" for d in range(-4, 5)]
    assert [r[-9:] for r in extra[1:]] == [["1"] * 9, ["0"] * 9, ["1"] * 9]


@pytest.mark.parametrize("fault", ["missing", "truncated", "not_binary", "native", "both",
                                    "array_missing", "shape", "dtype", "mode"])
def test_guard_checked_validation_even_without_cli_flag(quick, fault):
    store, points, out = quick
    root = zarr.open_group(store, mode="r+")
    segment = root[SEGMENT]
    group = segment["axial"]
    chunk = store / SEGMENT / "axial" / "guard_checked" / "0.0.0"
    if fault == "missing":
        chunk.unlink()
    elif fault == "truncated":
        chunk.write_bytes(chunk.read_bytes()[:-1])
    elif fault == "not_binary":
        group["guard_checked"][0, 0, 0] = 2
    elif fault in ("native", "both"):
        group["provenance"][0, 0, 0] = 2 if fault == "native" else 4
    elif fault == "mode":
        del segment.attrs["decision_mode"]
    else:
        del group["guard_checked"]
        if fault != "array_missing":
            shape = (8, 1, 2) if fault == "shape" else (9, 1, 2)
            group.create_array("guard_checked", shape=shape, dtype="u2" if fault == "dtype" else "u1")
    error = zarr.errors.ChunkNotFoundError if fault == "missing" else ValueError
    with pytest.raises(error):
        tq.export(store, points, out, "axial")
    assert not out.exists()


def test_legacy_does_not_infer_check_flags(quick):
    store, points, out = quick
    root = zarr.open_group(store, mode="r+")
    del root.attrs["decision_mode"]
    del root[SEGMENT].attrs["decision_mode"]
    del root[SEGMENT]["axial"]["guard_checked"]
    with pytest.raises(ValueError, match="requires a quick store"):
        tq.export(store, points, out, "axial", guard_checked=True)
    assert not out.exists()
    assert tq.export(store, points, out, "axial") == dict(profiles=3, incomplete=0)
