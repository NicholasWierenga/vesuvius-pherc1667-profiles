"""Synthetic tests for the local, private trace profile CSV reader."""
import csv

import numpy as np
import pytest
import zarr

from trace_query import export, query


A, B = "10000000000001", "10000000000002"


@pytest.fixture()
def store(tmp_path):
    path = tmp_path / "profiles.zarr"
    with zarr.config.set({"array.write_empty_chunks": True}):
        root = zarr.open_group(path, mode="w", zarr_format=2)
        root.attrs.update(format="PHerc1667 ordered profiles", version=1,
                          profile_axes=["offset", "row", "column"], offsets_voxels=list(range(-4, 5)))
        for rows, name in enumerate([A, B], 1):
            g = root.create_group(name)
            g.attrs.update(segment=name, columns=[10, 15], z=100, stop=100 + rows)
            xyz = np.zeros((rows, 5, 3))
            xyz[..., 2] = np.arange(100, 100 + rows)[:, None]
            g.create_array("xyz", data=xyz)
            for mode in ("normal", "axial"):
                part = g.create_group(mode)
                ct = np.arange(9 * rows * 5, dtype=np.uint8).reshape(9, rows, 5)
                if mode == "axial":
                    ct += 100
                src = np.full_like(ct, 4)
                tile = np.ones_like(ct)
                src[:, 0, 0] = [1, 2, 3, 4, 3, 2, 1, 1, 1]
                src[0, 0, 1] = 0
                tile[0, 0, 1:3] = 0
                ct[0, 0, 1:3] = 0
                ct[:, :, 4] = 0
                for k, v in (("ct", ct), ("provenance", src), ("tile_valid", tile)):
                    part.create_array(k, data=v, chunks=(9, 1, 2))
    return path


def test_shuffled_and_repeated_profiles(store, tmp_path):
    points, out = tmp_path / "in.csv", tmp_path / "out.csv"
    points.write_text(f"segment,z,column\n{B},101,13\n{A},100,10\n{B},101,13\n"
                      f"{A},100,11\n{A},100,12\n{B},101,14\n", encoding="utf-8-sig")
    assert export(store, points, out) == dict(profiles=6, incomplete=2)
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["index"] for r in rows] == list("012345")
    assert [r["segment"] for r in rows] == [B, A, B, A, A, B]
    assert rows[0]["max_uint8"] == rows[2]["ct_+4"] == "88"
    assert rows[1]["ct_-4"] == "0" and rows[1]["provenance_-4"] == "1"
    assert rows[1]["provenance_-3"] == "2" and rows[1]["provenance_+0"] == "3"
    assert rows[3]["ct_-4"] == "" and rows[3]["provenance_-4"] == "0"
    assert rows[4]["ct_-4"] == "0" and rows[4]["tile_valid_-4"] == "0"
    assert rows[3]["supported_slots"] == rows[4]["supported_slots"] == "8"
    assert rows[3]["max_uint8"] == rows[4]["max_uint8"] == ""
    assert rows[5]["max_uint8"] == "0" and rows[5]["complete"] == "1"
    with pytest.raises(FileExistsError):
        export(store, points, out)


def test_implicit_single_row_and_missing_chunk(store, tmp_path):
    points, out = tmp_path / "in.csv", tmp_path / "out.csv"
    points.write_text(f"segment,column\n{A},10\n")
    export(store, points, out, "axial")
    with out.open(newline="") as f:
        row = next(csv.DictReader(f))
    assert (row["z"], row["ct_-4"], row["max_uint8"]) == ("100", "100", "140")
    (store / A / "axial" / "ct" / "0.0.0").unlink()
    with pytest.raises(zarr.errors.ChunkNotFoundError):
        export(store, points, tmp_path / "missing.csv", "axial")
    with pytest.raises(zarr.errors.ChunkNotFoundError):
        query(zarr.open_group(store, mode="r"), [["segment", "column"], [A, "10"]], "axial")


def test_invalid_selection(store, tmp_path):
    points, out = tmp_path / "in.csv", tmp_path / "out.csv"
    for body in (f"segment,column\n{B},10", f"segment,column\n{A},9",
                 f"segment,z,column\n{B},101,15", f"segment,z,column\n{B},102,14",
                 "segment,column\n../x,10", "segment,column\n"):
        points.write_text(body)
        with pytest.raises(ValueError):
            export(store, points, out)
        assert not out.exists()


def test_query_rejects_inconsistent_flags_and_identity(store):
    root = zarr.open_group(store, mode="r+")
    g = root[A]
    points = [["segment", "column"], [A, "10"]]
    for field, slot in (("provenance", 0), ("tile_valid", 1)):
        data = g["normal"][field]
        data[slot, 0, 0] = 0
        with pytest.raises(ValueError, match="provenance"):
            query(root, points)
        data[slot, 0, 0] = 1
    g.attrs.update(segment=B)
    with pytest.raises(ValueError, match="segment"):
        query(root, points)
    g.attrs.update(segment=A, z=101, stop=102)
    with pytest.raises(ValueError, match="absolute Z"):
        query(root, points)
