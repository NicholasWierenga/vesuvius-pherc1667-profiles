"""No real images or compiler are required to exercise this output contract."""
import json

import numpy as np
import pytest
import tifffile

from project_qualified import COMMIT, OFFSETS, export, load, project


def fixture(root):
    status = np.array([[0, 1, 2, 3], [4, 4, 4, 3]], "u1")
    ct = np.zeros((9, 2, 4), "u1")
    ct[:, status == 3] = 255  # bright warning sentinel
    ct[:, 1, 1] = np.arange(9)
    ct[:, 1, 2] = 19
    limits = np.where(status[..., None] == 4, 5., 4.).repeat(2, axis=-1)
    xyz = np.full((*status.shape, 3), 12, dtype="f4")
    direction = np.zeros_like(xyz)
    direction[..., 2] = 1
    info = dict(schema=1, product="qualified-window", accepted_status=[4], mode="bicubic",
                frame="Global native level-zero XYZ. center + offset * direction in voxel units.",
                origin_zyx=[0,0,0], ct_buffer_shape_zyx=[24,24,24], window_yxhw=[1,0,1,3],
                expected_villa=COMMIT, offsets=OFFSETS, offsets_voxels=OFFSETS,
                axes=["offset", "raster_row", "raster_column"], raster_shape_yx=[2, 4],
                results=dict(qualified=3, warning=2, complete=5, geometry=7, available=6,
                             verified_display_samples=45, window_hw=[1,3], mode="bicubic"))
    (root/"manifest.json").write_text(json.dumps(info), encoding="utf-8")
    np.savez(root/"rays.npz", valid=status>0, status=status, offsets=np.asarray(OFFSETS,"f4"),
             limits=limits, xyz=xyz, direction=direction)
    for name, a in (("layers", ct), ("status", status), ("window", ct[:,1:2,:3])):
        tifffile.imwrite(root/(name+".tif"), a, photometric="minisblack", metadata=None)
    return ct, status


def spy(stacks):
    assert stacks.shape == (9, 2, 3)
    assert not np.any(stacks == 255)
    assert np.all(stacks[:, 0, 0] == 0)
    assert np.isnan(stacks[:, 1, 0]).all()
    return np.array([[[0, 4, 19], [np.nan, 4.5, 19]],
                     [[0, 8, 19], [np.nan, 8, 19]],
                     [[0, 4, 19], [np.nan, 5, 19]]], "f4")


def test_strict_warning_exclusion_and_signed_zeros(tmp_path):
    source = tmp_path/"input"
    source.mkdir()
    _, status = fixture(source)
    dest = tmp_path/"result"
    stats = export(source, dest, spy)
    assert stats["qualified"] == 3 and stats["warnings_with_signal"] == 2
    assert stats["qualified_all_zero"] == 1 and stats["qualified_zero_slots"] == 10
    assert stats["mean_changes_if_zero_dropped"] == 2
    assert stats["median_changes_if_zero_dropped"] == 2
    assert stats["max_changes_if_zero_dropped"] == 1
    values = tifffile.imread(dest/"mean.tif")
    assert values[1, 0] == 0 and np.isnan(values[status != 4]).all()
    assert np.array_equal(tifffile.imread(dest/"valid.tif"), status == 4)
    with pytest.raises(FileExistsError):
        export(source, dest, spy)


def test_reject_relabelled_warning(tmp_path):
    _, status = fixture(tmp_path)
    status[0, 3], status[1, 0] = 4, 3
    tifffile.imwrite(tmp_path/"status.tif", status, photometric="minisblack", metadata=None)
    with pytest.raises(ValueError, match="agreement"):
        load(tmp_path)


def test_zero_qualified_never_calls_reducer(tmp_path):
    ct, status = fixture(tmp_path)
    status[status == 4] = 3
    out, counts = project(lambda _: pytest.fail("No qualified sites"), ct, status)
    assert counts["qualified"] == 0 and not out["valid"].any()
    assert np.isnan(out["mean"]).all()


@pytest.mark.parametrize("key, bad", [
    ("raster_shape_yx", [4, 2]), ("window_yxhw", [0, 1, 1, 3]),
    ("ct_buffer_shape_zyx", [2, 4, 9]), ("center_index", 3),
    ("offsets_voxels", OFFSETS[::-1]), ("accepted_status", [3, 4]),
    ("expected_villa", "wrong revision"),
])
def test_conflicting_metadata_refused_before_reduction(tmp_path, key, bad):
    src = tmp_path/"input"
    src.mkdir()
    fixture(src)
    path = src/"manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    info[key] = bad
    path.write_text(json.dumps(info), encoding="utf-8")
    with pytest.raises(ValueError):
        export(src, tmp_path/"result", lambda _: pytest.fail("Invalid input reached reducer"))
    assert not (tmp_path/"result").exists()


def test_input_is_read_only_and_stale_pages_fail(tmp_path):
    ct, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="outside"):
        export(tmp_path, tmp_path/"nested", spy)
    assert not (tmp_path/"nested").exists()
    tifffile.imwrite(tmp_path/"window.tif", ct[::-1,1:2,:3], photometric="minisblack", metadata=None)
    with pytest.raises(ValueError, match="window pixels"):
        load(tmp_path)
