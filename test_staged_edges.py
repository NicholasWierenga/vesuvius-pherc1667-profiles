"""Additional synthetic checks for staged_patch. No CT or upstream source required."""
import numpy as np
import pytest
import zarr

from staged_patch import StagedPatch


@pytest.fixture
def guarded_crop(tmp_path):
    path = tmp_path / "guarded.zarr"
    ct = np.zeros((3, 16, 24), dtype="u1")
    ct[1, 7, 7], ct[2, 15, 23] = 17, 41
    src = np.full_like(ct, 2)
    src[0, :8, :8] = 0
    src[1, 0, 0] = 0
    with zarr.config.set({"array.write_empty_chunks": True}):
        root = zarr.open_group(str(path), mode="w", zarr_format=2)
        root.attrs["pherc1667"] = {"origin_zyx": [100, 208, 24]}
        for name, array in (("0", ct), ("provenance", src)):
            root.create_array(name, data=array, chunks=(1, 8, 8), compressors=None)
    return path


@pytest.mark.parametrize("array", ["0", "provenance"])
@pytest.mark.parametrize("chunk", ["0.0.0", "2.1.2"])
def test_missing_guarded_chunk(guarded_crop, array, chunk):
    assert StagedPatch.from_crop(guarded_crop).read_voxels([100], [208], [24]).item() == 0
    target = guarded_crop / array / chunk
    target.unlink()
    with zarr.config.set({"array.read_missing_chunks": True}):
        with pytest.raises(zarr.errors.ChunkNotFoundError):
            StagedPatch.from_crop(guarded_crop)
        assert zarr.config.get("array.read_missing_chunks") is True
    assert not target.exists()


def test_read_only_global_boundaries(guarded_crop):
    def snapshot():
        return {p: p.read_bytes() for p in guarded_crop.rglob("*") if p.is_file()}

    before = snapshot()
    patch = StagedPatch.from_crop(guarded_crop)
    coords = ([102, 100, 101, 102], [223, 208, 215, 223], [47, 24, 31, 47])
    readout = patch.read_voxels(*coords)
    np.testing.assert_array_equal(readout, [41, 0, 17, 41])
    readout[:] = 0
    np.testing.assert_array_equal(patch.read_voxels(*coords), [41, 0, 17, 41])
    np.testing.assert_array_equal(
        patch.tiles_nonzero([102, 101, 100], [216, 208, 208], [40, 24, 24]),
        [True, False, False])
    for z, y, x in [(99, 208, 24), (103, 208, 24), (100, 207, 24),
                    (100, 224, 24), (100, 208, 23), (100, 208, 48)]:
        with pytest.raises(IndexError):
            patch.read_voxels([z], [y], [x])
    with pytest.raises(IndexError):
        patch.tiles_nonzero([102], [217], [40])
    assert snapshot() == before


@pytest.mark.parametrize("array", ["0", "provenance"])
def test_truncated_guarded_chunk(guarded_crop, array):
    target = guarded_crop / array / "2.1.2"
    target.write_bytes(target.read_bytes()[:-1])
    with pytest.raises(ValueError):
        StagedPatch.from_crop(guarded_crop)


@pytest.mark.parametrize("bad_code", [0, 5])
def test_invalid_staged_provenance(guarded_crop, bad_code):
    target = guarded_crop / "provenance" / "2.1.2"
    target.write_bytes(target.read_bytes()[:-1] + bytes([bad_code]))
    with pytest.raises(ValueError, match="provenance"):
        StagedPatch.from_crop(guarded_crop)
