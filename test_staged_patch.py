"""Synthetic tests for the bounded STOS-compatible patch adapter."""
from __future__ import annotations

import numpy as np
import pytest

from staged_patch import StagedPatch


def test_offsets_duplicates_and_zeros():
    vol = np.zeros((3,8,16),dtype=np.uint8)
    vol[1,3,11] = 99
    p = StagedPatch(vol,[100,208,24],np.full_like(vol,2))
    np.testing.assert_array_equal(p.read_voxels([101]*3,[211]*3,[35,34,35]),[99,0,99])
    np.testing.assert_array_equal(p.tiles_nonzero([101,101],[208]*2,[24,32]),[False,True])


def test_contradictory_or_unknown_provenance():
    vol = np.zeros((1,8,8),dtype=np.uint8)
    vol[0,0,1] = 24
    src = np.ones_like(vol)
    src[0,7,7] = 0
    p = StagedPatch(vol,[9,0,0],src)
    assert not p.tiles_nonzero([9],[0],[0]).item()
    with pytest.raises(ValueError):
        StagedPatch(vol,[9,0,0],np.zeros_like(vol))
    with pytest.raises(ValueError):
        StagedPatch(vol,[9,0,0],np.full_like(vol,5))


def test_bounds_tile_and_shape_errors():
    p = StagedPatch(np.zeros((3,8,16),dtype=np.uint8),[100,208,24])
    with pytest.raises(IndexError):
        p.read_voxels([99],[208],[24])
    with pytest.raises(IndexError):
        p.read_voxels([103],[208],[24])
    with pytest.raises(IndexError):
        p.tiles_nonzero([101],[208],[33])
    with pytest.raises(ValueError):
        p.tiles_nonzero([101],[208],[32],tile=0)
    with pytest.raises(ValueError):
        p.read_voxels([101.5],[208],[32])
    with pytest.raises(ValueError):
        p.read_voxels([101,102],[208],[32])


def test_load_crop_and_missing_chunk(tmp_path):
    import zarr
    dest = tmp_path/"synthetic.zarr"
    g = zarr.open_group(str(dest),mode="w",zarr_format=2)
    g.attrs["pherc1667"] = {"origin_zyx":[8,16,24]}
    for name in ("0","provenance"):
        g.create_array(name,data=np.ones((4,8,8),dtype=np.uint8),compressors=None,chunks=(4,8,8))
    p = StagedPatch.from_crop(dest)
    assert p.read_voxels([8],[16],[24]).item() == 1
    f = dest/"0"/"0.0.0"
    assert f.exists()
    f.unlink()
    with pytest.raises(zarr.errors.ChunkNotFoundError):
        StagedPatch.from_crop(dest)
