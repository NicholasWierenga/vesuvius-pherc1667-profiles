"""Two native-coordinate methods used by Villa's STOS point eligibility check.

Inputs are little-endian CT in ZYX order. This read-only view is deliberately
bounded. It fails outside the available data instead of returning synthetic
zeros. It does not implement the training dataset or a full volume reader.
"""
from __future__ import annotations

import numpy as np


class StagedPatch:
    def __init__(self, ct, origin_zyx, provenance=None):
        ct = np.asarray(ct)
        origin = np.asarray(origin_zyx)
        if ct.ndim != 3 or min(ct.shape) <= 0 or ct.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected a nonempty uint8 or uint16 ZYX patch")
        if (origin.shape != (3,) or origin.dtype.kind not in "iu" or np.any(origin < 0)
                or np.any(origin > np.iinfo(np.int64).max)):
            raise ValueError("Need nonnegative native ZYX origin")
        if provenance is not None:
            provenance = np.asarray(provenance)
            if (provenance.shape != ct.shape or provenance.dtype != np.uint8
                    or (provenance > 4).any() or ((provenance == 0) & (ct != 0)).any()):
                raise ValueError("Invalid or contradictory CT provenance")
        self.ct = ct.view()
        self.ct.flags.writeable = False
        self.origin = origin.astype(np.int64)
        self.provenance = provenance.view() if provenance is not None else None
        if self.provenance is not None:
            self.provenance.flags.writeable = False

    @classmethod
    def from_crop(cls, path):
        """Open one bounded private repair.py export. Explicit zeros must be on disk."""
        import zarr
        with zarr.config.set({"array.read_missing_chunks": False}):
            group = zarr.open_group(str(path), mode="r")
            return cls(group["0"][:], group.attrs["pherc1667"]["origin_zyx"],
                       group["provenance"][:])

    def _indices(self, z, y, x):
        coords = np.stack((z,y,x))
        if (coords.ndim != 2 or coords.dtype.kind not in "iu" or np.any(coords < 0)
                or np.any(coords > np.iinfo(np.int64).max)):
            raise ValueError("Expected three equal-length integer vectors")
        local = coords.astype(np.int64) - self.origin[:,None]
        if (local < 0).any() or (local >= np.asarray(self.ct.shape)[:,None]).any():
            raise IndexError("STOS requested data outside the local patch")
        return tuple(local)

    def read_voxels(self, gz_K, gy_K, gx_K):
        return self.ct[self._indices(gz_K, gy_K, gx_K)]

    def tiles_nonzero(self, gz_U, gy0_U, gx0_U, tile=8):
        if not isinstance(tile, (int,np.integer)) or tile <= 0:
            raise ValueError("Tile side must be a positive integer")
        z, y, x = self._indices(gz_U, gy0_U, gx0_U)
        if (y + tile > self.ct.shape[1]).any() or (x + tile > self.ct.shape[2]).any():
            raise IndexError("Partial tile lies outside the local patch")
        t = np.arange(tile)
        idx = z[:,None,None], y[:,None,None]+t[:,None], x[:,None,None]+t
        supported = self.ct[idx].any(axis=(1,2))
        # A missing neighbor must not be mistaken for a measured zero. All
        # guard/union decisions have aligned 8x8 support in current exports.
        if self.provenance is not None:
            supported &= (self.provenance[idx] != 0).all(axis=(1,2))
        return supported
