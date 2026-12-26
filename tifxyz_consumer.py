"""Read private PHerc.1667 TIFF profiles in vesuvius 0.2.4 stored-grid normal order."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types

import numpy as np


WHEEL = "d251c81b7b5e0bc1cc91589e9fdb6d795f71c4898161fa3b80e9fe52d27539a1"
OFFSETS = list(range(-4, 5))
NORMAL = "unit cross(column tangent, row tangent), no recto convention"


def load_reader(wheel):
    """Import only the unchanged reader.py and types.py from a separately supplied wheel."""
    wheel = Path(wheel).resolve(strict=True)
    with wheel.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WHEEL:
            raise ValueError("Expected the official vesuvius-0.2.4-py3-none-any.whl")
    name = "_pherc1667_vesuvius024_tifxyz"
    package = types.ModuleType(name)
    package.__path__ = [str(wheel / "vesuvius" / "tifxyz")]
    sys.modules.setdefault(name, package)
    return importlib.import_module(name + ".reader").TifxyzReader


@dataclass(frozen=True)
class Profiles:
    surface: object
    normal_xyz: np.ndarray
    ct: np.ndarray
    provenance: np.ndarray
    tile_valid: np.ndarray
    complete: np.ndarray

    @property
    def oriented(self):
        """Stored-grid normals are undefined on the outside row and column boundaries."""
        return np.isfinite(self.normal_xyz).all(axis=-1)


def reverse_slots(ct, provenance, tile_valid):
    """Reverse offset order together. Return contiguous copies, leaving originals untouched."""
    if ct.ndim != 3 or ct.shape[0] != 9 or ct.shape != provenance.shape or ct.shape != tile_valid.shape:
        raise ValueError("Expected three equally shaped 9 x rows x columns arrays")
    return tuple(a[::-1].copy() for a in (ct, provenance, tile_valid))


def read_profiles(reader_class, folder):
    """Native grid only. Reverse all three stacks into the reader's normal order."""
    return _read_layers(reader_class, folder, shifted=False)


def _read_layers(reader_class, folder, *, shifted):
    """Decode channels. The ribbon audit separately verifies any reindexed rays."""
    reader = reader_class(folder)
    surface = reader.read(validate=True)
    schema = surface.extra["profiles"]
    if (surface.resolution != "stored" or schema["format"] != "PHerc1667 ordered profiles"
            or schema["version"] != 1 or schema["offsets_voxels"] != OFFSETS
            or schema["profile_axes"] != ["offset", "row", "column"] or schema["normal"] != NORMAL):
        raise ValueError("Unexpected profile orientation or grid")
    names = set(reader.list_extra_channels())
    reindex = {"native_u", "sample_nx", "sample_ny", "sample_nz"}
    trace = surface.extra.get("source_trace", {})
    marked = ("parameterization" in surface.extra or bool(names & reindex)
              or "row_start_columns" in trace or "parent_columns" in trace)
    if marked != shifted or (shifted and not reindex <= names):
        raise ValueError("Reindexed ribbon requires separate native_u and sampling-ray verification")

    def layer(name):
        if name not in names:
            raise ValueError(f"Missing TIFF channel {name}")
        a = reader.read_extra_channel(name)
        if a.shape != surface.shape or a.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 stored-grid layer for {name}")
        return a

    ct, src, tile = reverse_slots(*(
        np.stack([layer(f"{prefix}{i:02d}") for i in range(9)]) for prefix in ("d", "source", "support")))
    complete = layer("complete")
    if ((src > 4).any() or (tile > 1).any() or ((src == 0) & (tile != 0)).any()
            or ((tile == 0) & (ct != 0)).any() or not np.array_equal(complete, tile.all(0))):
        raise ValueError("Inconsistent support or provenance channels")
    normal = np.stack(surface.compute_normals(), axis=-1)
    return Profiles(surface, normal, ct, src, tile, complete)


def audit(reader_class, bundle):
    """Cross-check the public reader against the companion Zarr, reporting counts only."""
    import zarr

    root = zarr.open_group(bundle / "profiles.zarr", mode="r")
    reports = []
    for folder in sorted(bundle.glob("*.tifxyz")):
        data = read_profiles(reader_class, folder)
        surface = data.surface
        g = root[folder.stem]
        trace = surface.extra["source_trace"]
        start, stop = trace["columns"]
        xyz = g["xyz"][:]
        zyx = surface.get_zyxs(stored_resolution=True)
        if (g.attrs.asdict() != trace or trace["volume"] != surface.extra["volume_uuid"]
                or trace["segment"] != folder.stem or surface.extra["profiles"] != root.attrs.asdict()
                or not np.array_equal(zyx, xyz[..., ::-1].astype("f4"))
                or not np.all(zyx[..., 0] == np.arange(trace["z"], trace["stop"])[:, None])
                or surface.shape != (trace["stop"] - trace["z"], stop - start)):
            raise ValueError("Stored coordinates or metadata disagree")
        # The reader returns row, column scale as grid intervals per voxel.
        scale = [1/np.median(np.linalg.norm(np.diff(xyz, axis=i), axis=-1)) for i in (0, 1)]
        if not np.allclose(surface.get_scale_tuple(), scale, rtol=1e-10, atol=0):
            raise ValueError("Incorrect or transposed surface scale")
        stored = g["normal"]
        back = reverse_slots(data.ct, data.provenance, data.tile_valid)
        for key, a in zip(("ct", "provenance", "tile_valid"), back):
            if not np.array_equal(a, stored[key][:]):
                raise ValueError(f"Slot round trip failed for {key}")
        if not np.array_equal(data.complete, stored["complete"][:]):
            raise ValueError("Completion mask disagrees")
        finite = data.oriented
        a = data.normal_xyz[finite].astype("f8")
        b = g["normal_xyz"][:][finite]
        if not len(a):
            raise ValueError("No stored-grid interior normals to check")
        cos = (a*b).sum(1)/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
        if not np.all(cos < 0):
            raise ValueError("Normals are not consistently opposite")
        reports.append(dict(rows=surface.shape[0], columns=surface.shape[1], pitch_um=trace["pitch_um"],
                            valid_quads=int(surface.valid_quad_mask.sum()), checked_layers=28,
                            slots=data.ct.size, unresolved=int((data.provenance == 0).sum()),
                            supported_zero=int(((data.ct == 0) & (data.tile_valid != 0)).sum()),
                            complete=int(data.complete.sum()), normal_defined=len(a),
                            normal_undefined=int((~finite).sum()),
                            complete_with_normal=int(data.complete[finite].sum()),
                            min_reversed_cosine=round(float((-cos).min()), 9)))
    if not reports:
        raise ValueError("No tifxyz sidecars found")
    return reports


def main():
    import zarr

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--wheel", type=Path, required=True)
    cli.add_argument("--bundle", type=Path, required=True, action="append")
    args = cli.parse_args()
    reader = load_reader(args.wheel)
    with zarr.config.set({"array.read_missing_chunks": False}):
        print(json.dumps([audit(reader, p) for p in args.bundle], allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
