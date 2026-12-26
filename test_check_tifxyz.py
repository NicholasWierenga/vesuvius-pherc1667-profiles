"""Round-trip a synthetic strip. The reader and exporter use different tangents."""
import json

import numpy as np
import pytest
import tifffile
import zarr

import check_tifxyz as check
from trace_core import geometry
from traces import DESCRIPTION, serialize, write_surface


def test_offline_strip_and_failures(tmp_path, monkeypatch):
    key, segment, index, first, _ = check.ROWS[0]
    scan = check.SCANS[key]
    a, b = scan.gaps[index]
    mid = (max(first, a) + b) // 2
    trace = dict(segment=segment, scan=key, volume=scan.volume, band=[a, b], pitch_um=scan.um,
                 masked=scan.url(False), original=scan.url(True), z=mid - 1, stop=mid + 2,
                 midpoint=mid, columns=[2, 6], url="synthetic", etag='"v1"')
    z, x = np.mgrid[mid-2:mid+3, 2:10]
    grid = np.stack([x * 3., x**2 + 12. + .2 * (z-mid), z], axis=-1)
    xyz, normals, pts = geometry(grid, slice(2, 6))
    data = np.arange(pts[..., 0].size, dtype="u1").reshape(pts.shape[:-1])
    data[:, :, 0, 0] = 0
    active = data > 0
    sources = active.astype("u1") * 2
    with zarr.config.set({"array.write_empty_chunks": True}):
        g = zarr.open_group(tmp_path / "profiles.zarr", mode="w", zarr_format=2)
        g.attrs.update(DESCRIPTION)
        seen = serialize(g, trace, xyz, normals, pts, {"union": data}, {"union": active}, sources)
    write_surface(tmp_path, trace, xyz, data, active, sources)
    manifest = dict(schema=DESCRIPTION, results=[seen])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "surfaces" / segment).mkdir(parents=True)

    def fake_row(seg, vol, native_z, cache, *, offline, audit):
        assert offline and (seg, vol, cache) == (segment, scan.volume, tmp_path)
        audit.update(url=trace["url"], etag=trace["etag"])
        return grid[native_z - mid + 2]

    monkeypatch.setattr(check, "surface_row", fake_row)
    args = (tmp_path, tmp_path, segment, 3)
    result = check.check_strip(*args, [2, 6])
    assert (result["sites"], result["complete"], result["normal_slots"]) == (12, 11, 108)
    with pytest.raises(ValueError, match="origin"):
        check.check_strip(*args, [1, 5])
    sidecar = tmp_path / (segment + ".tifxyz") / "d04.tif"
    saved = sidecar.read_bytes()
    tifffile.imwrite(sidecar, data[1, 5], photometric="minisblack", metadata=None)
    with pytest.raises(ValueError, match="d04.tif"):
        check.check_strip(*args, [2, 6])
    sidecar.write_bytes(saved)
    group = tmp_path / "profiles.zarr" / segment / "normal" / "ct"
    chunk, = (p for p in group.iterdir() if not p.name.startswith("."))
    chunk.unlink()
    with pytest.raises(ValueError, match="ct storage"):
        check.check_strip(*args, [2, 6])
