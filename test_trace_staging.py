"""An interrupted multi-segment export must not publish a partial store."""
import errno
from types import SimpleNamespace

import numpy as np
import pytest

import traces


def test_interrupted_trace_export(tmp_path, monkeypatch):
    cache, upstream, out = (tmp_path / name for name in ("cache", "upstream", "output"))
    for folder in (cache, upstream):
        folder.mkdir()
    bands = upstream / "bands.py"
    bands.write_bytes(b"# synthetic")
    (cache / "fixture.bin").write_bytes(b"unchanged")

    def snapshot():
        return {p.relative_to(tmp_path): p.read_bytes() if p.is_file() else None
                for p in tmp_path.rglob("*")}

    before = snapshot()
    opts = SimpleNamespace(cache=cache, bands=bands, out=out, offline=True, workers=1,
                           segment=None, rows=1, columns=None, tifxyz=False)
    xyz = np.ones((1, 2, 3))
    ct = np.ones((2, 9, 1, 2), dtype="u1")
    pts = np.ones(ct.shape + (3,), dtype="i4")
    monkeypatch.setattr(traces, "ROWS", [("test", "first"), ("test", "second")])
    monkeypatch.setattr(traces, "reference", lambda path: object())
    monkeypatch.setattr(traces, "grid_for", lambda spec, *args:
                        ({"segment": spec[1]}, xyz, xyz, pts, None))
    monkeypatch.setattr(traces, "sample_grid", lambda *args:
                        ({"union": ct}, {"union": ct.astype(bool)}, ct))
    write = traces.write_array

    def fail_second(group, name, data, axes):
        if group.path == "second" and name == "normal_xyz":
            assert not out.exists()
            assert any(tmp_path.glob("*/bundle/profiles.zarr/first/normal/complete/.zarray"))
            raise OSError(errno.ENOSPC, "synthetic disk full")
        write(group, name, data, axes)

    monkeypatch.setattr(traces, "write_array", fail_second)
    with pytest.raises(OSError, match="synthetic disk full"):
        traces.export(opts)
    assert not out.exists()
    assert snapshot() == before
