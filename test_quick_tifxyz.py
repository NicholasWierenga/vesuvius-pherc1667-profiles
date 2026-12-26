"""Synthetic quick export must retain one schema across all three output formats."""
import sys

import numpy as np
import zarr

import check_tifxyz
import quick_profiles
import trace_core
import trace_query
import traces


def test_quick_tifxyz_export_and_guard_query(tmp_path, monkeypatch):
    segment = traces.ROWS[0][1]
    out = tmp_path / "bundle"
    (tmp_path / "surfaces" / segment).mkdir(parents=True)

    def surface_row(seg, volume, z, cache, *, offline, audit):
        assert offline and seg == segment
        audit.update(segment=seg, volume=volume, z=z, url="synthetic", etag='"fixture"')
        x = np.arange(126., 130.)
        return np.column_stack((x, np.full(4, 64.), np.full(4, z)))

    def sample(readers, ref, executor, trace, pts):
        # The left XY group skipped the guard. The right group ran it, with
        # joint support on column 2 and only default support on column 3.
        x = pts[..., 2]
        ct = (x - 100).astype("u1")
        src = np.where(x == 128, 4, 3).astype("u1")
        checked = (x >= 128).astype("u1")
        return ct, ct > 0, src, checked, dict(groups=2, native_checks=1)

    monkeypatch.setattr(trace_core, "surface_row", surface_row)
    monkeypatch.setattr(check_tifxyz, "surface_row", surface_row)
    monkeypatch.setattr(traces, "reference", lambda path: object())
    monkeypatch.setattr(quick_profiles, "sample_first", sample)
    monkeypatch.setattr(sys, "argv", [
        "traces.py", "--quick", "--tifxyz", "--offline", "--workers", "1",
        "--cache", str(tmp_path), "--bands", "synthetic.py", "--out", str(out),
        "--segment", segment, "--rows", "3", "--columns", "0", "4"])
    traces.main()

    # The independent checker compares manifest.schema, TIFF profiles and root attributes.
    result = check_tifxyz.check_strip(out, tmp_path, segment, 3, [0, 4])
    assert (result["sites"], result["normal_slots"], result["complete"]) == (12, 108, 12)
    root = zarr.open_group(out / "profiles.zarr", mode="r")
    assert root.attrs["decision_mode"] == "default-first"
    assert "guard_checked" in root.attrs and "guard_checked" not in traces.DESCRIPTION
    z = str(root[segment].attrs["midpoint"])
    points = [["segment", "z", "column"]] + [[segment, z, str(i)] for i in range(4)]
    for direction in ("axial", "normal"):
        rows = trace_query.query(root, points, direction, guard_checked=True)
        for i, row in enumerate(rows):
            assert row[17:26] == [4 if i == 2 else 3] * 9
            assert row[-9:] == [int(i >= 2)] * 9
