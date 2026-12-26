"""Synthetic-only safety and interoperability tests. No live data or network."""
import io
import json
from pathlib import Path

import numpy as np
import pytest
import requests
import zarr

from remote import AWS, N, Reader, SCANS, validate
from repair import agreement, apply, export, patch
from surface_crop import locate


@pytest.mark.parametrize("key,first,cutoff", [("791", 12426, 24087), ("324", 12652, 24708)])
def test_window_exhaustive(key, first, cutoff):
    scan = SCANS[key]
    u = np.arange(65536, dtype="<u2")
    v = scan.window(u)
    assert (v[u < scan.low] == 0).all()
    assert (v[u >= scan.low+scan.width] == 255).all()
    assert np.all((v >= 64) == (u >= cutoff))
    assert np.all((v > 0) == (u >= first))
    assert np.all(np.diff(v.astype(int)) >= 0)
    with pytest.raises(ValueError):
        scan.window(v)


class ArrayReader:
    def __init__(self, fail=False, wrong=False):
        self.scan = SCANS["791"]
        self.start, self.end = self.scan.gaps[0]
        self.versions = {}
        self.stats = {}
        self.fail, self.wrong = fail, wrong

    def read(self, raw, y, x, a, b):
        inside = self.start <= a < b <= self.end
        if self.fail and raw and inside:
            raise OSError("unavailable")
        data = np.random.default_rng([y, x, a]).integers(17000, 50000, (b-a, N, N), dtype="<u2")
        if raw:
            return data[:, :, ::-1] if self.wrong else data
        if inside:
            data = np.zeros(data.shape, np.uint8)
            data[-1, 2, 3] = 139
            return data
        return self.scan.window(data)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_negative_controls(axis):
    r = ArrayReader()
    u = r.read(True, 0, 0, 0, 4)
    m = r.scan.window(u)
    assert agreement(r.scan, (m, u))["accepted"]
    assert not agreement(r.scan, (m, np.roll(u, 1, axis=axis)))["accepted"]
    assert not agreement(r.scan, (m, np.flip(u, axis=axis)))["accepted"]
    assert not agreement(r.scan, (m, u.swapaxes(1, 2)))["accepted"]
    u.fill(22000)
    assert not agreement(r.scan, (r.scan.window(u), u))["accepted"]


def test_flank_exterior_and_ambiguous():
    r = ArrayReader()
    u = r.read(True, 0, 0, 0, 4)
    m = r.scan.window(u)
    m[0, 4, 2] = 0
    assert not agreement(r.scan, (m, u))["accepted"]
    a = r.start
    r.wrong = True
    ct, src, info = patch(r, 0, 0, (a, r.end), a, a+3)
    assert info["abstained_planes"] == 2 and info["recovered_planes"] == 0
    assert not src[:2].any() and ct[-1, 2, 3] == 139 and (src[-1] == 1).all()


def test_sparse_donor_and_missing_source():
    m = np.zeros((2, N, N), np.uint8)
    u = np.zeros_like(m, dtype="<u2")
    u[0, :80] = 25000
    u[1] = 25000
    ct, src = apply(SCANS["324"], True, m, u)
    assert not ct[0].any() and not src[0].any() and (src[1] == 2).all()
    with pytest.raises(ValueError):
        apply(SCANS["324"], True, m, None)


def test_real_zarr_roundtrip_preserves_context_and_partial_planes(tmp_path):
    r = ArrayReader()
    a, b = r.start, r.end
    dest = tmp_path/"patch.zarr"
    args = r, dest, (a, b), (a-4, b+4), (2, 1), (1, 2)
    export(*args)
    out = zarr.open_group(str(dest), mode="r")
    assert out.attrs["pherc1667"]["origin_zyx"] == [a-4, 256, 128]
    assert out.attrs["multiscales"][0]["datasets"][0]["path"] == "0"
    ct, src = out["0"][:], out["provenance"][:]
    assert ct.shape == src.shape == (392, 128, 256)
    for j in (0, 1):
        part = ct[:, :, j*N:(j+1)*N]
        assert np.array_equal(part[:4], r.read(False, 2, j+1, a-4, a))
        assert np.array_equal(part[-4:], r.read(False, 2, j+1, b, b+4))
        assert np.array_equal(part[4:-5], r.scan.window(r.read(True, 2, j+1, a, b))[:-1])
        assert part[-5, 2, 3] == 139 and np.count_nonzero(part[-5]) == 1
    assert (src[:4] == 1).all() and (src[-5:] == 1).all() and (src[4:-5] == 2).all()
    with pytest.raises(FileExistsError):
        export(*args)


def test_bad_input_leaves_no_output(tmp_path):
    r = ArrayReader(fail=True)
    a, b = r.start, r.end
    with pytest.raises(OSError):
        export(r, tmp_path/"bad", (a, b), (a, b), (3, 4), (1, 1))
    assert not list(tmp_path.iterdir())
    for band, z in [((a-1, b), (a, b)), ((a, b), (a-5, b)), ((a, b), (b, b+1))]:
        with pytest.raises(ValueError):
            patch(r, 3, 4, band, *z)


def test_selector():
    xyz = np.array([[2, 4, 10], [129.1, 140, 10], [130, 141, 10]])
    assert locate(xyz, None, (20, 256, 256)) == ((1, 1), 2)
    assert locate(xyz, 0, (20, 256, 256)) == ((0, 0), 1)
    with pytest.raises(ValueError):
        locate(xyz, -1, (20, 256, 256))


def test_grid():
    scan = SCANS["324"]
    arr = dict(zarr_format=2, chunks=[N]*3, shape=[26391, 7960, 8120], dtype="<u2",
               order="C", compressor=None, filters=None, fill_value=0, dimension_separator="/")
    attrs = {"multiscales": [dict(axes=[dict(name=v) for v in "zyx"],
             datasets=[dict(path="0", coordinateTransformations=[dict(type="scale", scale=[1]*3)])])]}
    validate(scan, True, attrs, arr)
    for change in [dict(dtype=">u2"), dict(shape=list(scan.shape)), dict(compressor="gzip")]:
        with pytest.raises(ValueError):
            validate(scan, True, attrs, arr | change)
    attrs["multiscales"][0]["axes"].reverse()
    with pytest.raises(ValueError):
        validate(scan, True, attrs, arr)


@pytest.fixture
def fake_reader(tmp_path, monkeypatch):
    r = Reader.__new__(Reader)
    r.session = requests.Session()
    r.stats = dict(cached=0, missing=0, requests=0, body_bytes=0)
    r.root, r.versions, r.offline, r.scan = Path(tmp_path), {}, False, SCANS["791"]
    state = dict(status=206, etag='"1"', span="bytes 0-3/8", data=b"ABCD")

    def get(url, headers, stream, timeout):
        resp = requests.Response()
        resp.status_code = state["status"]
        resp.headers.update({"ETag": state["etag"], "Content-Range": state["span"]})
        resp.raw = io.BytesIO(state["data"])
        return resp
    monkeypatch.setattr(r.session, "get", get)
    return r, state


@pytest.mark.parametrize("change", [dict(status=200), dict(data=b"abc"),
                                    dict(span="bytes 1-4/8"), dict(etag=""),
                                    dict(etag="missing"), dict(etag='"a", "b"'),
                                    dict(etag='"'+"x"*1024+'"')])
def test_bad_ranges(fake_reader, change):
    r, state = fake_reader
    state.update(change)
    with pytest.raises(ValueError):
        r._get("test", (0, 4, 8), optional=True)
    assert not list(r.root.iterdir())


def test_changed_version_and_cache(fake_reader):
    r, state = fake_reader
    assert r._get("test", (0, 4, 8)) == b"ABCD"
    state.update(etag='"2"', span="bytes 4-7/8")
    with pytest.raises(ValueError, match="changed"):
        r._get("test", (4, 8, 8))
    r.offline = True
    assert r._get("test", (0, 4, 8)) == b"ABCD"
    with pytest.raises(FileNotFoundError):
        r._get("test", (4, 8, 8))
    next(r.root.glob("*.bin")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        r._get("test", (0, 4, 8))


def test_only_confirmed_mask_404_can_be_missing(fake_reader):
    r, state = fake_reader
    state.update(status=404, data=b"<Error><Code>NoSuchKey</Code><Key>PHerc1667/volumes/test</Key></Error>")
    assert r._get(AWS+"test", (0, 4, 8), optional=True) is None
    with pytest.raises(ValueError, match="Unconfirmed"):
        r._get(AWS+"different", (0, 4, 8), optional=True)
    with pytest.raises(requests.HTTPError):
        r._get("original", (0, 4, 8))
    state.update(status=403)
    with pytest.raises(requests.HTTPError):
        r._get(AWS+"private", (0, 4, 8), optional=True)


def test_guard_checks_four_sides_and_corners():
    from halo import adjacent, guard
    for r, c in [(15, 23), (32, 23), (23, 15), (23, 32),
                 (15, 15), (15, 32), (32, 15), (32, 32)]:
        mask = np.ones((48, 48), bool)
        mask[r, c] = False
        near = adjacent(mask)
        assert near.sum() == 255
        rows, cols = np.indices((16, 16)) + 16
        expected = np.maximum(abs(rows-r), abs(cols-c)) > 16
        assert np.array_equal(guard(mask, 16), expected)


def test_provenance_partial_slices_and_survivors(monkeypatch):
    import halo
    r = ArrayReader()
    def neighborhood(*args):
        active = np.ones((48, 48), bool)
        agreement = active.copy()
        agreement[0, 0] = False
        return active, agreement
    monkeypatch.setattr(halo, "neighborhood", neighborhood)
    a, b = r.scan.gaps[0]
    ct, src, audit = patch(r, 2, 3, (a, b), a, a+3)
    assert not src[:2, :8, :8].any()
    assert not ct[:2, :8, :8].any()
    assert (src[:2, 8:, :] == 2).all()
    assert audit["supplied_voxels"] == 2*(128**2-64)
    assert audit["unresolved_voxels"] == 128
    assert audit["partial_planes"] == 2 and audit["abstained_planes"] == 0
    assert audit["recovered_planes"] == 0 and audit["input_live_planes"] == 1
    assert ct[2, 2, 3] == 139 and (src[2] == 1).all()


def test_sample_global_order_and_abstention(monkeypatch):
    import halo
    from sample import sample
    r = ArrayReader()
    def neighborhood(*args):
        v = np.ones((48,48), bool)
        v[0,0] = False
        return v, v
    monkeypatch.setattr(halo, "neighborhood", neighborhood)
    a, b = r.scan.gaps[0]
    rows = sample(r, [[a+1, 258, 387], [a, 256, 384], [a, 266, 395], [a, 266, 395]])
    assert rows[0]["ct_uint8"] == 139 and rows[0]["provenance"] == 1
    assert rows[1]["abstained"] and rows[1]["ct_uint8"] is None
    assert rows[1]["at_least_64"] is None and not rows[1]["tile_valid"]
    assert rows[2]["provenance"] == 2 and rows[3]["ct_uint8"] == rows[2]["ct_uint8"]
    for bad in [[[a-1, 1, 2]], [[a, np.nan, 2]], [[a, -1, 1]], [[b, 2, 2]], []]:
        with pytest.raises(ValueError):
            sample(r, bad)


def test_no_accepted_columns_can_be_reported():
    from report import ROOT, report
    blind = json.loads((ROOT/"blind.json").read_text())
    blind[0].update(accepted=0, min_negative=None)
    live = json.loads((ROOT/"live.json").read_text())
    text, _ = report(blind, live)
    assert "— |" in text.split("## Every hidden slab")[1].split("## Actual gaps")[0]
