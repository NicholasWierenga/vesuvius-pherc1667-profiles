"""Offline checks for the native PHerc.1667 VCPS row reader. Synthetic data only."""

import io
import json

import numpy as np
import pytest
import requests

from surfaces import surface_row

SEGMENT = "12345678901234"
VOLUME = "20231107190228"


@pytest.fixture
def server(monkeypatch):
    # More than 512 bytes so a header request leaves most of the file unread.
    calls, mode = [], {}
    header = b"width: 4\nheight: 6\ndim: 3\nordered: true\ntype: double\nversion: 1\n<>\n"
    xyz = np.array([[(i + 0.25, i + 0.5, z) for i in range(4)] for z in range(10, 16)], "<f8")

    def get(self, url, *, headers, stream, timeout):
        assert stream and timeout and headers["Accept-Encoding"] == "identity"
        calls.append(url)
        response = requests.Response()
        response.url = url
        if url.endswith("meta.json"):
            response.status_code = 200
            response.raw = io.BytesIO(json.dumps({
                "uuid": SEGMENT, "volume": VOLUME, "vcps": "pointset.vcps"
            }).encode())
            return response
        assert url.endswith("pointset.vcps")
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        payload = header + xyz.tobytes()
        body = payload[start:end+1]
        if start != 0:
            assert headers["If-Match"] == '"v1"'
            if mode.get("short"):
                body = body[:-1]
            if mode.get("shift"):
                start += 1
        response.status_code = mode.get("status", 206)
        response.headers["Content-Range"] = f"bytes {start}-{end}/{len(payload)}"
        response.headers["ETag"] = '"v2"' if start and mode.get("changed") else '"v1"'
        response.raw = io.BytesIO(body)
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    return xyz, calls, mode


def test_surface_reads_exact_row_and_reuses_cache(tmp_path, server):
    xyz, calls, _ = server
    for z in [15, 10, 15]:
        row = surface_row(SEGMENT, VOLUME, z, tmp_path)
        np.testing.assert_array_equal(row, xyz[z - 10])
    assert len(calls) == 4  # metadata, prefix, two distinct rows


@pytest.mark.parametrize("mode", [{"status": 200}, {"short": True}, {"shift": True}, {"changed": True}])
def test_surface_rejects_invalid_range(tmp_path, server, mode):
    xyz, _, options = server
    options.update(mode)
    with pytest.raises(ValueError):
        surface_row(SEGMENT, VOLUME, 15, tmp_path)
    options.clear()
    np.testing.assert_array_equal(surface_row(SEGMENT, VOLUME, 15, tmp_path), xyz[-1])


def test_surface_rejects_bad_coordinates_and_ids(tmp_path, server):
    xyz, calls, _ = server
    with pytest.raises(ValueError):
        surface_row("../" + SEGMENT, VOLUME, 15, tmp_path)
    assert not calls
    with pytest.raises(ValueError, match="mismatch"):
        surface_row(SEGMENT, "20231117161658", 15, tmp_path)
    for z in [9, 16]:
        with pytest.raises(ValueError, match="outside"):
            surface_row(SEGMENT, VOLUME, z, tmp_path)
    xyz[-1, 0, 2] += 1
    with pytest.raises(ValueError, match="slice"):
        surface_row(SEGMENT, VOLUME, 15, tmp_path)
    xyz[-2, 0, 1] = np.nan
    with pytest.raises(ValueError, match="volume"):
        surface_row(SEGMENT, VOLUME, 14, tmp_path)


def test_surface_detects_corrupt_cache(tmp_path, server):
    surface_row(SEGMENT, VOLUME, 13, tmp_path)
    entry = next(tmp_path.rglob("*.bin"))
    entry.write_bytes(entry.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Damaged"):
        surface_row(SEGMENT, VOLUME, 13, tmp_path)


def test_surface_offline_and_audit(tmp_path, server):
    _, calls, _ = server
    with pytest.raises(FileNotFoundError):
        surface_row(SEGMENT, VOLUME, 10, tmp_path, offline=True)
    assert not calls
    surface_row(SEGMENT, VOLUME, 10, tmp_path)
    audit = {}
    surface_row(SEGMENT, VOLUME, 10, tmp_path, offline=True, audit=audit)
    assert len(calls) == 3 and audit["etag"] == '"v1"' and audit["segment"] == SEGMENT
    with pytest.raises(FileNotFoundError):
        surface_row(SEGMENT, VOLUME, 11, tmp_path, offline=True)
    assert len(calls) == 3
