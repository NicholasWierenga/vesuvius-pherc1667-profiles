"""Offline transfer accounting against a cold synthetic HTTP ledger and real cache files."""
import io
import json

import requests

from quick_profiles import Metered
from remote import AWS, SCANS


def test_cold_keys_and_offline_replay(tmp_path, monkeypatch):
    scan = SCANS["324"]
    calls = []

    def synthetic_get(session, url, *, headers, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response.headers["ETag"] = '"source"'
        raw = url.startswith(scan.url(True))
        if url.endswith(".zattrs"):
            scale = dict(type="scale", scale=[1, 1, 1])
            axes = [dict(name=a) for a in "zyx"]
            levels = [dict(path="0", coordinateTransformations=[scale])]
            body = json.dumps(dict(multiscales=[dict(axes=axes, datasets=levels)])).encode()
        elif url.endswith(".zarray"):
            dims = [scan.raw_depth if raw else scan.shape[0], *scan.shape[1:]]
            body = json.dumps(dict(zarr_format=2, chunks=[128]*3, order="C",
                                   compressor=None, filters=None, fill_value=0,
                                   dimension_separator="/", shape=dims,
                                   dtype="<u2" if raw else "|u1")).encode()
        elif raw:
            a, b = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            response.status_code = 206
            response.headers["Content-Range"] = f"bytes {a}-{b}/{128**3 * 2}"
            body = b"z" * (b - a + 1)
        else:
            response.status_code = 404
            key = "PHerc1667/volumes/" + url.removeprefix(AWS)
            body = f"<Error><Code>NoSuchKey</Code><Key>{key}</Key></Error>".encode()
        response.raw = io.BytesIO(body)
        calls.append((url, headers.get("Range"), response.status_code, len(body)))
        return response

    monkeypatch.setattr(requests.Session, "get", synthetic_get)
    for offline in (False, True):
        readers = Metered(tmp_path, offline)
        try:
            for _ in range(2):
                r = readers.get("324")
                r.read(True, 0, 0, 126, 130)   # crosses an object boundary
                r.read(True, 0, 0, 126, 130)   # flank LRU hit
                r.read(True, 0, 0, 127, 129)   # overlaps, two new exact ranges
                r.read(False, 0, 0, 128, 132)  # confirmed absent object
                readers.local.sessions.clear()  # simulate the next independent reader
            readers.versions()
            counts = readers.ledger.counts()
            assert len(calls) == len(set(c[:2] for c in calls)) == 9
            assert len(list(tmp_path.rglob("*.bin"))) == len(calls)
            assert counts == dict(requests=9, sparse=1, logical_reads=18,
                                  payload_bytes=sum(n for _, _, s, n in calls if s != 404))
            actual = sum(r.stats["body_bytes"] for r in readers.created)
            assert actual == (0 if offline else sum(n for _, _, _, n in calls))
        finally:
            readers.close()
