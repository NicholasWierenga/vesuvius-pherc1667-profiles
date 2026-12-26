"""Checked byte ranges for the four uncompressed, level-zero PHerc.1667 arrays."""
from __future__ import annotations

import hashlib
import json
import re
import cacheio
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/"
AWS = "https://data.aws.ash2txt.org/samples/PHerc1667/volumes/"
N = 128


@dataclass(frozen=True)
class Scan:
    volume: str
    suffix: str
    um: float
    shape: tuple[int, int, int]
    raw_depth: int
    low: int
    width: int
    gaps: tuple[tuple[int, int], ...]

    def url(self, raw):
        if raw:
            return BASE + self.volume + ".zarr"
        return AWS + self.volume + self.suffix + "-masked.zarr"

    def window(self, raw):
        if raw.dtype != np.dtype("<u2"):
            raise ValueError("Expected little-endian uint16")
        # Widen before subtraction and multiplication.
        return np.clip((raw.astype(np.int32) - self.low) * 255 // self.width,
                       0, 255).astype(np.uint8)


SCANS = {
    "791": Scan("20231117161658", "-7.910um-53keV", 7.91, (11173, 3340, 3440),
                11174, 12240, 47200, ((4222, 4606),)),
    "324": Scan("20231107190228", "-3.240um-88keV", 3.24, (26132, 7960, 8120),
                26391, 12460, 48800,
                ((1788, 2300), (2428, 2812), (11132, 11260), (19324, 19580))),
}


def validate(scan, raw, attrs, array):
    expected = dict(zarr_format=2, chunks=[128]*3, order="C", compressor=None,
                    filters=None, fill_value=0, dimension_separator="/",
                    shape=[scan.raw_depth if raw else scan.shape[0], *scan.shape[1:]],
                    dtype="<u2" if raw else "|u1")
    if array != expected:
        raise ValueError("Unexpected level-0 array metadata")
    ms, = attrs["multiscales"]
    if [a["name"] for a in ms["axes"]] != list("zyx") or ms.get("coordinateTransformations"):
        raise ValueError("Unexpected spatial axes or group transform")
    ds, = [d for d in ms["datasets"] if d["path"] == "0"]
    if ds["coordinateTransformations"] != [{"type": "scale", "scale": [1, 1, 1]}]:
        raise ValueError("Unexpected level-0 transform")


class Reader:
    """One private snapshot cache. Use a fresh directory to recheck live objects."""
    def __init__(self, scan, cache, offline=False):
        self.scan = scan
        self.root = Path(cache).resolve() / scan.volume
        self.root.mkdir(parents=True, exist_ok=True)
        self.offline = offline
        self.stats = dict(body_bytes=0, requests=0, cached=0, missing=0)
        self.versions = {}
        self.session = requests.Session()
        self.session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))))
        for raw in (False, True):
            attrs, arr = [json.loads(self._get(scan.url(raw) + "/" + f))
                          for f in (".zattrs", "0/.zarray")]
            validate(scan, raw, attrs, arr)

    def _get(self, url, span=None, optional=False):
        key = json.dumps([url, span]).encode()
        path = self.root / (hashlib.sha256(key).hexdigest() + ".bin")
        with cacheio.flight(path):
            return self._locked(url, span, optional, key, path)

    def _locked(self, url, span, optional, key, path):
        limit = span[1] - span[0] if span else 65536
        block = cacheio.read(path, limit+1056)
        if block is not None:
            digest, payload = block[:32], block[32:]
            if len(payload) > limit+1024 or digest != hashlib.sha256(key + payload).digest():
                raise ValueError(f"Cache checksum failed for {path}")
            self.stats["cached"] += 1
        else:
            if self.offline:
                raise FileNotFoundError(f"Offline cache miss for {url} {span}")
            headers = {"Accept-Encoding": "identity"}
            if span:
                headers["Range"] = f"bytes={span[0]}-{span[1]-1}"
            if url in self.versions and self.versions[url] != "missing":
                headers["If-Match"] = self.versions[url]
            with self.session.get(url, headers=headers, timeout=(10, 40), stream=True) as r:
                self.stats["requests"] += 1
                if optional and r.status_code == 404:
                    # An absent key must be an S3 NoSuchKey for THIS object.
                    body = r.raw.read(4096)
                    self.stats["body_bytes"] += len(body)
                    err = ET.fromstring(body)
                    if err.findtext("Code") != "NoSuchKey" or err.findtext("Key") != (
                            "PHerc1667/volumes/" + url.removeprefix(AWS)):
                        raise ValueError(f"Unconfirmed missing chunk {url}")
                    payload = b'["missing", ""]\n'
                else:
                    r.raise_for_status()
                    if r.status_code != (206 if span else 200):
                        raise ValueError(f"Unexpected response status {r.status_code} for {url}")
                    if r.headers.get("Content-Encoding", "identity") != "identity":
                        raise ValueError("Unexpected content encoding")
                    data = r.raw.read(limit + 1)
                    self.stats["body_bytes"] += len(data)
                    info = [r.headers.get("ETag", ""), r.headers.get("Content-Range", "")]
                    if info[0] == "missing":
                        raise ValueError("Reserved missing-object marker returned on success")
                    payload = json.dumps(info).encode() + b"\n" + data
        if len(payload) > limit+1024:
            raise ValueError("Oversized response metadata")
        header, data = payload.split(b"\n", 1)
        etag, cr = json.loads(header)
        if etag == "missing" and optional and payload == b'["missing", ""]\n':
            self.stats["missing"] += 1
            value = None
        else:
            if len(data) > limit or (span and len(data) != limit):
                raise ValueError(f"Unexpected response length for {url}")
            if span and cr != f"bytes {span[0]}-{span[1]-1}/{span[2]}":
                raise ValueError(f"Incorrect Content-Range for {url}")
            if span and not re.fullmatch(r'"[^"\s]+"', etag):
                raise ValueError("Need a strong ETag")
            value = data
        if self.versions.setdefault(url, etag) != etag:
            raise ValueError(f"Source changed during read of {url}")
        if block is None:
            cacheio.publish(path, hashlib.sha256(key + payload).digest() + payload)
        return value

    def read(self, raw, y, x, start, stop):
        """A half-open Z range of whole 128×128 XY planes. y and x index chunks."""
        sz, sy, sx = self.scan.shape
        if not (0 <= start < stop <= sz and 0 <= y < sy//N and 0 <= x < sx//N):
            raise ValueError("Only complete XY chunks within the shared grid are supported")
        typ = np.dtype("<u2" if raw else "|u1")
        step = N*N*typ.itemsize
        out = np.zeros((stop-start, N, N), dtype=typ)
        for k in range(start//N, (stop-1)//N+1):
            base = k*N
            a, b = max(base, start), min(base+N, stop)
            url = f"{self.scan.url(raw)}/0/{k}/{y}/{x}"
            data = self._get(url, ((a-base)*step, (b-base)*step, N*step), optional=not raw)
            if data is not None:
                out[a-start:b-start] = np.frombuffer(data, dtype=typ).reshape(-1, N, N)
        return out
