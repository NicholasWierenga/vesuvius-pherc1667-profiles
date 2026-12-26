"""Read a native PHerc.1667 ordered segmentation row by HTTP byte range.

Keep the cache and returned points private under the EduceLab-Scrolls terms
(https://dl.ash2txt.org/LICENSE.txt). No CT, PPM, or label files are read.
"""

from __future__ import annotations

import hashlib
import json
import operator
import cacheio
from pathlib import Path
import re

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


_ROOT = "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths"
# Native XYZ sizes from PHerc1667.volpkg/volumes/{volume}/meta.json
_SIZES = {"20231117161658": (3440, 3340, 11174), "20231107190228": (8120, 7960, 26391)}
_HEADER_BYTES = 512
_POINT_BYTES = 24


def _read(session, folder, url, span=None, version=None, offline=False):
    """Fetch metadata or an inclusive byte span. Check cached responses too."""
    key = json.dumps([url, span, version]).encode()
    target = folder / (hashlib.sha256(key).hexdigest() + ".bin")
    with cacheio.flight(target):
        return _locked(session, url, span, version, offline, key, target)


def _locked(session, url, span, version, offline, key, target):
    limit = 4096 if span is None else span[1] - span[0] + 1
    block = cacheio.read(target, limit + 1024)

    if block is None:
        if offline:
            raise FileNotFoundError(f"Offline surface cache miss for {url} {span}")
        headers = {"Accept-Encoding": "identity"}
        if span is not None:
            headers["Range"] = f"bytes={span[0]}-{span[1]}"
        if version is not None:
            headers["If-Match"] = version
        with session.get(url, headers=headers, stream=True, timeout=(8, 30)) as r:
            r.raise_for_status()
            if r.status_code != (200 if span is None else 206):
                raise ValueError("Server did not honor the surface request")
            if r.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("Encoded surface response")
            info = [r.headers.get("Content-Range", ""), r.headers.get("ETag", "")]
            data = r.raw.read(limit + 1)
        body = json.dumps(info).encode() + b"\n" + data
        if len(data) > limit or len(body) + 32 > limit + 1024:
            raise ValueError("Oversized surface response")
    else:
        body = block[32:]
        if len(block) > limit + 1024 or hashlib.sha256(key + body).digest() != block[:32]:
            raise ValueError("Damaged surface cache entry. Remove " + str(target))
        info_line, data = body.split(b"\n", 1)
        info = json.loads(info_line)

    content_range, etag = info
    size = None
    if span is not None:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if not match or len(data) != limit:
            raise ValueError("Missing or incomplete surface range")
        start, end, size = map(int, match.groups())
        if (start, end) != span or end >= size:
            raise ValueError("Incorrect surface byte range")
        if not re.fullmatch(r'"[^"]+"', etag) or (version and version != etag):
            raise ValueError("Missing or changed surface ETag")
    if block is None:
        cacheio.publish(target, hashlib.sha256(key + body).digest() + body)
    return data, size, etag


def surface_row(segment: str, volume: str, z: int, cache_dir: Path,
                *, offline=False, audit=None) -> np.ndarray:
    """Return N×3 float64 XYZ in original level-0 voxels at zero-based z.

    The points lie on the published ordered Volume Cartographer trace.
    Zarr indexing is ZYX. This function applies no registration, smoothing,
    rounding or adjustment for masked copies. It raises on missing data.
    """
    if not re.fullmatch(r"[0-9]{14}", segment) or volume not in _SIZES:
        raise ValueError("Expected a PHerc.1667 segment ID and a 2023 volume ID")
    z = operator.index(z)
    if not 0 <= z < _SIZES[volume][2]:
        raise ValueError("Slice outside the original volume")
    root = Path(cache_dir).resolve()
    folder = root / "surfaces" / segment
    if not folder.resolve().is_relative_to(root):
        raise ValueError("Unexpected surface cache path")
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{_ROOT}/{segment}"
    url = base + "/pointset.vcps"
    with requests.Session() as session:
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        meta = json.loads(_read(session, folder, base + "/meta.json", offline=offline)[0])
        if (meta["uuid"], meta["volume"], meta["vcps"]) != (segment, volume, "pointset.vcps"):
            raise ValueError("Segment ID, volume ID or VCPS filename mismatch")
        header, size, etag = _read(session, folder, url, (0, _HEADER_BYTES - 1), offline=offline)
        fields, marker, prefix = header.partition(b"<>\n")
        if not marker or len(prefix) < _POINT_BYTES:
            raise ValueError("VCPS header or first point missing")
        props = dict(line.split(": ", 1) for line in fields.decode("ascii").splitlines())
        if [props[k] for k in ("version", "ordered", "type", "dim")] != ["1", "true", "double", "3"]:
            raise ValueError("Expected an ordered v1 XYZ double point set")
        width, height = int(props["width"]), int(props["height"])
        row_bytes = width * _POINT_BYTES
        offset = len(fields) + len(marker)
        if not 1 <= width <= 100_000 or height < 1 or offset + height * row_bytes != size:
            raise ValueError("Inconsistent VCPS dimensions")
        z0 = float(np.frombuffer(prefix, dtype="<f8", count=3)[2])
        if not z0.is_integer() or not z0 <= z < z0 + height:
            raise ValueError("Slice outside the ordered segmentation")
        start = offset + (z - int(z0)) * row_bytes
        row, total, _ = _read(session, folder, url, (start, start + row_bytes - 1), etag, offline)
        if total != size:
            raise ValueError("VCPS length changed")
    xyz = np.frombuffer(row, dtype="<f8").reshape(width, 3)
    if not np.all((xyz >= 0) & (xyz < _SIZES[volume])) or not np.all(xyz[:, 2] == z):
        raise ValueError("VCPS row outside the expected volume or slice")
    if audit is not None:
        audit.update(segment=segment, volume=volume, z=z, url=url, etag=etag)
    return xyz
