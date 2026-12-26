"""Offline tests of cold concurrent reads and simultaneous cross-process publication."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
from threading import Barrier
import io
import time

import pytest
import requests

import cacheio
from remote import Reader


def test_shared_reader_lock(tmp_path, monkeypatch):
    calls = []
    barrier = Barrier(8)

    def get(session, url, **options):
        calls.append(url)
        time.sleep(.08)
        r = requests.Response()
        r.status_code = 206
        r.headers.update({"ETag": '"original"', "Content-Range": "bytes 0-3/8"})
        r.raw = io.BytesIO(b"abcd")
        return r

    monkeypatch.setattr(requests.Session, "get", get)

    def fetch(i):
        reader = Reader.__new__(Reader)
        reader.root, reader.offline = tmp_path, False
        reader.session = requests.Session()
        reader.stats = dict(body_bytes=0, requests=0, cached=0, missing=0)
        reader.versions = {}
        barrier.wait(timeout=5)
        data = reader._get("same", (0, 4, 8))
        assert reader.versions["same"] == '"original"'
        return data

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(fetch, range(8))) == [b"abcd"]*8
    assert calls == ["same"]
    assert len(list(tmp_path.iterdir())) == 1


def publish_one(filename):
    cacheio.publish(Path(filename), b"current snapshot"*1024)


def test_process_winner_is_immutable(tmp_path):
    path = tmp_path/"snapshot.bin"
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(publish_one, [path]*8))
    assert path.read_bytes() == b"current snapshot"*1024
    with pytest.raises(ValueError, match="Conflicting"):
        cacheio.publish(path, b"different")
    assert path.read_bytes() == b"current snapshot"*1024
    assert list(tmp_path.iterdir()) == [path]


def test_transient_windows_open_and_rename(tmp_path, monkeypatch):
    path = tmp_path/"object.bin"
    install, op = cacheio._install, Path.open
    failures = []

    def locked(tmp, dest):
        if not failures:
            failures.append("write")
            raise PermissionError("file in use")
        install(tmp, dest)

    def delay(self, *args, **kwargs):
        if self == path and path.exists() and failures == ["write"]:
            failures.append("read")
            raise PermissionError("file in use")
        return op(self, *args, **kwargs)

    monkeypatch.setattr(cacheio, "_install", locked)
    monkeypatch.setattr(Path, "open", delay)
    cacheio.publish(path, b"entire record")
    assert cacheio.read(path, 16) == b"entire record"
    assert failures == ["write", "read"]
