"""Offline upstream pinning and failure-before-sampling checks."""
import hashlib
import io
import sys

import pytest
import requests

import get_reference
import overlay_compare
import traces


def test_bad_local_reference_never_fetches(tmp_path, monkeypatch):
    def no_http(*args, **kwargs):
        pytest.fail("invalid local source triggered a network request")

    monkeypatch.setattr(requests.Session, "request", no_http)
    cache, dest, source = (tmp_path / n for n in ("cache", "out", "bands.py"))
    argv = ["traces.py", "--bands", str(source), "--cache", str(cache), "--out", str(dest)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(FileNotFoundError):
        traces.main()
    source.write_bytes(b"raise AssertionError('unverified module executed')\n")
    argv.append("--offline")
    with pytest.raises(ValueError, match=overlay_compare.COMMIT):
        traces.main()
    assert list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize("bad", ["LICENSE", "bands.py", None])
def test_reference_fetch_stages_both_pins(tmp_path, monkeypatch, bad):
    files = {"LICENSE": b"synthetic license", "bands.py": b"fixture = 17\n"}
    for name, attr in [("LICENSE", "LICENSE"), ("bands.py", "DIGEST")]:
        monkeypatch.setattr(get_reference, attr, hashlib.sha256(files[name]).hexdigest())

    def get(url, **kwargs):
        name = url.rsplit("/", 1)[1]
        assert url == f"https://raw.githubusercontent.com/ckchmod/pherc1667-bands/{overlay_compare.COMMIT}/{name}"
        r = requests.Response()
        r.status_code = 200
        r.raw = io.BytesIO(b"bad" if name == bad else files[name])
        return r

    monkeypatch.setattr(get_reference.requests, "get", get)
    dest = tmp_path / "reference"
    if bad:
        with pytest.raises(ValueError, match="Unexpected upstream content"):
            get_reference.fetch(dest)
        assert not list(tmp_path.iterdir())
    else:
        get_reference.fetch(dest)
        assert {p.name: p.read_bytes() for p in dest.iterdir()} == files
        monkeypatch.setattr(requests, "get", lambda *a, **kw: pytest.fail("unexpected fetch"))
        with pytest.raises(FileExistsError):
            get_reference.fetch(dest)
        monkeypatch.setattr(overlay_compare, "DIGEST", get_reference.DIGEST)
        monkeypatch.setitem(sys.modules, "ckchmod_pinned_bands", None)
        source = dest / "bands.py"
        source.write_bytes(files["bands.py"].replace(b"\n", b"\r\n"))
        assert overlay_compare.reference(source).fixture == 17
        source.write_bytes(b"fixture = 18\n")
        with pytest.raises(ValueError, match=overlay_compare.COMMIT):
            overlay_compare.reference(source)
