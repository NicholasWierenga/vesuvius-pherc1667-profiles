"""Optionally fetch three pinned Villa CPU files and their MIT license, no data."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from vc_native import COMMIT, FILES

LICENSE = "87070eec603117b5365e2172999e81b08890aef91c1673383cf9779ee9c89976"


def fetch(out):
    if out.exists():
        raise FileExistsError(out)
    files = {"LICENSE": LICENSE, **{"vc_reader/" + k: v for k, v in FILES.items()}}
    with TemporaryDirectory(dir=out.parent) as td:
        root = Path(td) / "source"
        for rel, digest in files.items():
            url = f"https://raw.githubusercontent.com/ScrollPrize/villa/{COMMIT}/{rel}"
            with urlopen(url, timeout=30) as stream:
                body = stream.read(16385)
            if len(body) > 16384 or hashlib.sha256(body).hexdigest() != digest:
                raise ValueError("Unexpected upstream bytes at " + rel)
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body)
        root.rename(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path, help="New directory outside the project")
    fetch(cli.parse_args().out)
