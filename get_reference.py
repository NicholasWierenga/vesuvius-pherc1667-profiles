"""Fetch the specific public MIT source dependency into a new, separate directory."""
import argparse
import hashlib
from pathlib import Path
import tempfile

import requests

from overlay_compare import COMMIT, DIGEST

LICENSE = "7572b1006cfba261e03437ccc96eba75512978f2592abc0548b146f631db7115"


def fetch(dest):
    dest = dest.resolve()
    if dest.exists():
        raise FileExistsError(f"Use a new path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as t:
        stage = Path(t)/"upstream"
        stage.mkdir()
        for filename, digest in [("LICENSE", LICENSE), ("bands.py", DIGEST)]:
            url = f"https://raw.githubusercontent.com/ckchmod/pherc1667-bands/{COMMIT}/{filename}"
            with requests.get(url, timeout=(10, 40)) as response:
                response.raise_for_status()
                data = response.content
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected upstream content for {filename}")
            (stage/filename).write_bytes(data)
        stage.rename(dest)
    print(f"Verified ckchmod/pherc1667-bands {COMMIT} at {dest}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    fetch(cli.parse_args().out)
