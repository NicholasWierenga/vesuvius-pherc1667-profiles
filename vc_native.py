"""Bind the pinned public Villa CPU reducer via a temporary local process."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np

COMMIT = "54e1f07ad8097953035351f4b1db834ee1d59c99"
FILES = {
    "include/vc_reader/composite.hpp": "62b560a180d9ae280ebcfe765e3c71701b521cc15e95acdaf4d7ba2aec204ca7",
    "src/cpp/composite/reducer.hpp": "229ebb4df3e4f58fbc4533efbd44bc4e30e7bcc04e7a0771340c371c2c9ce7d8",
    "src/cpp/composite/reduce.cpp": "11aec596f029e60f9786823263772513f0568572f4366b9af12935b4b464db40",
}
METHODS = ("mean", "max", "median")


@contextmanager
def cpu(villa, compiler="g++", scratch=None):
    """Compile verified external files without installing or modifying Villa."""
    driver = shutil.which(compiler)
    if not driver:
        raise FileNotFoundError("Supply --compiler with a C++20 g++ or clang++ driver")
    with tempfile.TemporaryDirectory(prefix="vcr-layers-", dir=scratch) as tmp:
        work = Path(tmp).resolve()
        for rel, digest in FILES.items():
            body = (Path(villa) / "vc_reader" / rel).read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError(f"Expected Villa {COMMIT}, vc_reader/{rel}")
            path = work / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
        binary = work / ("layers.exe" if os.name == "nt" else "layers")
        bridge = Path(__file__).resolve().with_name("vc_layers.cpp")
        cmd = [str(Path(driver).resolve()), "-std=c++20", "-O2", "-Iinclude",
               str(bridge), "src/cpp/composite/reduce.cpp", "-o", str(binary)]
        if os.name == "nt":
            cmd.append("-static")
        env = dict(os.environ, TMP=str(work), TMPDIR=str(work), TEMP=str(work))
        subprocess.run(cmd, cwd=work, check=True, env=env)

        def reduce(layers):
            arr = np.ascontiguousarray(layers, dtype=np.float32)
            if arr.ndim < 2 or arr.shape[0] != 9 or not 0 < arr.size <= 36_000_000:
                raise ValueError("Expected nine layers and between 1 and 4,000,000 sites")
            data = struct.pack("=I", arr.size//9) + arr.tobytes()
            proc = subprocess.run([str(binary)], input=data, cwd=work,
                                  stdout=subprocess.PIPE, check=True)
            return np.frombuffer(proc.stdout, np.float32).reshape(3, *arr.shape[1:])
        yield reduce
