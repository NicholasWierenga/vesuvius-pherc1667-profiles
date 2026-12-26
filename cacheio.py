"""Single-flight reads and immutable, no-clobber publication for private snapshots."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from threading import Lock
import time
from weakref import WeakValueDictionary

_registry = WeakValueDictionary()
_mutex = Lock()


def flight(path):
    """Return the same lock while any thread holds or waits for this key."""
    with _mutex:
        return _registry.setdefault(path, Lock())


def retry(operation):
    for delay in (.025, .05, .1, .2, .4, None):
        try:
            return operation()
        except PermissionError:
            if delay is None:
                raise
            time.sleep(delay)


def read(path, limit):
    def get():
        if path.is_symlink():
            raise ValueError(f"Unexpected link at {path}")
        try:
            with path.open("rb") as f:
                return f.read(limit+1)
        except FileNotFoundError:
            return None
    return retry(get)


def _install(tmp, path):
    # Windows rename fails on an existing destination. POSIX rename would overwrite it.
    if os.name == "nt":
        os.rename(tmp, path)
    else:
        os.link(tmp, path)


def publish(path, record):
    """Install a closed file only if absent. Validate the winner of any process race."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(record)

        def attempt():
            try:
                _install(tmp, path)
            except (FileExistsError, PermissionError):
                winner = read(path, len(record))
                if winner is None:
                    raise
                if winner != record:
                    raise ValueError(f"Conflicting concurrent cache entry at {path}")
        retry(attempt)
    finally:
        if tmp is not None:
            retry(lambda: tmp.unlink(missing_ok=True))
