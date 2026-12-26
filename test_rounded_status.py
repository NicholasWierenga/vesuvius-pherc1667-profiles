"""Synthetic endpoint-veto contract for qualified-window bundles, without CT or native libraries."""
import json

import numpy as np
import pytest

from qualified_reader import read_qualified
from test_qualified_reader import fixture


def _rounded(folder, fault=None):
    fixture(folder, "empty" if fault == "all_vetoed" else None)
    manifest = folder / "manifest.json"
    m = json.loads(manifest.read_text(encoding="utf-8"))
    path = folder / "rays.npz"
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    state = arrays["status"]
    limits = arrays["limits"]
    rounded = np.zeros_like(state, dtype=bool)

    # The exact limit of four already fails analytically. Rounded warnings on
    # that site and on an incomplete CT footprint must not inflate the count.
    assert state[1, 0] == 3 and limits[1, 0].min() == 4
    assert state[0, 2] == 2 and limits[0, 2].min() > 4
    rounded[1, 0] = rounded[0, 2] = True
    count = 0
    if fault != "zero":
        # One ULP beyond four passes analytically but fails rounded sampling.
        assert state[0, 3] == 3
        limits[0, 3, 1] = np.nextafter(np.float32(4), np.float32(5))
        rounded[0, 3] = True
        count = 1
    if fault == "all_vetoed":
        limits[state == 3] = np.inf
        rounded[state == 3] = True
        count = int((state == 3).sum())
    if fault == "leaked":
        rounded[1, 1] = True  # a status-4 site inside the saved rectangle
        count += 1
    if fault == "lost":
        rounded[0, 3] = False  # type-3 now lacks either reason for a warning
        count = 0
    if fault == "count_all":
        count = int(rounded.sum())
    if fault == "boolean_count":
        count = True
    if fault == "fraction_type":
        count = 1.0

    m.update(rounded_endpoints=True, rounded_vetoes=count)
    if fault == "missing_count":
        del m["rounded_vetoes"]
    if fault == "missing_flag":
        del m["rounded_endpoints"]
    if fault == "disabled":
        m["rounded_endpoints"] = False
    if fault == "integer_flag":
        m["rounded_endpoints"] = 1
    if fault == "wrong_dtype":
        rounded = rounded.astype("u1")
    if fault == "wrong_shape":
        rounded = rounded[:, :-1]
    if fault != "missing_array":
        arrays["endpoint_warning"] = rounded
    manifest.write_text(json.dumps(m), encoding="utf-8")
    np.savez(path, **arrays)


@pytest.mark.parametrize("case", [None, "zero", "all_vetoed"])
def test_rounded_veto_requires_complete_and_analytically_clear(tmp_path, case):
    _rounded(tmp_path, case)
    q = read_qualified(tmp_path)
    assert q.status[0, 3] == q.status[1, 0] == 3
    with pytest.raises(ValueError):
        q.sample(0, 3)
    assert q.sample(0, 3, allow_warning=True)[0] == 4
    with pytest.raises(ValueError):
        q.sample(0, 2, allow_warning=True)
    if case == "all_vetoed":
        assert q.window_yxhw is None
    else:
        assert q.window_yxhw == (1, 1, 2, 3)
        assert q.sample(0, 0, window=True)[0] == 4


@pytest.mark.parametrize("fault", [
    "leaked", "lost", "count_all", "wrong_dtype", "wrong_shape", "missing_count",
    "missing_array", "missing_flag", "disabled", "integer_flag",
    "boolean_count", "fraction_type",
])
def test_rounded_metadata_and_status_must_agree(tmp_path, fault):
    _rounded(tmp_path, fault)
    with pytest.raises(ValueError):
        read_qualified(tmp_path)


@pytest.mark.parametrize("disabled", [False, True])
def test_stale_rounded_count_without_warning_map(tmp_path, disabled):
    fixture(tmp_path)
    assert read_qualified(tmp_path).window_yxhw == (1, 1, 2, 3)
    manifest = tmp_path / "manifest.json"
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    doc["rounded_vetoes"] = 1
    if disabled:
        doc["rounded_endpoints"] = False
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError):
        read_qualified(tmp_path)
