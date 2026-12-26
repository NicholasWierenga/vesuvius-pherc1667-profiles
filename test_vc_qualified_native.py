"""Optional CPU smoke test across qualified_reader and the pinned Villa reducer."""
import json
import os

import numpy as np
import pytest
import tifffile

from qualified_reader import read_qualified
from test_qualified_reader import fixture as synthetic_window
from vc_native import cpu
from vc_project import check_native


@pytest.mark.skipif("VILLA_ROOT" not in os.environ, reason="Supply the pinned Villa source directory")
def test_status4_zero_nan_and_warning(tmp_path):
    synthetic_window(tmp_path)
    path = tmp_path / "layers.tif"
    layers = tifffile.imread(path, maxworkers=1)
    layers[:, 0, 4] = 0    # qualified all-zero location outside the smaller rectangle
    layers[:, 0, 3] = 255  # warning even with bright input
    tifffile.imwrite(path, layers, photometric="minisblack", metadata=None)
    q = read_qualified(tmp_path)
    mask = q.status == 4
    assert mask[0, 4] and q.status[0, 3] == 3
    prepared = np.where(mask[None], q.layers.astype("f4"), np.nan)
    with cpu(os.environ["VILLA_ROOT"], os.environ.get("CXX", "g++"), tmp_path) as reduce:
        result = reduce(prepared)
    check_native(prepared, result)
    assert np.isnan(result[:, ~mask]).all()
    assert np.isfinite(result[:, mask]).all()
    np.testing.assert_array_equal(result[:, 0, 4], [0, 0, 0])
    np.testing.assert_array_equal(result[:, 1, 1], [4, 8, 4])  # all integers 0 through 8


def test_status4_conflicting_metadata(tmp_path):
    synthetic_window(tmp_path)
    path = tmp_path / "manifest.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["accepted_status"] = [3, 4]
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="accepted status"):
        read_qualified(tmp_path)
