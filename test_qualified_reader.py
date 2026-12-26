"""Synthetic qualified-window reader checks. No CT source or native libraries."""
import json
import numpy as np
import pytest
import tifffile

from qualified_reader import read_qualified, _max_area


def fixture(folder, fault=None):
    state = np.array([[0, 1, 2, 3, 4], [3, 4, 4, 4, 0],
                      [1, 4, 4, 4, 2], [0, 4, 4, 0, 3]], "u1")
    rect = [1, 1, 2, 3]
    if fault in ("empty", "stale"):
        state[state == 4] = 3
        rect = None
    if fault == "small":
        rect = [1, 1, 2, 2]
    if fault == "tie":
        rect = [1, 1, 3, 2]
    if fault == "over_warning":
        rect = [0, 1, 2, 3]
    offsets = np.arange(-4, 5, dtype="f4")
    meta = dict(product="qualified-window", schema=1, mode="rayguard", accepted_status=[4],
                axes=["offset", "raster_row", "raster_column"], offsets=offsets.tolist(),
                frame="Global native level-zero XYZ. center + offset * direction in voxel units.",
                origin_zyx=[30, 20, 10], window_yxhw=rect)
    if fault == "wrong_product":
        meta["product"] = "native-window"
    if fault == "warning_accepted":
        meta["accepted_status"] = [3]
    if fault == "axes":
        meta["axes"].reverse()
    if fault == "shape":
        meta["raster_shape_yx"] = [5, 4]
    if fault == "origin":
        meta["ct_buffer_shape_zyx"] = [7, 7, 7]
    if fault == "summary":
        meta["results"] = {"warning": 0}
    if fault == "offset_units":
        meta["offsets_voxels"] = [0.5 * x for x in meta["offsets"]]
    (folder/"manifest.json").write_text(json.dumps(meta), encoding="utf-8")
    points = np.full((*state.shape, 3), [12, 24, 36], dtype="f4")
    directions = np.full_like(points, [.6, -.8, 0.])
    directions[state == 3] *= -1  # a warning site may have opposite orientation
    original = directions.copy()
    limits = np.full((*state.shape, 2), np.inf, "f4")
    limits[state == 3, 1] = 4
    if fault == "unit":
        directions[1, 1] = 0
    if fault == "rotation":
        original[1, 1] *= -1
    if fault == "limit":
        limits[1, 1, 0] = 4
    if fault == "one_sided":
        limits = limits[:, :, :1]
    flags = state.copy()
    if fault == "mismatched_status":
        flags[1, 1] = 3
    if fault == "xyz_dtype":
        points = points.astype("f8")
    if fault == "direction_dtype":
        directions = directions.astype("f8")
    np.savez(folder/"rays.npz", xyz=points, direction=directions, original=original,
             offsets=offsets[::-1] if fault == "offsets" else offsets,
             valid=state > 0, limits=limits, status=flags)

    def put(key, array):
        tifffile.imwrite(folder/(key+".tif"), array, photometric="minisblack", metadata=None)

    layers = np.broadcast_to(np.arange(9, dtype="u1")[:, None, None], (9, *state.shape)).copy()
    layers[:, state < 3] = 0
    if fault == "leak":
        layers[0, 0, 0] = 9
    put("layers", layers.astype("u2") if fault == "dtype" else layers)
    put("status", state)
    if rect or fault == "stale":
        y, x, h, w = rect or [1, 1, 2, 3]
        data = layers[:, y:y+h, x:x+w]
        put("window", data[::-1] if fault == "pages" else data)


def test_sample_continuous_coordinates_and_warning(tmp_path):
    fixture(tmp_path)
    r = read_qualified(tmp_path)
    assert r.pixel(0, 0, window=True) == (1, 1)
    for shift in range(-4, 5):
        value, point = r.sample(0, 0, shift, window=True)
        assert value == 4 + shift
        np.testing.assert_allclose(point, [12 + .6 * shift, 24 - .8 * shift, 36])
        np.testing.assert_allclose(r.crop_zyx(point), [6, 4 - .8 * shift, 2 + .6 * shift], atol=1e-6)
        assert r.signed_offset(0, 0, r.global_xyz(r.crop_zyx(point)), window=True) == shift
    with pytest.raises(ValueError):
        r.sample(0, 3)
    assert r.sample(0, 3, 1, allow_warning=True)[0] == 5
    with pytest.raises(ValueError):
        r.sample(0, 2, allow_warning=True)
    with pytest.raises(IndexError):
        r.sample(-1, 0, window=True)
    with pytest.raises(IndexError):
        r.sample(1, 1, 5)
    with pytest.raises(ValueError):
        r.signed_offset(1, 1, [12, 24, 37])


def test_empty_and_equal_area_tie(tmp_path):
    fixture(tmp_path, "empty")
    r = read_qualified(tmp_path)
    assert r.window_yxhw is None
    with pytest.raises(ValueError):
        r.pixel(0, 0, window=True)
    fixture(tmp_path, "tie")
    assert read_qualified(tmp_path).window_yxhw == (1, 1, 3, 2)


@pytest.mark.parametrize("fault", ["small", "stale", "over_warning", "pages", "offsets", "axes",
                                   "wrong_product", "warning_accepted", "unit", "rotation",
                                   "shape", "origin", "summary", "offset_units", "xyz_dtype", "direction_dtype",
                                   "limit", "one_sided", "mismatched_status", "dtype", "leak"])
def test_inconsistent_exports_fail(tmp_path, fault):
    fixture(tmp_path, fault)
    with pytest.raises(ValueError):
        read_qualified(tmp_path)


def test_maximal_area_exhaustive():
    for bits in range(512):
        a = ((bits >> np.arange(9)) & 1).astype(bool).reshape(3, 3)
        area = max((h*w for h in range(1, 4) for w in range(1, 4)
                    if np.lib.stride_tricks.sliding_window_view(a, (h, w)).all((-1, -2)).any()), default=0)
        assert _max_area(a) == area


def test_native_precision_changes_linear_display_byte(tmp_path):
    fixture(tmp_path)
    q = read_qualified(tmp_path)
    center = q.xyz[1, 1] = np.array([6000., 3000., 2755.], "f4")
    direction = q.direction[1, 1] = np.array([.49998, np.sqrt(1 - .49998**2), 0], "f4")
    # A linear ramp of 0 to 255 across one X voxel straddles a half-byte threshold.
    q.layers[5, 1, 1] = 128
    for d in range(-4, 5):
        native = center + np.float32(d) * direction
        ideal = center.astype(float) + d * direction.astype(float)
        value, pos = q.sample(1, 1, d)
        assert pos.dtype == np.float64
        np.testing.assert_array_equal(pos, native.astype(float))
        assert q.signed_offset(1, 1, native) == d
        assert q.signed_offset(1, 1, ideal) == d
        assert q.signed_offset(1, 1, q.global_xyz(q.crop_zyx(pos))) == d
        if d == 1:
            assert np.rint((pos[0] - 6000) * 255) == value == 128
            assert np.rint((ideal[0] - 6000) * 255) == 127
            with pytest.raises(ValueError):
                q.signed_offset(1, 1, pos + [0., 0., 2e-5])


def test_inverse_rejects_mixed_precision_and_off_axis_vectors(tmp_path):
    fixture(tmp_path)
    q = read_qualified(tmp_path)
    center = q.xyz[1, 1] = np.array([4096, 3072, 2755], "f4")
    nx = np.nextafter(np.float32(.5), np.float32(0))
    n = q.direction[1, 1] = np.array([nx, np.sqrt(1 - float(nx)**2), 0], "f4")
    native = (center + n).astype(float)
    ideal = center.astype(float) + n.astype(float)
    hybrid = ideal.copy()
    hybrid[0] = native[0]
    assert q.signed_offset(1, 1, native) == q.signed_offset(1, 1, ideal) == 1
    assert 0 < np.linalg.norm(hybrid - ideal) < 1e-6
    assert np.rint((hybrid[0] - 4096) * 255) == 128
    assert np.rint((ideal[0] - 4096) * 255) == 127
    mixed_product = center.astype(float) + (np.float32(3) * n).astype(float)
    for invalid in (hybrid, mixed_product, ideal + [0., 0., 5e-7], native + [0., 0., 5e-7]):
        with pytest.raises(ValueError, match="off-ray"):
            q.signed_offset(1, 1, invalid)
    q.xyz[1, 1] = 42
    with pytest.raises(ValueError, match="global XYZ"):
        q.signed_offset(1, 1, [42])
