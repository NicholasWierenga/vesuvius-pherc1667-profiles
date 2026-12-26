"""Compare 8×8 support at the same positions on all four sides and corners."""
import numpy as np

from repair import flanks


def reduce_tiles(v):
    return v.reshape(-1, 16, 8, 16, 8).any(axis=(0, 2, 4))


def context(scan, pairs):
    active = np.ones((16, 16), dtype=bool)
    equal = active.copy()
    for m, raw in pairs:
        active &= reduce_tiles(m)
        equal &= ~reduce_tiles(m != scan.window(raw))
    return active, equal


def neighborhood(reader, y, x, band, center):
    """One chunk in every direction. Outside the complete grid counts as unknown."""
    active = np.zeros((48, 48), dtype=bool)
    equal = active.copy()
    _, sy, sx = reader.scan.shape
    for i, yy in enumerate(range(y-1, y+2)):
        for j, xx in enumerate(range(x-1, x+2)):
            if not (0 <= yy < sy//128 and 0 <= xx < sx//128):
                continue
            controls = center if (yy, xx) == (y, x) else flanks(reader, yy, xx, band)
            where = np.s_[i*16:(i+1)*16, j*16:(j+1)*16]
            active[where], equal[where] = context(reader.scan, controls)
    return active, equal


def guard(mask, radius):
    """Require every known tile in the square radius around each center tile."""
    if mask.shape != (48, 48) or not 0 <= radius <= 16:
        raise ValueError("Invalid tile neighborhood")
    w = 2*radius+1
    region = mask[16-radius:32+radius, 16-radius:32+radius]
    return np.lib.stride_tricks.sliding_window_view(region, (w, w)).all(axis=(2, 3))


def adjacent(mask):
    """Only the directly opposing tile on each side and the four diagonal corners."""
    out = mask[16:32, 16:32].copy()
    out[0] &= mask[15, 16:32]
    out[-1] &= mask[32, 16:32]
    out[:, 0] &= mask[16:32, 15]
    out[:, -1] &= mask[16:32, 32]
    for i, a in ((0, 15), (-1, 32)):
        for j, b in ((0, 15), (-1, 32)):
            out[i, j] &= mask[a, b]
    return out
