"""Group a whole surface selection by XY chunk. Only complete requested plane ranges are read."""
import numpy as np

from trace_core import METHODS, BUFFERED, SCANS, N, flanks, guarded, supports, tiles


def combine(current, guard_values, guard_src, overlay, permitted):
    """Veto a donor on any live plane. A zero can still be a genuine converted byte."""
    live = current.any((1, 2))[:, None, None]
    by_guard = guard_src == 2
    by_overlay = permitted[None] & ~live
    conflict = by_guard & by_overlay & (guard_values != overlay)
    if np.any(conflict):
        raise ValueError("Donor windows disagree on overlapping support")
    src = np.select([live, by_guard & by_overlay, by_guard, by_overlay],
                    [1, 4, 2, 3], default=0).astype("u1")
    out = np.where(live, current, np.maximum(guard_values, overlay))
    return out, src


def read_group(reader, ref, key, band, span, y, x, selections, sampled, control):
    a, b = span
    raw = reader.read(True, y, x, a, b)
    window = reader.scan.window(raw)
    current = np.zeros_like(window) if control else reader.read(False, y, x, a, b)
    ctrl = flanks(reader, y, x, band)
    g, code = guarded(reader, y, x, band, ctrl, current, raw)
    data = {"masked": current, "original": raw, "window": window, "guard": g}
    masks = {}
    for name, preview_mask in selections.items():
        mask = ref.project(preview_mask, y*N, x*N, N, N)
        masks[name] = mask
        data[name], _ = ref.recover(current, raw, ref.SCANS[key], mask)
    data["union"], src = combine(current, g, code, data["default"], masks["default"])
    # The intact masked reference has never been supplied to the prediction paths.
    if control:
        data["target"] = reader.read(False, y, x, a, b)
    zyx = sampled - [a, y*N, x*N]
    z, j, i = zyx.T
    records = {}
    for name, field in data.items():
        active = tiles(field)[:, j//8, i//8]
        records[name] = field[z, j, i], active[z, np.arange(len(z))]
    return records, src[z, j, i]


def sample_grid(readers, ref, executor, trace, pts, control):
    key = trace["scan"]
    s = SCANS[key]
    band = tuple(trace["band"])
    span = (trace["z"]-4, trace["stop"]+4)
    masks = supports(ref, readers.get(key), key, band, sensitivity=control)
    methods = METHODS + (BUFFERED + ("target",) if control else ())
    flat = pts.reshape(-1, 3)
    ok = (flat >= 0).all(1) & (flat < s.shape).all(1)
    ok &= ((flat[:,1:]//N+1)*N <= s.shape[1:]).all(1)
    if np.any(ok & ((flat[:,0] < span[0]) | (flat[:,0] >= span[1]))):
        raise ValueError("Offset outside the requested slab")
    ids = np.flatnonzero(ok)
    labels = (flat[ids, 1]//N)*1024 + flat[ids, 2]//N
    order = np.argsort(labels, kind="stable")
    groups = np.split(ids[order], np.flatnonzero(np.diff(labels[order]))+1)
    values = {k: np.zeros(len(flat), dtype="<u2" if k == "original" else "u1") for k in methods}
    active = {k: np.zeros(len(flat), dtype=bool) for k in methods}
    src = np.zeros(len(flat), dtype="u1")

    def gather(group):
        y, x = map(int, flat[group[0],1:]//N)
        table, code = read_group(readers.get(key), ref, key, band, span, y, x, masks,
                                 flat[group], control)
        for name, (v, t) in table.items():
            values[name][group] = v
            active[name][group] = t
        src[group] = code

    list(executor.map(gather, [g for g in groups if len(g)]))
    for bundle in (values, active):
        for k in bundle:
            bundle[k] = bundle[k].reshape(pts.shape[:-1])
    return values, active, src.reshape(pts.shape[:-1])


def metrics(vals, active, pts, control, selection):
    """Count entire profiles and individual slots at exactly the same trace sites."""
    result = {}
    coords = pts[:, selection]
    distinct = np.ones(coords.shape[1], bool)
    for k in range(1, len(coords)):
        distinct &= (coords[k] != coords[k-1]).any(axis=1)
    valid = (coords >= 0).all(axis=(0, 2))
    truth = vals["target"][:, selection] if control else None
    for name, v in vals.items():
        values = v[:, selection]
        observed = active[name][:, selection]
        full = observed.all(axis=0)
        entry = dict(complete=int(full.sum()), nine_distinct=int((full & distinct & valid).sum()),
                     centers=int((values[4] > 0).sum()), nonzero=int((values > 0).sum()))
        if control:
            target_active = active["target"][:, selection]
            canonical = values.astype("f8")/257 if name == "original" else values
            error = canonical != truth
            entry.update(
                full_correct=int((full & ~error.any(0) & target_active.all(0)).sum()),
                wrong_slots=int((error & (values > 0)).sum()),
                false_support=int((observed & ~target_active).sum()),
                false_complete=int((full & ~target_active.all(0)).sum()),
                gate_errors=int(((values[4] >= (16384 if name == "original" else 64)) !=
                                 (truth[4] >= 64)).sum()))
        result[name] = entry
    return dict(sites=int(selection.sum()), valid_geometry=int(valid.sum()),
                distinct_voxel_profiles=int((distinct & valid).sum()), methods=result)
