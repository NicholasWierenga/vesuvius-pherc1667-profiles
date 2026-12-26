"""Project only qualified signed-depth display rays. All TIFF outputs stay private."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import tifffile

from qualified_reader import read_qualified
from vc_native import COMMIT, METHODS, cpu
from vc_project import check_native

OFFSETS = list(range(-4, 5))


def load(folder):
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if (meta.get("expected_villa") != COMMIT or meta.get("center_index", 4) != 4 or
            meta.get("offsets_voxels") != OFFSETS or "results" not in meta):
        raise ValueError("Expected pinned Villa input with nine depths centered at index 4")
    try:
        window = read_qualified(folder)
        if list(window.status.shape) != meta["raster_shape_yx"]:
            raise ValueError("Raster size differs from metadata")
        with np.load(folder/"rays.npz", allow_pickle=False) as rays:
            if rays["limits"].shape != (*window.status.shape, 2):
                raise ValueError("Expected both signed orientation limits")
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing or malformed qualified-window metadata") from exc
    return window.layers, window.status


def project(reduce, ct, status):
    keep = status == 4
    # A warning sample never enters either the output or the comparison reduction.
    positions = np.flatnonzero(keep)
    inputs = ct[:, keep].astype("f4")
    images = np.full((3, *status.shape), np.nan, dtype="f4")
    counts = dict(sites=status.size, qualified=int(keep.sum()),
                  warnings=int((status == 3).sum()),
                  warnings_with_signal=int(((status == 3) & ct.any(0)).sum()),
                  outside_or_incomplete=int((status < 3).sum()),
                  qualified_zero_slots=int((inputs == 0).sum()),
                  qualified_all_zero=int((~inputs.any(0)).sum()))
    changed = np.zeros(3, dtype="i8")
    for i in range(0, inputs.shape[1], 65536):
        x = inputs[:, i:i+65536]
        stacks = np.stack((x, np.where(x > 0, x, np.nan)), axis=1)
        result = reduce(stacks)
        check_native(stacks, result)
        images.reshape(3, -1)[:, positions[i:i+65536]] = result[:, 0]
        changed += np.count_nonzero(result[:, 0] != result[:, 1], axis=1)
    counts.update({k+"_changes_if_zero_dropped": int(n) for k, n in zip(METHODS, changed)})
    if not np.all(np.isfinite(images) == keep[None]):
        raise RuntimeError("Projected pixels outside the qualification mask")
    return dict(zip(METHODS, images, strict=True), valid=keep.astype("u1")), counts


def check_output(folder, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Use a new private output path")
    if out.resolve().is_relative_to(folder.resolve(strict=True)):
        raise ValueError("Keep projections outside the input directory")


def export(folder, out, reduce):
    check_output(folder, out)
    ct, status = load(folder)
    arrays, counts = project(reduce, ct, status)
    hashes = {}
    files = ["manifest.json", "layers.tif", "status.tif", "rays.npz"]
    if (folder/"window.tif").is_file():
        files.append("window.tif")
    for name in files:
        with (folder/name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    meta = dict(product="qualified-composites", schema=1, villa=COMMIT,
                axes=["raster_row","raster_column"], offsets_voxels=OFFSETS, center_index=4,
                accepted_status=[4], missing="NaN", source_sha256=hashes, results=counts)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"projection"
        stage.mkdir(mode=0o700)
        for name, arr in arrays.items():
            p = stage / (name+".tif")
            tifffile.imwrite(p, arr, photometric="minisblack", metadata=None)
            check = tifffile.imread(p, maxworkers=1)
            if arr.dtype != check.dtype or not np.array_equal(arr, check, equal_nan=True):
                raise RuntimeError(f"TIFF readback failed for {name}")
        (stage/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
        check_output(folder, out)
        stage.rename(out)
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("window", "villa", "out"):
        cli.add_argument("--"+key, required=True, type=Path)
    cli.add_argument("--compiler", default="g++")
    cli.add_argument("--scratch", type=Path)
    args = cli.parse_args()
    check_output(args.window, args.out)
    with cpu(args.villa, args.compiler, args.scratch) as reducer:
        print(json.dumps(export(args.window, args.out, reducer), indent=2))
