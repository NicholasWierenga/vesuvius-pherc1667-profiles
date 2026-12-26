"""Support tests for the prespecified comparisons and exact default-first lookup."""
from __future__ import annotations

import numpy as np

from overlay_compare import previews
from repair import flanks, guarded
from trace_sample import combine
from validate import tiles


def decisions(ref, key, pair):
    left, right = pair
    default = ref.interior(left, right, ref.SCANS[key], wide=False)
    wide = ref.interior(left, right, ref.SCANS[key], wide=True)
    if key == "324":
        distance = ref.confidence_distance(left, right)
        d1 = ref.confidence_distance(left, left)
        d2 = ref.confidence_distance(right, right)
        five = distance > 5
        adaptive = five | (wide & (d1+d2 > 14))
    else:
        adaptive = five = default
    return dict(default=default, wide=wide, five=five, adaptive=adaptive)


def wants_guard(mask, live, samples):
    """Input local samples are [z,y,x]. Support is constant on whole 8x8 tiles."""
    z, j, i = samples.T
    return bool((~live[z] & ~mask[j, i]).any())


def sample_column(reader, ref, key, band, span, y, x, mask, local, policy, hidden=False):
    """Return exact per-column CT, source codes and which guard checks ran.

    Scope of equality is requested addresses and their full 8x8 tiles only.
    'first' is the low-transfer implementation of the combined rule.
    """
    if policy not in ("first", "full", "default", "wide", "route", "five", "adaptive"):
        raise ValueError("Unknown policy")
    if not band[0] <= span[0] < span[1] <= band[1]:
        raise ValueError("Requested span must lie inside the declared band")
    if (local.ndim != 2 or local.shape[1] != 3 or len(local) == 0 or local.dtype.kind not in "iu"
            or (local < 0).any() or (local >= (span[1]-span[0],128,128)).any()):
        raise ValueError("Expected in-bounds local integer ZYX addresses")
    if mask.shape != (128,128) or mask.dtype != bool:
        raise ValueError("Expected a 128-square support mask")
    if not np.array_equal(mask, mask[::8,::8].repeat(8,0).repeat(8,1)):
        raise ValueError("Support must be constant within each validity tile")
    current = (np.zeros((span[1]-span[0],128,128), "u1") if hidden
               else reader.read(False,y,x,*span))
    live = current.any((1,2))
    routed_native = policy == "route" and key == "324"
    only_overlay = policy in ("default","wide","adaptive","five") or (policy=="route" and key=="791")
    guard = bool(routed_native or policy == "full"
                 or (policy == "first" and wants_guard(mask,live,local)))
    z,j,i = local.T
    if not guard and not np.any(mask[j,i]):
        # In a combined call the guard was skipped only for observed planes.
        src = np.broadcast_to(live[:,None,None],current.shape).astype("u1").copy()
        return current, src, False
    if not only_overlay and live.all():
        return current, np.ones_like(current), False
    donor = reader.read(True,y,x,*span)
    if guard:
        g, codes = guarded(reader,y,x,band,flanks(reader,y,x,band),current,donor)
        if routed_native:
            return g, codes, True
    else:
        g, codes = current, np.zeros_like(current)
    selected, added = ref.recover(current, donor, ref.SCANS[key], mask)
    if only_overlay:
        available = ~current[:,mask].any(1)
        src = np.where(available[:,None,None] & mask[None],3,live[:,None,None]).astype("u1")
        return selected, src, False
    result, src = combine(current, g, codes, selected, mask)
    return result, src, guard
