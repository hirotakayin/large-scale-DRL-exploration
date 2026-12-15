"""Compiled versions of env3d_real's two ray loops (voxel_world.fast.traverse + numpy), used when numba imports.

Both walk each ray voxel by voxel exactly as traverse does (Amanatides-Woo; the step count is the L1 distance in
voxels to the end voxel; ties go to x, then y, then z, like argmin; the start voxel is not listed, voxels outside the
grid are skipped), so the results are identical to the numpy path (checked 2026-12-15: same map from 40 frames,
same greedy episode). RAYCAST=numpy in env3d_real forces the numpy path.
"""
import numpy as np
from numba import njit


@njit(cache=False)
def _setup(o, e, res):
    p0 = np.empty(3)
    d = np.empty(3)
    i = np.empty(3, np.int64)
    sign = np.empty(3, np.int64)
    tmax = np.empty(3)
    tdel = np.empty(3)
    steps = 0
    for k in range(3):
        p0[k] = (o[k] - 0.0) / res
        d[k] = (e[k] - 0.0) / res - p0[k]
        i[k] = np.int64(np.floor(p0[k]))
        steps += abs(np.int64(np.floor((e[k] - 0.0) / res)) - i[k])
        if d[k] > 0:
            sign[k] = 1
        elif d[k] < 0:
            sign[k] = -1
        else:
            sign[k] = 0
        inv = abs(1.0 / d[k]) if d[k] != 0 else np.inf
        frac = p0[k] - np.floor(p0[k])
        if d[k] > 0:
            tmax[k] = (1.0 - frac) * inv
        elif d[k] < 0:
            tmax[k] = frac * inv
        else:
            tmax[k] = np.inf
        tdel[k] = inv if d[k] != 0 else np.inf
    return i, sign, tmax, tdel, steps


@njit(cache=False)
def _step(i, sign, tmax, tdel):
    a = 0
    if tmax[1] < tmax[a]:
        a = 1
    if tmax[2] < tmax[a]:
        a = 2
    i[a] += sign[a]
    tmax[a] += tdel[a]


@njit(cache=False)
def first_hits(o, ends, occ, res):
    """Per ray o -> ends[r]: (x, y, z) of the first occupied voxel of occ [z, y, x] it crosses, or -1s."""
    nz, ny, nx = occ.shape
    out = np.full((len(ends), 3), -1, np.int64)
    for r in range(len(ends)):
        i, sign, tmax, tdel, steps = _setup(o, ends[r], res)
        for _ in range(steps):
            _step(i, sign, tmax, tdel)
            if 0 <= i[0] < nx and 0 <= i[1] < ny and 0 <= i[2] < nz and occ[i[2], i[1], i[0]]:
                out[r, 0] = i[0]
                out[r, 1] = i[1]
                out[r, 2] = i[2]
                break
    return out


@njit(cache=False)
def mark(o, ends, hit, known, res, free, occv, box):
    """map_manager's marking along o -> ends[r] in known [z, y, x]: crossed voxels before the end voxel become free
    unless occupied; the end voxel occupied if hit[r], else free unless occupied. box (lo xyz, hi xyz) grows to
    every voxel touched."""
    nz, ny, nx = known.shape
    for r in range(len(ends)):
        ev = np.empty(3, np.int64)
        for k in range(3):
            ev[k] = np.int64(np.floor(ends[r, k] / res))
        i, sign, tmax, tdel, steps = _setup(o, ends[r], res)
        for _ in range(steps):
            _step(i, sign, tmax, tdel)
            if not (0 <= i[0] < nx and 0 <= i[1] < ny and 0 <= i[2] < nz):
                continue
            for k in range(3):
                if i[k] < box[k]:
                    box[k] = i[k]
                if i[k] + 1 > box[3 + k]:
                    box[3 + k] = i[k] + 1
            if i[0] == ev[0] and i[1] == ev[1] and i[2] == ev[2]:
                continue
            if known[i[2], i[1], i[0]] != occv:
                known[i[2], i[1], i[0]] = free
        if 0 <= ev[0] < nx and 0 <= ev[1] < ny and 0 <= ev[2] < nz:
            for k in range(3):
                if ev[k] < box[k]:
                    box[k] = ev[k]
                if ev[k] + 1 > box[3 + k]:
                    box[3 + k] = ev[k] + 1
            if hit[r]:
                known[ev[2], ev[1], ev[0]] = occv
            elif known[ev[2], ev[1], ev[0]] != occv:
                known[ev[2], ev[1], ev[0]] = free
