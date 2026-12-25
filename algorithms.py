"""Stateless, undirected edge routing for EPF, EPR and EPS."""

from math import isqrt
from operator import index

import numpy as np
from numba import njit


def _inputs(u, v, p, seed):
    if not 1 <= p <= 2**31:
        raise ValueError("The partition IDs must fit in signed int32.")
    u, v = np.asarray(u), np.asarray(v)
    if u.ndim != 1 or u.shape != v.shape:
        raise ValueError("Expected two equal-length vectors of endpoint IDs.")
    for ids in (u, v):
        if ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0):
            raise ValueError("Use nonnegative integer vertex IDs.")
    return u.astype(np.uint64, copy=False), v.astype(np.uint64, copy=False), np.uint64(index(seed))


@njit
def _label(vertex, salt, domain):
    # SplitMix64, with unsigned wraparound before reduction.
    z = vertex + salt + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.int64(z % np.uint64(domain))


def epf(u, v, p, seed=173):
    """Route into p partitions using a triangular core and a residual strip."""
    p = index(p)
    u, v, salt = _inputs(u, v, p, seed)
    x = (isqrt(8 * p + 1) - 1) // 2
    core = x * (x + 1) // 2
    # The label scale is 10. Integer arithmetic gives floor(10 sqrt(4 p core)).
    domain = isqrt(400 * p * core)
    return _epf(u, v, salt, x, core, p - core, domain)


@njit
def _epf(u, v, salt, x, core, remainder, domain):
    out = np.empty(len(u), dtype=np.int32)
    for i in range(len(u)):
        a = _label(u[i], salt, domain)
        b = _label(v[i], salt, domain)
        if remainder and max(a, b) >= 20 * core:
            out[i] = core + min(a, b) % remainder
            continue
        row, col = a // (10 * x), b // (10 * x)
        if row == col:
            offset = min(a % x, b % x)
            col = (row + 1 + offset) % (x + 1)
        high, low = max(row, col), min(row, col)
        out[i] = high * (high - 1) // 2 + low
    return out


def epr(u, v, x, seed=173):
    """Route on 2x+1 cyclic rows of x columns, giving p = x(2x+1)."""
    x = index(x)
    if x < 1:
        raise ValueError("x must be positive.")
    p = x * (2 * x + 1)
    u, v, salt = _inputs(u, v, p, seed)
    return _epr(u, v, salt, x, p)


@njit
def _epr(u, v, salt, x, p):
    out = np.empty(len(u), dtype=np.int32)
    for i in range(len(u)):
        ra, ca = divmod(_label(u[i], salt, p), x)
        rb, cb = divmod(_label(v[i], salt, p), x)
        if ra == rb:
            out[i] = ra * x + (ca + cb) % x
        elif (rb - ra) % (2 * x + 1) <= x:
            out[i] = rb * x + ca
        else:
            out[i] = ra * x + cb
    return out


def eps(u, v, q, seed=173):
    """Route on the q(q+1) affine lines over a prime field of order q."""
    q = index(q)
    if q < 2:
        raise ValueError("q must be prime.")
    u, v, salt = _inputs(u, v, q * (q + 1), seed)
    if any(q % d == 0 for d in range(2, isqrt(q) + 1)):
        raise ValueError("q must be prime.")
    inv = np.array([0] + [pow(d, -1, q) for d in range(1, q)], dtype=np.int64)
    return _eps(u, v, salt, q, inv)


@njit
def _eps(u, v, salt, q, inv):
    domain = q * q * (q + 1)
    out = np.empty(len(u), dtype=np.int32)
    for i in range(len(u)):
        a, phase_a = divmod(_label(u[i], salt, domain), q + 1)
        b, phase_b = divmod(_label(v[i], salt, domain), q + 1)
        x, y = divmod(a, q)
        other_x, other_y = divmod(b, q)
        # Equal points can use any incident line. Direction q denotes vertical.
        if a == b:
            slope = (phase_a + phase_b) % (q + 1)
        elif x == other_x:
            slope = q
        else:
            slope = (other_y - y) * inv[(other_x - x) % q] % q
        if slope == q:
            out[i] = x
        else:
            out[i] = q + slope * q + (y - slope * x) % q
    return out
