"""Coordinate evaluation of the fixed-support fourth-vertex bound."""

import numpy as np
from numba import njit

EPS = np.finfo(np.float64).eps


@njit
def angle(a, b, c, r, w):
    """Return kappa, affine dimension of ABC, and the zero-direction flag.

    Rank-revealing two-column orthogonalization with a second pass avoids
    forming a Gram inverse. For a zero-dimensional span every direction is
    normal. A zero direction takes precedence and has kappa = 0 by convention.
    """
    d = w - r
    n2 = d @ d
    u, v = b - a, c - a
    if v @ v > u @ u:
        u, v = v, u
    major = np.sqrt(u @ u)
    tol = max(2, len(a)) * EPS
    rank = 0
    if major > 0.0:
        u = u / major
        v = v - (u @ v) * u
        v = v - (u @ v) * u
        minor = np.sqrt(v @ v)
        rank = 1
        if minor > tol * major:
            rank = 2
            v = v / minor
    # Account for roundoff in forming r from a convex combination.
    scale2 = max(major * major, w @ w, r @ r)
    if n2 <= tol * tol * scale2:
        return 0.0, rank, True
    if rank == 0:
        return 1.0, rank, False
    normal = d - (u @ d) * u
    if rank == 2:
        normal = normal - (v @ normal) * v
    return min(1.0, (normal @ normal) / n2), rank, False


@njit
def evaluate(q, a, b, c, r, w):
    """Compute the projected segment score directly in the embedding space."""
    kappa, rank, zero = angle(a, b, c, r, w)
    z = q - r
    d = w - r
    t = 0.0 if zero else min(1.0, max(0.0, (z @ d) / (d @ d)))
    e = z - t * d
    return kappa, rank, zero, z @ z, e @ e
