"""Radial bases and quadrature rules of the spectral elements (NumPy: constants of the compiled program).

Annular element, x in [-1, 1], degree p: the two vertex functions (1 -+ x) / 2 and the integrated Legendre
functions phi_j = (P_j - P_{j-2}) / sqrt(2 (2j - 1)), j = 2..p, which vanish at both ends and have
phi_j' = sqrt((2j - 1) / 2) P_{j-1}.

Axis element, rho in [0, 1], s = rho^2, harmonic m with e = |m| (e = 2 for m = 0): the interior functions
Z_j = sqrt(2j + e + 2) rho^e (1 - s) P_j^(1, e)(2s - 1), j = 0..N-1, which vanish at rho = 1, and the boundary
function Z_N = rho^e. Every function has the leading power rho^e of a regular harmonic at the coordinate axis,
followed by even powers.
"""
from __future__ import annotations

import numpy as np


def gauss(q: int):
    """Gauss-Legendre points and weights (q,) on [-1, 1]."""
    return np.polynomial.legendre.leggauss(q)


def lobatto(p: int, x):
    """Annular basis of degree p and its derivative at the points x: (q, p + 1), vertex functions first."""
    x = np.asarray(x, dtype=float)
    P = np.ones((p + 1, x.size))
    P[1] = x
    for j in range(2, p + 1):
        P[j] = ((2 * j - 1) * x * P[j - 1] - (j - 1) * P[j - 2]) / j
    phi, dphi = np.empty((x.size, p + 1)), np.empty((x.size, p + 1))
    phi[:, 0], dphi[:, 0] = (1 - x) / 2, -0.5
    phi[:, 1], dphi[:, 1] = (1 + x) / 2, 0.5
    for j in range(2, p + 1):
        phi[:, j] = (P[j] - P[j - 2]) / np.sqrt(2 * (2 * j - 1))
        dphi[:, j] = np.sqrt((2 * j - 1) / 2) * P[j - 1]
    return phi, dphi


def jacobi(count: int, a: int, b: int, x):
    """Jacobi polynomials P_j^(a, b)(x), j = 0..count-1, by the three-term recurrence: (count, x.size)."""
    P = np.ones((count, x.size))
    if count > 1:
        P[1] = (a - b + (a + b + 2) * x) / 2
    for j in range(2, count):
        t = 2 * j + a + b
        P[j] = ((t - 1) * (t * (t - 2) * x + a * a - b * b) * P[j - 1]
                - 2 * (j + a - 1) * (j + b - 1) * t * P[j - 2]) / (2 * j * (j + a + b) * (t - 2))
    return P


def zernike(m, N: int, rho, scalar: bool = False):
    """Axis basis of the harmonics m (L,) and its derivative d/d rho at the points rho: (L, nq, N + 1).

    The boundary function is the last one; it is the only one that does not vanish at rho = 1 (value 1).
    scalar: the basis of a scalar function, e = 0 for m = 0 (an even series with a free value on the axis), at
    points rho > 0; otherwise that of the covariant component alpha, e = 2 for m = 0.
    """
    m, rho = np.asarray(m), np.asarray(rho, dtype=float)
    s, x = rho**2, 2 * rho**2 - 1
    j = np.arange(N)[:, None]
    lead = (lambda k: abs(int(k))) if scalar else (lambda k: abs(int(k)) or 2)
    tables = {}
    for e in {lead(k) for k in m}:
        P = jacobi(N, 1, e, x)
        dP = np.concatenate([np.zeros((1, x.size)), jacobi(N - 1, 2, e + 1, x)])  # row j: P_{j-1}^(2, e+1)
        norm = np.sqrt(2 * j + e + 2)
        Z = norm * rho**e * (1 - s) * P
        dZ = norm * ((e * rho ** (e - 1) - (e + 2) * rho ** (e + 1)) * P
                     + 2 * (j + e + 2) * rho ** (e + 1) * (1 - s) * dP)
        tables[e] = np.vstack([Z, rho**e]).T, np.vstack([dZ, e * rho ** (e - 1)]).T
    A = np.stack([tables[lead(k)][0] for k in m])
    dA = np.stack([tables[lead(k)][1] for k in m])
    return A, dA


def axis_points(N: int, M: int) -> int:
    """Gauss points in s = rho^2 that integrate the matrix of the axis element of order N to rounding in a window
    whose largest |m| is M: N + 4 + ceil(M / 2)."""
    return N + 4 + (M + 1) // 2


def axis_rule(N: int, M: int, nq: int | None = None):
    """Quadrature in rho on [0, 1] for the axis element: Gauss-Legendre in s = rho^2 with nq points
    (None: ``axis_points``). Returns rho (nq,) and the weights of d rho (they include the factor 1 / (2 rho))."""
    x, w = gauss(axis_points(N, M) if nq is None else nq)
    rho = np.sqrt((x + 1) / 2)
    return rho, w / (4 * rho)
