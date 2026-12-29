"""Floquet window and the convolution matrices of grid functions.

Harmonics exp[i(m theta + n zeta)] with n = n0 + j Nfp: the m-major product of a range of m and a range of j.
conv(f)[l, l'] is the mean over the angles of f exp[-i((m_l - m_l') theta + (n_l - n_l') zeta)]. It depends on
differences of labels only, so the toroidal mode number n0 enters the operator through the vectors n and m / n
alone and may be a traced number.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from mist import geometry as geo
from mist.io import EquilibriumData


class Modes(NamedTuple):
    m: jnp.ndarray  # (L,) poloidal mode numbers, float
    n: jnp.ndarray  # (L,) toroidal mode numbers n0 + j Nfp, float
    dm: np.ndarray  # (Lm, Lm) differences of the poloidal mode numbers of the window
    dj: np.ndarray  # (Lj, Lj) differences of the toroidal indices j


def modes(res, nfp: int, n0) -> Modes:
    """Harmonics of the window of ``res`` with the toroidal mode number n0, a (possibly traced) scalar."""
    m, n = res.labels(nfp).T
    j = (n - res.n0) // nfp
    mu, ju = np.unique(m), np.unique(j)
    n = n0 + jnp.asarray(j * nfp, dtype=float)
    return Modes(jnp.asarray(m, dtype=float), n, mu[:, None] - mu, ju[:, None] - ju)


def parity_pairs(labels):
    """Positions in a window (L, 2) of the harmonics (m, n) with m > 0, or m = 0 and n > 0, those of (-m, -n), and that
    of (0, 0)."""
    labels = np.asarray(labels).astype(int)
    position = {(int(m), int(n)): k for k, (m, n) in enumerate(labels)}
    if any((-m, -n) not in position for m, n in position):
        raise ValueError("the window must hold (-m, -n) with every (m, n): symmetric m_range and j_range, n0 = 0")
    half = [k for k, (m, n) in enumerate(labels) if m > 0 or (m == 0 and n > 0)]
    return half, [position[int(-labels[k, 0]), int(-labels[k, 1])] for k in half], position[0, 0]


def angles(eq: EquilibriumData, res):
    """Angular quadrature points and the grid shape (n_theta, n_zeta).

    Nothing depends on zeta in an axisymmetric equilibrium: one toroidal point is exact there.
    """
    if eq.axisymmetric:
        return jnp.asarray(2 * np.pi * np.arange(res.grid) / res.grid), jnp.zeros(res.grid), (res.grid, 1)
    theta, zeta = geo.angle_grid(eq.nfp, res.grid)
    return theta, zeta, (res.grid, res.grid)


def window(eq: EquilibriumData, res, n0):
    """The harmonics (``modes``), the shape of the angular grid and the phases ``geo.wave`` at its points."""
    theta, zeta, grid = angles(eq, res)
    return modes(res, eq.nfp, n0), grid, geo.wave(eq, theta, zeta)


def project(md: Modes, grid, a):
    """Convolution matrices (..., L, L), complex, of grid functions a (..., n_theta n_zeta).

    For a stellarator-symmetric equilibrium the matrix of an even function of (theta, zeta) is real symmetric
    and that of an odd function is i times a real antisymmetric matrix.
    """
    nt, nz = grid
    F = jnp.fft.fft2(a.reshape(a.shape[:-1] + (nt, nz))) / (nt * nz)
    if nz == 1:  # zeta-independent functions couple equal toroidal mode numbers only
        out = F[..., md.dm % nt, 0][..., :, None, :, None] * (md.dj == 0)[None, :, None, :]
    else:
        out = F[..., (md.dm % nt)[:, None, :, None], (md.dj % nz)[None, :, None, :]]
    L = md.m.shape[0]
    return out.reshape(out.shape[:-4] + (L, L))  # [m, j, m', j'] -> [harmonic, harmonic']
