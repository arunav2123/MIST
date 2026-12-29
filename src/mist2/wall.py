"""Thin resistive wall inside the vacuum region of a free-boundary equilibrium (``mist.wall`` on the elements).

The wall sits on the coordinate surface s = ``Resolution.wall`` of the vacuum region, with vacuum behind it up to
a perfectly conducting wall at s = ``outer``. Its surface carries one more unknown beside the interface
displacements eta: the value alpha_w of a_theta there, that is the normal flux P_w = J b^r = -i N alpha_w. The
vacuum region (mu = 0, no gauge term) is split at the wall: with S1 and S2 the Schur complements of its energy on
[0, wall] and [wall, outer] (``region.interval_schur``; alpha = 0 on the conductor) and T0 the face map of the
plasma boundary, the energy is the quadratic form of the real symmetric matrix

    K = [[H, B], [B', K_ww]]  on (eta, alpha_w),   B = T0' S1[boundary, wall],   K_ww = S1[wall, wall] + S2[wall, wall],

B in the rows of the plasma boundary and H the interface Hessian with the wall perfectly conducting. Eliminating
alpha_w gives the Hessian with the conductor at s = outer on the elements of [0, wall] and [wall, outer]. In the
variables of MIST, H_bw = i B N^-1 and H_ww = N^-1 K_ww N^-1.

The wall equation of ``mist.wall``, gamma P_w = -(1 / sigma d) Lap S P_w with Lap the stiffness matrix of the
surface Laplacian of the wall (real symmetric under stellarator symmetry) and the plasma in balance,
H eta + B alpha_w = 0, becomes the real symmetric problem

    gamma alpha_w = -(N^-1 Lap N^-1) (K_ww - B' H^-1 B) alpha_w.

The rates returned are gamma mu0 sigma d, in inverse length units of the equilibrium. Validity, as in MIST: the
equilibrium must be stable with the wall perfectly conducting; the number of growing wall modes is the number of
negative eigenvalues with the wall removed minus that with the wall conducting. The wall modes have no inertia:
rates, modes and that number do not depend on ``Resolution.mass_norm``, which sets only the mass matrix of the
two reference spectra ``ideal_wall`` and ``no_wall``.

Measured with the default (E, p) = (2, 6): the growing rate of the exact cylinder to 1.1e-7 at aspect ratio 1e4
(the toroidal correction; 1.5e-6 for ``mist.wall`` with 16 radial steps), and all rates of ``mist.wall`` with 112
steps and the cut at 1e-4 to 2e-11 on the tokamak and 5e-8 to 1.5e-7 on the W7-X reference case. On W7-X that is
the difference of the Zernike element of mist2 from the conducting core of MIST: with that core (axis = "cut",
axis_radius = 1e-4, 8 elements) and (E, p) = (4, 10) the rates agree to 1e-10.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from mist import geometry as geo
from mist.io import EquilibriumData
from mist.wall import ResistiveWall

from .fourier import project, window
from .node import sym
from .operator import Resolution, _program_key, _traced, assemble, check
from .region import face_maps, interval_schur, tables


class WallBlocks(NamedTuple):
    """Vacuum energy with alpha_w free on the surface s = wall: the blocks beside the interface Hessian, (L, L)
    real."""

    K_bw: jnp.ndarray  # plasma boundary (eta) with alpha_w
    K_ww: jnp.ndarray  # alpha_w with itself: the vacuum on both sides of the wall
    stiffness: jnp.ndarray  # surface Laplacian of the wall on P_w, int grad_s(psi)* . grad_s(kappa) dS / (2 pi)^2
    fold: jnp.ndarray  # fold indicator of the vacuum region up to s = outer: positive unless the coordinates fold
    defect: jnp.ndarray  # largest discarded part of a convolution matrix (0 for exact stellarator symmetry)


def check_wall(eq: EquilibriumData, wall, outer):
    """Raise ValueError unless a resistive wall at s = wall has vacuum behind it up to a conductor at s = outer
    (traced values are passed)."""
    if not eq.free:
        raise ValueError("a resistive wall needs a free-boundary equilibrium (vacuum region)")
    if not (_traced(wall) or _traced(outer)) and not float(wall) < float(outer) <= 1:
        raise ValueError("a resistive wall needs vacuum behind it: wall < outer <= 1 "
                         "(outer = perfectly conducting wall, 1 = computational boundary)")


def wall_blocks(eq: EquilibriumData, res: Resolution, outer=1.0, n0=None, wall=None) -> WallBlocks:
    """Vacuum response with alpha_w on the surface s = res.wall left free and a conducting wall at s = outer.

    ``res.elements`` elements of ``res.order`` on each side of the wall. n0, wall: optional values in place of
    res.n0 and res.wall, as in ``assemble``; they and ``outer`` may be JAX arrays and do not recompile.
    """
    check(eq, res, n0, wall)
    wall = res.wall if wall is None else wall
    check_wall(eq, wall, outer)
    n0 = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    return _wall_blocks_jit(eq, _program_key(res), jnp.asarray(outer, dtype=float), n0, jnp.asarray(wall, dtype=float))


@partial(jax.jit, static_argnames=("res",))
def _wall_blocks_jit(eq: EquilibriumData, res: Resolution, outer, n0, wall) -> WallBlocks:
    i = eq.regions - 1
    md, grid, w = window(eq, res, n0)
    tab = tables(res, eq.nfp)[1]
    L = md.m.shape[0]
    inner, outer_rz, power = eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i)
    unit = jnp.asarray(np.linspace(0, 1, res.elements + 1))
    schur = lambda edges: interval_schur(eq, md, grid, w, tab, edges, inner, outer_rz, power, eq.mu[i])
    S1, _, fold1, defect1 = schur(wall * unit)
    S2, _, fold2, defect2 = schur(wall + (outer - wall) * unit)
    T0, _, _, _, defect0 = face_maps(eq, md, grid, w, inner, outer_rz, power, eq.bc[i, 0], 0.0)

    c, dc = geo.coefficients(inner, outer_rz, power, wall)
    a = geo.frame(eq, w, c, dc)[:, 1:]
    metric = jnp.einsum("pai,pbi->pab", a, a)
    inv = geo.inv2(metric)
    da = jnp.sqrt(metric[:, 0, 0] * metric[:, 1, 1] - metric[:, 0, 1] ** 2)
    Ctt, Ctz, Czz = project(md, grid, jnp.stack([da * inv[:, 0, 0], da * inv[:, 0, 1], da * inv[:, 1, 1]])).real
    m, n = md.m, md.n
    stiff = (m[:, None] * Ctt * m[None, :] + m[:, None] * Ctz * n[None, :] + n[:, None] * Ctz * m[None, :]
             + n[:, None] * Czz * n[None, :])
    return WallBlocks(T0.T @ S1[:L, L:], sym(S1[L:, L:] + S2[:L, :L]), sym(stiff), jnp.minimum(fold1, fold2),
                      jnp.maximum(defect0, jnp.maximum(defect1, defect2)))


def resistive_wall(eq: EquilibriumData, res: Resolution, outer: float = 1.0) -> ResistiveWall:
    """Growth rates of the wall modes for a thin resistive wall at s = res.wall of the vacuum region.

    The result is that of ``mist.wall.resistive_wall``: rates largest first, the columns of ``flux`` the normal
    flux P_w = -i N alpha_w of every mode (imaginary: alpha_w is real) and those of ``eta`` its interface
    displacement (real). ``skew`` is 0: the extended matrix is symmetric by construction.

    ValueError where the coordinates fold, in a region or in the vacuum between the wall and the conductor at
    s = outer: the rates have no meaning there. The eigenvalue problems are solved in NumPy, so the function is not
    traced; ``wall_blocks`` and ``assemble`` are the differentiable parts.
    """
    wb = wall_blocks(eq, res, outer)
    op = assemble(eq, res)
    if not (np.all(np.asarray(op.fold) > 0) and float(wb.fold) > 0):
        raise ValueError(f"folded coordinates: fold = {np.asarray(op.fold)} in the regions (the vacuum region up to "
                         f"the wall) and {float(wb.fold):.3g} in the vacuum region up to the conductor at s = outer; "
                         "the wall modes have no meaning")
    H, M, Kww = np.asarray(op.H), np.asarray(op.M), np.asarray(wb.K_ww)
    L = len(op.mn)
    n = np.asarray(op.mn[:, 1], dtype=float)
    B = np.zeros((H.shape[0], L))
    B[H.shape[0] - L:] = np.asarray(wb.K_bw)  # only the plasma boundary touches the vacuum region

    S = sym(Kww - B.T @ np.linalg.solve(H, B))
    c = np.linalg.cholesky(np.asarray(wb.stiffness) / np.outer(n, n))
    val, y = np.linalg.eigh(sym(c.T @ S @ c))
    alpha = c @ y  # eigh returns val ascending, so the rates -val are largest first
    eta = -np.linalg.solve(H, B @ alpha)
    ideal = sla.eigh(H, M, eigvals_only=True)
    open_ = sla.eigh(sym(H - B @ np.linalg.solve(Kww, B.T)), M, eigvals_only=True)
    return ResistiveWall(-val, -1j * n[:, None] * alpha, eta, ideal, open_, 0.0, op.mn)


def conducting_wall_spectrum(eq: EquilibriumData, res: Resolution, wall: float) -> np.ndarray:
    """Eigenvalues with a perfectly conducting wall at s = wall (reference for ``ResistiveWall.no_wall``)."""
    op = assemble(eq, res, wall=wall)
    return sla.eigh(np.asarray(op.H), np.asarray(op.M), eigvals_only=True)
