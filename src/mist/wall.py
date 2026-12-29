"""Thin resistive wall inside the vacuum region of a free-boundary equilibrium.

The wall sits on the coordinate surface s = ``Resolution.wall`` of the vacuum region, with vacuum behind
it up to a perfectly conducting wall at s = ``outer`` (the computational boundary by default). It has
surface conductivity sigma d (thin-wall limit) and carries the surface current K = n x [[b]], which in
vacuum is K = n x grad_s(kappa) with kappa = [[phi]] the jump of the scalar potential. Ohm's law
E_t = K / (sigma d) and Faraday's law give, for a perturbation growing as exp(gamma t) (mu0 = 1),

    gamma b_n = -(1 / sigma d) lap_s(kappa),

lap_s the surface Laplacian. The normal flux through the wall P_w = J b^r is one more unknown beside the
interface displacements eta, and the energy is the quadratic form of the Hermitian matrix

    K = [[H, B], [B^dagger, H_ww]]          on (eta, P_w),

where H is the interface Hessian with the wall perfectly conducting (P_w = 0). The plasma has no inertia
on the wall time scale, H eta + B P_w = 0, so with -sign(J) kappa = B^dagger eta + H_ww P_w

    gamma P_w = -(1 / sigma d) L S P_w,      S = H_ww - B^dagger H^-1 B,

L the stiffness matrix of lap_s on the wall. L is positive definite and S Hermitian, so gamma is real.
The rates returned are gamma mu0 sigma d, in inverse length units of the equilibrium.

Validity: the wall-time ordering needs the equilibrium to be stable with the wall perfectly conducting
(H positive definite); otherwise the mode is ideal. The number of growing wall modes equals the number of
negative eigenvalues with the wall removed (conducting wall at ``outer``) minus the number with the wall
perfectly conducting (inertia of K), so all rates are negative if nothing is unstable without the wall.
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla

from .io import EquilibriumData
from .operator import Resolution, assemble, wall_blocks


class ResistiveWall(NamedTuple):
    rates: np.ndarray  # (L,) gamma mu0 sigma d [1/length], largest (most unstable) first
    flux: np.ndarray  # (L, L) columns: wall normal flux P_w of each mode
    eta: np.ndarray  # (N L, L) columns: interface displacement of each mode
    ideal_wall: np.ndarray  # eigenvalues of H on M with the wall perfectly conducting
    no_wall: np.ndarray  # eigenvalues with the wall removed (conducting wall at ``outer``)
    skew: float  # ||K - K^dagger|| / ||K|| of the extended matrix
    mn: np.ndarray  # (L, 2) harmonic labels

    @property
    def valid(self) -> bool:
        """True if the equilibrium is stable with the wall perfectly conducting."""
        return bool(self.ideal_wall[0] > 0)

    @property
    def unstable(self) -> int:
        return int(np.sum(self.rates > 0))


def resistive_wall(eq: EquilibriumData, res: Resolution, outer: float = 1.0) -> ResistiveWall:
    """Growth rates of the wall modes for a thin resistive wall at s = res.wall of the vacuum region."""
    res.check(eq)
    if not eq.free:
        raise ValueError("a resistive wall needs a free-boundary equilibrium (vacuum region)")
    if not res.wall < outer <= 1:
        raise ValueError("a resistive wall needs vacuum behind it: wall < outer <= 1 "
                         "(outer = perfectly conducting wall, 1 = computational boundary)")
    op = assemble(eq, res)
    wb = wall_blocks(eq, res, float(outer))
    H, M = np.asarray(op.H), np.asarray(op.M)
    L = len(op.mn)
    n = H.shape[0]
    B = np.zeros((n, L), dtype=complex)
    B[n - L:] = np.asarray(wb.H_bw)  # only the plasma boundary touches the vacuum region
    C = np.zeros((L, n), dtype=complex)
    C[:, n - L:] = np.asarray(wb.H_wb)
    Hww = np.asarray(wb.H_ww)
    K = np.block([[H, B], [C, Hww]])
    skew = float(np.linalg.norm(K - K.conj().T) / np.linalg.norm(K))
    herm = lambda x: (x + x.conj().T) / 2
    H, Hww, B, M = herm(H), herm(Hww), (B + C.conj().T) / 2, herm(M)

    S = herm(Hww - B.conj().T @ np.linalg.solve(H, B))
    c = np.linalg.cholesky(herm(np.asarray(wb.stiffness)))
    val, y = np.linalg.eigh(herm(c.conj().T @ S @ c))
    rates, flux = -val, c @ y  # eigh returns val ascending, so the rates are largest first
    eta = -np.linalg.solve(H, B @ flux)
    ideal = sla.eigh(H, M, eigvals_only=True)
    open_ = sla.eigh(herm(H - B @ np.linalg.solve(Hww, B.conj().T)), M, eigvals_only=True)
    return ResistiveWall(rates, flux, eta, ideal, open_, skew, op.mn)


def conducting_wall_spectrum(eq: EquilibriumData, res: Resolution, wall: float) -> np.ndarray:
    """Eigenvalues with a perfectly conducting wall at s = wall (reference for ``ResistiveWall.no_wall``)."""
    op = assemble(eq, replace(res, wall=wall))
    return sla.eigh((np.asarray(op.H) + np.asarray(op.H).conj().T) / 2, np.asarray(op.M), eigvals_only=True)
