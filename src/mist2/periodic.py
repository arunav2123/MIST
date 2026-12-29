"""The field-periodic family, n = 0 (mod Nfp), for displacements of odd (sine) parity.

``assemble`` of this package works in the gauge a_zeta = 0, which divides by n, and it refuses n0 = 0 (mod Nfp). The
family is reached here as the limit n0 = eps -> 0 of the same operator. The window must hold (-m, -n) with every
(m, n). For n0 = 0 a stellarator-symmetric equilibrium decouples the two parities

    eta = sum c sin(m theta + n zeta)   (odd)        and        eta = sum c cos(m theta + n zeta)   (even).

Odd part. No region changes its volume, its fluxes or its helicity, so neither the pressures nor the multipliers mu
change, and the harmonic (0, 0) is absent: the limit is the second variation of the energy itself. TERPSICHORE
computes this part (xi^s a sum of sines). With P the exchange (m, n) -> (-m, -n), H(-eps) = P H(eps) P, so the
projection of H(eps) on sines is even in eps. Two values of eps remove the term eps^2,

    X(0) = (4 X(eps) - X(2 eps)) / 3 + O(eps^4),       X = H and M,

and the rounding error is of order 1e-16 / eps^2.

Even part. Not this limit: there the volumes change, and with them the pressures and mu at fixed helicity, and for
n0 -> 0 the poloidal flux of an annular region is not conserved (its net current is). ``cosine.assemble_cosine``
computes it at n0 = 0 itself. The matrix of incompressible fluid ("kinetic", "exb") diverges as 1 / eps^2 on (0, 0).

Measured on a quasi-axisymmetric equilibrium (Nfp = 3, 5 regions, |m| <= 10, |j| <= 3): |H(eps) - H(0)| / |H(0)| = 1.4e-3,
1.6e-4, 1.4e-5, 1.6e-6, 1.4e-7 at eps = 0.3, 0.1, 0.03, 0.01, 0.003. SPECTRE with mu and the fluxes held fixed, central
differences of [[p + B^2 / 2]] for shifted interfaces (even part of the same matrix): 4e-3 to 1.6e-2 for |m|, |n| <= 6.
"""
from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from . import exb
from .fourier import parity_pairs
from .operator import Resolution, assemble


class SineOperator(NamedTuple):
    """H v = lambda M v for eta_i = sum_k v[i, k] (e_mn - e_-m-n) / sqrt(2), e_mn = exp[i (m theta + n zeta)]."""

    H: np.ndarray  # (N K, N K), interface-major
    M: np.ndarray  # (N K, N K)
    labels: np.ndarray  # (K, 2) m, n: m > 0, or m = 0 and n > 0
    basis: np.ndarray  # (L, K) sines in the harmonics res.labels(Nfp)
    fold: float  # as in ``Operator``
    defect: float


def sine_basis(labels) -> np.ndarray:
    """(L, K) orthonormal columns (e_mn - e_-m-n) / sqrt(2) for m > 0, and for m = 0 with n > 0."""
    half, mirror, _ = parity_pairs(labels)
    S = np.zeros((len(labels), len(half)))
    for c, (a, b) in enumerate(zip(half, mirror)):
        S[a, c], S[b, c] = 2**-0.5, -(2**-0.5)
    return S


def project(X, S) -> np.ndarray:
    """Q' X Q with Q = diag(S, ..., S), for a matrix (N L, N L)."""
    L, K = S.shape
    N = X.shape[0] // L
    Y = np.einsum("ka,ikjl,lb->iajb", S, np.asarray(X).reshape(N, L, N, L), S, optimize=True)
    return Y.reshape(N * K, N * K)


def assemble_sine(eq, res: Resolution, eps: float = 0.01, wall=None, field=None) -> SineOperator:
    """The operator of the family n = 0 (mod Nfp), odd parity, in the window of ``res`` (n0 = 0).

    res.mass_norm: "area", "kinetic" or "exb"; field: interior field for "exb" (``exb.mass_matrix``).
    eps: the smaller of the two values of n0, in units of the toroidal mode number.
    """
    if res.n0 != 0:
        raise ValueError("assemble_sine is the family n0 = 0; every other family is that of assemble")
    if not 0 < 2 * eps < 0.5:
        raise ValueError("0 < eps < 0.25 required")
    S = sine_basis(res.labels(eq.nfp))
    plain = replace(res, mass_norm="area") if res.mass_norm == "exb" else res
    H, M, fold, defect = [], [], [], []
    for e in (eps, 2 * eps):
        op = assemble(eq, plain, n0=e, wall=wall)
        mass = exb.mass_matrix(eq, res, field=field, n0=e, wall=wall).M if res.mass_norm == "exb" else op.M
        H.append(project(op.H, S))
        M.append(project(mass, S))
        fold.append(float(np.min(op.fold)))
        defect.append(float(op.defect))
    limit = lambda x: (4 * x[0] - x[1]) / 3
    labels = np.asarray(res.labels(eq.nfp)).astype(int)
    half = labels[(labels[:, 0] > 0) | ((labels[:, 0] == 0) & (labels[:, 1] > 0))]
    return SineOperator(limit(H), limit(M), half, S, min(fold), max(defect))
