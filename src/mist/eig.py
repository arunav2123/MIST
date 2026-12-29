"""Differentiable generalized Hermitian eigenproblems H v = lambda M v and Ritz projections."""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax.scipy.linalg import cholesky, solve_triangular


def hermitian_part(H):
    return (H + H.conj().T) / 2


def skew_ratio(H):
    """||H - H^dagger|| / ||H||: zero for an exact force/coordinate duality."""
    return jnp.linalg.norm(H - H.conj().T) / jnp.linalg.norm(H)


def generalized_eigh(H, M):
    """Eigenpairs of the Hermitian part of H on the positive-definite M.

    Cholesky reduction M = C C^dagger, A = C^-1 Hh C^-dagger, so jax.numpy.linalg.eigh's
    differentiation rule applies. Eigenvalue derivatives are exact for simple eigenvalues;
    eigenvector derivatives are defined up to a phase. Vectors are M-orthonormal.
    """
    C = cholesky(M, lower=True)
    X = solve_triangular(C, hermitian_part(H), lower=True)
    A = solve_triangular(C, X.conj().T, lower=True).conj().T
    w, U = jnp.linalg.eigh(hermitian_part(A))
    V = solve_triangular(C.conj().T, U, lower=False)
    return w, V


class Spectrum(NamedTuple):
    values: jnp.ndarray
    vectors: jnp.ndarray
    skew: jnp.ndarray
    raw_residual: jnp.ndarray  # lowest Hermitian eigenpair tested against the raw (non-symmetrized) H


def spectrum(H, M) -> Spectrum:
    w, V = generalized_eigh(H, M)
    v = V[:, 0]
    Hv = H @ v
    res = jnp.linalg.norm(Hv - w[0] * (M @ v)) / jnp.maximum(jnp.linalg.norm(Hv), 1e-30)
    return Spectrum(w, V, skew_ratio(H), res)


def ritz(H, M, T):
    """Rayleigh-Ritz on span(T): T^dagger Hh T a = lambda T^dagger M T a.

    Returns values, full-space modes T a, and the relative residual ||H x - lambda M x|| / ||H x||.
    """
    K = T.conj().T @ hermitian_part(H) @ T
    G = T.conj().T @ M @ T
    val, vec = generalized_eigh(K, hermitian_part(G))
    modes = T @ vec
    Hx = H @ modes
    r = jnp.linalg.norm(Hx - (M @ modes) * val, axis=0) / jnp.maximum(jnp.linalg.norm(Hx, axis=0), 1e-30)
    return val, modes, r


def interface_weights(v, M, interfaces: int):
    """Fraction of the M-norm of mode v carried by each interface."""
    w = jnp.real(v.conj() * (M @ v)).reshape(interfaces, -1).sum(1)
    return w / w.sum()
