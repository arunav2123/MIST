"""The eigenvalue problem H v = lambda M v of ``mist.eig`` with fewer copies of the matrices on the device.

The same reduction, M = C C^dagger and A = C^-1 Hh C^-dagger with Hh the Hermitian part of H, and the same dense
eigen-solver. The reduction is one compiled program, the reduced matrix is handed over to the eigen-solver, and for a
block-diagonal M (the area matrix: one block per interface) the Cholesky factor is taken block by block. Measured on
an A100 at 11 700 unknowns, twelve blocks: 8.3 GiB against 12.3 GiB for ``mist.eig``, two matrices of that size
being the arguments; the eigen-solver of the library takes about six of the others.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cholesky, solve_triangular

from mist.eig import Spectrum, hermitian_part


@jax.jit
def _reduce(H, M):
    C = cholesky(M, lower=True)
    X = solve_triangular(C, hermitian_part(H), lower=True)
    return C, hermitian_part(solve_triangular(C, X.conj().T, lower=True).conj().T)


@partial(jax.jit, static_argnames="blocks")
def _reduce_blocks(H, M, blocks: int):
    n = H.shape[0]
    L, k = n // blocks, jnp.arange(blocks)
    C = jax.vmap(lambda b: cholesky(b, lower=True))(M.reshape(blocks, L, blocks, L)[k, :, k, :])
    rows = lambda Y: jax.vmap(lambda c, y: solve_triangular(c, y, lower=True))(C, Y.reshape(blocks, L, n)).reshape(n, n)
    return C, hermitian_part(rows(rows(hermitian_part(H)).conj().T).conj().T)


@jax.jit
def _back(C, U):
    if C.ndim == 2:
        return solve_triangular(C.conj().T, U, lower=False)
    n = U.shape[0]
    upper = lambda c, u: solve_triangular(c.conj().T, u, lower=False)
    return jax.vmap(upper)(C, U.reshape(C.shape[0], C.shape[1], n)).reshape(n, n)


# the reduced matrix is Hermitian already and is not used again: its memory is given to the eigen-solver
_eigh = jax.jit(lambda A: jnp.linalg.eigh(A, symmetrize_input=False), donate_argnums=(0,))


def generalized_eigh(H, M, blocks: int | None = None):
    """Eigenpairs of the Hermitian part of H on the positive-definite M, as ``mist.eig.generalized_eigh``:
    eigenvalues ascending, vectors M-orthonormal, differentiable in the same way.

    blocks: the number of equal diagonal blocks of M if it is block diagonal (the area matrix: the number of
    interfaces). What M holds outside these blocks is not read. None: any M.
    """
    n = H.shape[-1]
    if blocks is not None and (blocks < 1 or n % blocks):
        raise ValueError(f"blocks = {blocks} does not divide the {n} unknowns into equal diagonal blocks of M")
    C, A = _reduce(H, M) if blocks is None else _reduce_blocks(H, M, blocks=int(blocks))
    if isinstance(A, jax.core.Tracer):  # inside a transformation the memory of A is not ours to give
        w, U = jnp.linalg.eigh(A, symmetrize_input=False)
    else:
        w, U = _eigh(A)
    del A
    return w, _back(C, U)


@jax.jit
def _diagnostics(H, M, w, v):
    Hv = H @ v
    return (jnp.linalg.norm(H - H.conj().T) / jnp.linalg.norm(H),
            jnp.linalg.norm(Hv - w * (M @ v)) / jnp.maximum(jnp.linalg.norm(Hv), 1e-30))


def spectrum(H, M, blocks: int | None = None) -> Spectrum:
    """``mist.eig.spectrum`` by ``generalized_eigh``: values, vectors, the skew ratio of H and the residual of the
    lowest pair against the raw H."""
    w, V = generalized_eigh(H, M, blocks)
    return Spectrum(w, V, *_diagnostics(H, M, w[0], V[:, 0]))
