"""Galerkin element matrices of the region energy, static condensation and the merge of adjacent intervals.

An element carries nb radial functions per harmonic; unknown (i, l) = function i of harmonic l sits at i L + l.
Its matrix is the region energy of ``node`` by Gauss quadrature. The functions that vanish on the element
boundary are eliminated (Schur complement), and intervals are joined by eliminating alpha on their common
boundary.

The eliminated blocks are positive definite as long as |mu| stays below the first Dirichlet resonance of the
element and indefinite beyond it, so they are factorised by LU, not Cholesky.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .node import sym


def stiffness(Q00, Q10, Q11, A, dA, wq):
    """Element matrix (nb L, nb L) from the node matrices Q (nq, L, L) and the weights wq (nq,).

    A, dA: the radial functions and their derivatives at the nodes, (nq, nb) if common to all harmonics or
    (L, nq, nb) per harmonic.
    """
    spec = "q,qi,qj,qlk->iljk" if A.ndim == 2 else "q,lqi,kqj,qlk->iljk"
    K = jnp.einsum(spec, wq, A, A, Q00) + jnp.einsum(spec, wq, dA, dA, Q11)
    X = jnp.einsum(spec, wq, dA, A, Q10)
    nb, L = K.shape[:2]
    return (K + X + X.transpose(2, 3, 0, 1)).reshape(nb * L, nb * L)


def condense(K, keep: int, first: bool, solution: bool = False):
    """Schur complement (keep, keep) of K on its first (or last) ``keep`` unknowns. solution: also X; at the
    stationary point of the energy the other unknowns are -X times the kept ones."""
    if K.shape[0] == keep:
        S, X = sym(K), jnp.zeros((0, keep))
    else:
        if first:
            Kbb, Kbi, Kii = K[:keep, :keep], K[:keep, keep:], K[keep:, keep:]
        else:
            Kbb, Kbi, Kii = K[-keep:, -keep:], K[-keep:, :-keep], K[:-keep, :-keep]
        X = jnp.linalg.solve(Kii, Kbi.T)
        S = sym(Kbb - Kbi @ X)
    return (S, X) if solution else S


def condense_blocks(K, nb: int, keep: tuple):
    """Schur complement of an element matrix on its functions ``keep`` (the first or the last ones) from its upper
    blocks: K holds the blocks (L, L) of the pairs i <= j of np.triu_indices(nb), each an array of its own. The
    other functions are eliminated one after the other, each by the LU of one block, with no matrix larger than
    (L, nb L). There is no pivoting between blocks (``blocks``)."""
    L = K[0].shape[-1]
    blk = {(int(i), int(j)): k for k, (i, j) in zip(K, zip(*np.triu_indices(nb)))}
    get = lambda a, b: blk[a, b] if a <= b else blk[b, a].T
    live = list(range(nb))
    for j in sorted(set(live) - set(keep)):
        live.remove(j)
        Y = jnp.linalg.solve(blk[j, j], jnp.concatenate([get(j, b) for b in live], axis=1))
        blk = {(a, b): blk[a, b] - get(a, j) @ Y[:, y * L : (y + 1) * L]
               for x, a in enumerate(live) for y, b in enumerate(live) if x <= y}
    return sym(jnp.block([[get(a, b) for b in keep] for a in keep]))


def merge(Sa, Sb):
    """Schur complement (2L, 2L) of two adjacent intervals, a inside b: alpha on the common boundary is
    eliminated; unknowns (inner of a, outer of b)."""
    L = Sa.shape[0] // 2
    X = jnp.linalg.solve(Sa[L:, L:] + Sb[:L, :L], jnp.hstack([Sa[L:, :L], Sb[:L, L:]]))
    Z = jnp.zeros((L, L))
    return sym(jnp.block([[Sa[:L, :L], Z], [Z, Sb[L:, L:]]]) - jnp.vstack([Sa[:L, L:], Sb[L:, :L]]) @ X)


def chain(S):
    """Schur complement (2L, 2L) of a sequence of adjacent intervals S (E, 2L, 2L), ordered outwards."""
    out = S[0]
    for e in range(1, S.shape[0]):
        out = merge(out, S[e])
    return out
