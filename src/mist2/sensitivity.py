"""Derivatives of the eigenvalues of the spectral-element interface operator (``mist.sensitivity`` on
``mist2.assemble``).

Partial derivatives with respect to the equilibrium data (``rz``, ``bc``, ``mu`` as independent leaves) by
reverse mode, ``value_and_grad``; derivatives along a tangent of equilibria by one forward pass,
``directional_derivative``. The derivative with respect to ``pressure`` is exactly zero (in a nontrivial Floquet
sector p enters only through the equilibrium) unless the kinetic matrix takes its density from the pressure
(``Resolution.density`` = "pressure"): the density p_v / p_0 then gives the derivative of the eigenvalue with
respect to the pressure of every plasma region, which sums to zero against the pressure itself (the scale of
the pressure drops out) while no floor acts. The operator keeps the stellarator-symmetric part only: gradients
with respect to the odd columns of ``rz`` and ``bc`` vanish to rounding, and tangents must be stellarator
symmetric. The eigenvalues are those of H on the mass matrix of ``Resolution.mass_norm``; the kinetic matrix
depends on ``rz`` and, through its density, on ``pressure``. The E x B matrix (mass_norm = "exb") is computed
outside the compiled program and has no derivatives: it is refused.

Where the coordinates of a region fold (``Operator.fold`` not positive) the operator has no meaning: the
eigenvalue and its derivatives are NaN. The compiled functions are kept, one set per window shape, radial
setting and eigenvalue index; the equilibrium, the toroidal mode number and the wall position are their
arguments.
"""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from mist.eig import generalized_eigh
from mist.io import EquilibriumData

from .operator import Operator, Resolution, _program_key, assemble, check


def _eigenvalue(op: Operator, index: int):
    return generalized_eigh(op.H, op.M)[0][index] * jnp.where(jnp.all(op.fold > 0), 1.0, jnp.nan)


def eigenvalue_fn(res: Resolution, index: int = 0):
    def f(eq: EquilibriumData):
        return _eigenvalue(assemble(eq, res), index)

    return f


@lru_cache(maxsize=None)
def _programs(key: Resolution, index: int):
    """Compiled value, value and gradient, and JVP of eigenvalue ``index`` as functions of (eq, n0, wall)."""
    f = lambda eq, n0, wall: _eigenvalue(assemble(eq, key, n0=n0, wall=wall), index)
    jvp = lambda eq, n0, wall, tangent: jax.jvp(lambda e: f(e, n0, wall), (eq,), (tangent,))
    return jax.jit(f), jax.jit(jax.value_and_grad(f)), jax.jit(jvp)


def _run(kind: int, eq: EquilibriumData, res: Resolution, index: int, *args):
    check(eq, res)
    if res.mass_norm == "exb":
        raise NotImplementedError('mist2.sensitivity differentiates the eigenvalues on the area and on the kinetic '
                                  'matrix: the E x B matrix (mass_norm = "exb") is not traced and has no derivatives')
    size = (eq.regions - 1) * len(res.labels(eq.nfp))
    if not -size <= index < size:  # an index outside an array is clamped by JAX
        raise ValueError(f"eigenvalue index {index} outside the spectrum of {size} eigenvalues")
    n0, wall = jnp.asarray(res.n0, dtype=float), jnp.asarray(res.wall, dtype=float)
    return _programs(_program_key(res), index)[kind](eq, n0, wall, *args)


def value_and_grad(eq: EquilibriumData, res: Resolution, index: int = 0):
    """(lambda_index, d lambda / d eq) with the gradient as an EquilibriumData pytree."""
    return _run(1, eq, res, index)


def directional_derivative(eq: EquilibriumData, res: Resolution, tangent: EquilibriumData, index: int = 0):
    """(lambda_index, d lambda_index along tangent) by one forward-mode (JVP) pass."""
    tangent = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.result_type(x)), tangent)
    return _run(2, eq, res, index, tangent)


def finite_difference_check(eq: EquilibriumData, res: Resolution, direction: EquilibriumData,
                            steps=(1e-3, 1e-4, 1e-5), index: int = 0):
    """Compare the JVP with central differences along ``direction``; returns (jvp, [fd per step])."""
    _, jv = directional_derivative(eq, res, direction, index)
    out = []
    for h in steps:
        ep = jax.tree_util.tree_map(lambda a, d: a + h * d, eq, direction)
        em = jax.tree_util.tree_map(lambda a, d: a - h * d, eq, direction)
        out.append(float((_run(0, ep, res, index) - _run(0, em, res, index)) / (2 * h)))
    return float(jv), np.array(out)
