"""Derivatives of interface-stability eigenvalues.

Two kinds of derivative are available:

1. Partial derivatives with respect to the equilibrium data (interface harmonics ``rz``, one-sided
   field harmonics ``bc``, Beltrami multipliers ``mu``), treating them as independent:
   ``value_and_grad``. This is exact reverse-mode AD through geometry, the regional collocation
   solve, assembly and the generalized eigensolver.

2. Total derivatives along a family of *equilibria*, e.g. d lambda / d pscale. The equilibrium is
   computed by SPEC/SPECTRE (not differentiable here), so its tangent d(eq)/d(param) is supplied,
   e.g. by central differences of two equilibrium runs (``tangent_from_equilibria``), and contracted
   with one forward-mode pass (``directional_derivative``). Pressure itself has zero partial
   derivative: in a nontrivial Floquet sector p enters the operator only through the equilibrium.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .eig import generalized_eigh
from .io import EquilibriumData
from .operator import Resolution, assemble


def eigenvalue_fn(res: Resolution, index: int = 0):
    def f(eq: EquilibriumData):
        op = assemble(eq, res)
        return generalized_eigh(op.H, op.M)[0][index]

    return f


def value_and_grad(eq: EquilibriumData, res: Resolution, index: int = 0):
    """(lambda_index, d lambda / d eq) with the gradient as an EquilibriumData pytree."""
    return jax.jit(jax.value_and_grad(eigenvalue_fn(res, index)))(eq)


def tangent_from_equilibria(eq_plus: EquilibriumData, eq_minus: EquilibriumData, step: float) -> EquilibriumData:
    """Central-difference tangent (eq_plus - eq_minus) / (2 step) of two equilibria of one family."""
    if eq_plus.m != eq_minus.m or eq_plus.n != eq_minus.n or eq_plus.regions != eq_minus.regions:
        raise ValueError("equilibria must share resolution and region count")
    return jax.tree_util.tree_map(lambda a, b: (a - b) / (2 * step), eq_plus, eq_minus)


def directional_derivative(eq: EquilibriumData, res: Resolution, tangent: EquilibriumData, index: int = 0):
    """(lambda_index, d lambda_index along tangent) by one forward-mode (JVP) pass."""
    tangent = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.result_type(x)), tangent)
    return jax.jit(lambda e, t: jax.jvp(eigenvalue_fn(res, index), (e,), (t,)))(eq, tangent)


def total_derivative(fn, eq: EquilibriumData, tangent: EquilibriumData):
    """(fn(eq), d fn along tangent) for any scalar JAX function of the equilibrium (one JVP pass).

    Example: the interface ballooning eigenvalue,
    ``fn = lambda e: ballooning.solve(e, 4, 16.0, theta0=0.0).values[0]``.
    """
    tangent = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.result_type(x)), tangent)
    v, d = jax.jvp(fn, (eq,), (tangent,))
    return float(v), float(d)


def finite_difference_check(eq: EquilibriumData, res: Resolution, direction: EquilibriumData,
                            steps=(1e-3, 1e-4, 1e-5), index: int = 0):
    """Compare the JVP with central differences along ``direction``; returns (jvp, [fd per step])."""
    f = jax.jit(eigenvalue_fn(res, index))
    _, jv = directional_derivative(eq, res, direction, index)
    out = []
    for h in steps:
        ep = jax.tree_util.tree_map(lambda a, d: a + h * d, eq, direction)
        em = jax.tree_util.tree_map(lambda a, d: a - h * d, eq, direction)
        out.append(float((f(ep) - f(em)) / (2 * h)))
    return float(jv), np.array(out)
