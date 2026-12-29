"""Hamilton rays of the principal interface symbol, with exact autodiff gradients.

dq/dt = d lambda_0/dk, dk/dt = -d lambda_0/dq for one asymptotically isolated branch. The ray
parameter is not physical time (lambda_0 is a static stiffness). Branch crossings or leading-order
degeneracies need a coupled envelope problem.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import geometry as geo
from .io import EquilibriumData


def hamiltonian(eq: EquilibriumData, interface: int):
    """lambda_0(q, k) at one point q = (theta, zeta), exact Fourier evaluation of both faces."""

    def H(q, k):
        fm, fp = geo.interface_faces(eq, interface, q[0:1], q[1:2])
        norm = jnp.sqrt(k @ fm.inv[0] @ k)
        return ((fm.B[0] @ k) ** 2 + (fp.B[0] @ k) ** 2) / norm

    return H


def trace(eq: EquilibriumData, interface: int, q0, k0, t_end: float, nsteps: int):
    """RK4 integration of Hamilton's equations; returns (t, q (n+1, 2), k (n+1, 2), lambda_0)."""
    H = hamiltonian(eq, interface)
    dH = jax.grad(H, argnums=(0, 1))

    def rhs(y):
        dq, dk = dH(y[:2], y[2:])
        return jnp.concatenate([dk, -dq])

    h = t_end / nsteps

    def step(y, _):
        k1 = rhs(y)
        k2 = rhs(y + h / 2 * k1)
        k3 = rhs(y + h / 2 * k2)
        k4 = rhs(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y, y

    y0 = jnp.concatenate([jnp.asarray(q0, float), jnp.asarray(k0, float)])
    _, ys = jax.lax.scan(step, y0, None, length=nsteps)
    ys = jnp.concatenate([y0[None], ys])
    vals = jax.vmap(lambda y: H(y[:2], y[2:]))(ys)
    return jnp.linspace(0, t_end, nsteps + 1), ys[:, :2], ys[:, 2:], vals
