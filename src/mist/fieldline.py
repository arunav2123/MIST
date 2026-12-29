"""Field-line labels on one side of an interface (JAX, differentiable).

The label alpha(theta, zeta) is the launch angle theta_0 of the one-sided field line through
(theta, zeta), with dtheta/dzeta = B^theta/B^zeta on the surface. Lines are launched at zeta_0 on
a uniform theta_0 grid, integrated with classical RK4 over ``periods`` field periods, and the
monotone return map is inverted by periodic linear interpolation. It is a straight-field-line
label, not a Boozer transformation, and requires B^zeta of one sign.
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import geometry as geo
from .io import EquilibriumData


def pitch_from_face(eq: EquilibriumData, region: int, side: int) -> Callable:
    """Exact B^theta/B^zeta from the Fourier data of one face, at arbitrary points."""

    def pitch(theta, zeta):
        f = geo.face(eq, region, side, theta, zeta)
        return f.B[:, 0] / f.B[:, 1]

    return pitch


def pitch_from_grid(B, grid: int, nfp: int) -> Callable:
    """Trigonometric interpolant of B^theta/B^zeta sampled on the uniform (theta, zeta) grid."""
    B = jnp.asarray(B)
    F = jnp.fft.fft2((B[:, 0] / B[:, 1]).reshape(grid, grid)) / grid**2
    p = jnp.asarray(np.fft.fftfreq(grid, 1 / grid))

    def pitch(theta, zeta):
        et = jnp.exp(1j * theta[:, None] * p)  # (npts, grid)
        ez = jnp.exp(1j * nfp * zeta[:, None] * p)
        return jnp.real(jnp.einsum("ip,pq,iq->i", et, F, ez))

    return pitch


def trace_labels(pitch: Callable, grid: int, nfp: int, z_origin: int, periods: int = 1, substeps: int = 4,
                 zeta_shift=0.0):
    """Labels alpha on the (theta, zeta) grid extended over ``periods`` field periods.

    zeta grid: z_k = (k/grid - periods//2) * 2pi/nfp, k = 0..grid*periods-1; lines start at
    z[z_origin] (+ zeta_shift in the physical chart). Returns (alpha (grid, grid*periods), ordered).
    ``ordered`` is False if the field-line map lost monotonicity (alpha is then invalid).
    """
    theta0 = jnp.arange(grid) * 2 * np.pi / grid
    period = 2 * np.pi / nfp
    nz = grid * periods
    z = (jnp.arange(nz) / grid - periods // 2) * period
    h = period / grid / substeps

    def rhs(th, zz):
        return pitch(jnp.mod(th, 2 * np.pi), jnp.full_like(th, zz + zeta_shift))

    def rk4(th, zz, step):
        k1 = rhs(th, zz)
        k2 = rhs(th + step / 2 * k1, zz + step / 2)
        k3 = rhs(th + step / 2 * k2, zz + step / 2)
        k4 = rhs(th + step * k3, zz + step)
        return th + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def interval(sign):
        def body(carry, _):
            th, zz = carry
            for _ in range(substeps):
                th = rk4(th, zz, sign * h)
                zz = zz + sign * h
            return (th, zz), th

        return body

    z0 = z[z_origin]
    _, fwd = jax.lax.scan(interval(1.0), (theta0, z0), None, length=nz - 1 - z_origin)
    _, bwd = jax.lax.scan(interval(-1.0), (theta0, z0), None, length=z_origin)
    traj = jnp.concatenate([bwd[::-1], theta0[None], fwd])  # (nz, grid)

    def invert(col):
        lifted = jnp.concatenate([col, col[:1] + 2 * np.pi])
        target = lifted[0] + jnp.mod(theta0 - lifted[0], 2 * np.pi)
        return jnp.interp(target, lifted, jnp.concatenate([theta0, jnp.array([2 * np.pi])])), jnp.min(
            jnp.diff(lifted)
        )

    alpha, gaps = jax.vmap(invert)(traj)
    return alpha.T, jnp.min(gaps) > 0
