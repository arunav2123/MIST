"""Differentiable toroidal geometry of SPEC/SPECTRE regions and interface faces.

Angles: theta poloidal, zeta the cylindrical toroidal angle (one field period spans 2*pi/Nfp).
Fourier series use the SPEC convention f = sum c cos(m theta - n zeta) + s sin(m theta - n zeta).
Vectors are given in orthonormal cylindrical components (R, phi, Z).
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .io import EquilibriumData


def angle_grid(nfp: int, grid: int):
    """Uniform (theta, zeta) tensor grid on one field period, theta-major, flattened."""
    th, ze = np.meshgrid(
        2 * np.pi * np.arange(grid) / grid, 2 * np.pi * np.arange(grid) / (grid * nfp), indexing="ij"
    )
    return jnp.asarray(th.ravel()), jnp.asarray(ze.ravel())


def wave(eq: EquilibriumData, theta, zeta):
    """exp(i (m theta - n zeta)) on the supplied points, shape (npts, mn)."""
    m, n = jnp.asarray(eq.m_np), jnp.asarray(eq.n_np)
    return jnp.exp(1j * (jnp.asarray(theta)[:, None] * m - jnp.asarray(zeta)[:, None] * n))


def radial_power(eq: EquilibriumData, region: int) -> np.ndarray:
    """SPEC radial interpolation: r^m (r^2 for m=0) in the axis region, linear elsewhere."""
    m = eq.m_np
    return np.where(m == 0, 2, m) if region == 0 else np.ones_like(m)


def coefficients(inner, outer, power, r):
    """Interpolated harmonics c(r) and dc/dr between two interfaces, each (mn, 4)."""
    power = jnp.asarray(power)
    diff = outer - inner
    return inner + (r**power)[:, None] * diff, (power * r ** (power - 1))[:, None] * diff


def _series_columns(eq: EquilibriumData, c, orders):
    """Stack complex coefficient columns for R and Z with derivative multipliers.

    orders: list of (dtheta, dzeta) derivative orders; returns (mn, 2*len(orders)) for (R..., Z...).
    """
    im = 1j * jnp.asarray(eq.m_np)
    jn = -1j * jnp.asarray(eq.n_np)
    Rc = c[:, 0] - 1j * c[:, 1]
    Zc = c[:, 2] - 1j * c[:, 3]
    cols = []
    for coef in (Rc, Zc):
        for a, b in orders:
            cols.append(coef * im**a * jn**b)
    return jnp.stack(cols, axis=-1)


def frame(eq: EquilibriumData, w, c, dc):
    """Rows e_r, e_theta, e_zeta (npts, 3, 3) in cylindrical components."""
    orders = [(0, 0), (1, 0), (0, 1)]
    cols = jnp.concatenate(
        [_series_columns(eq, c, orders), (dc[:, 0] - 1j * dc[:, 1])[:, None], (dc[:, 2] - 1j * dc[:, 3])[:, None]],
        axis=-1,
    )
    v = jnp.real(w @ cols)
    R, Rt, Rz, _, Zt, Zz, Rr, Zr = (v[:, k] for k in range(8))
    zero = jnp.zeros_like(R)
    er = jnp.stack([Rr, zero, Zr], -1)
    et = jnp.stack([Rt, zero, Zt], -1)
    ez = jnp.stack([Rz, R, Zz], -1)
    return jnp.stack([er, et, ez], axis=1)


def det3(f):
    return (
        f[:, 0, 0] * (f[:, 1, 1] * f[:, 2, 2] - f[:, 1, 2] * f[:, 2, 1])
        - f[:, 0, 1] * (f[:, 1, 0] * f[:, 2, 2] - f[:, 1, 2] * f[:, 2, 0])
        + f[:, 0, 2] * (f[:, 1, 0] * f[:, 2, 1] - f[:, 1, 1] * f[:, 2, 0])
    )


def inv2(a):
    """Inverse of stacked symmetric 2x2 matrices."""
    det = a[:, 0, 0] * a[:, 1, 1] - a[:, 0, 1] * a[:, 1, 0]
    return jnp.stack(
        [jnp.stack([a[:, 1, 1], -a[:, 0, 1]], -1), jnp.stack([-a[:, 1, 0], a[:, 0, 0]], -1)], axis=1
    ) / det[:, None, None]


class Face(NamedTuple):
    """One-sided interface data on a set of angular points."""

    inv: jnp.ndarray  # (npts, 2, 2) inverse surface metric h^ab
    B: jnp.ndarray  # (npts, 2) contravariant B^theta, B^zeta
    cov: jnp.ndarray  # (npts, 2) covariant B_theta, B_zeta
    da: jnp.ndarray  # (npts,) |e_theta x e_zeta|
    J: jnp.ndarray  # (npts,) signed Jacobian
    grad: jnp.ndarray  # (npts,) n.(B.grad)B = II_ab B^a B^b  (= d_n B^2/2 in a Beltrami region)
    normal: jnp.ndarray  # (npts, 3) unit normal, positive toward the outer plasma
    B2: jnp.ndarray  # (npts,) |B|^2

    @property
    def metric(self):
        return inv2(self.inv)


def face_from_coefficients(eq: EquilibriumData, w, c, dc, bc_side) -> Face:
    """Face data from interpolated harmonics c, dc and the one-sided field harmonics (mn, 4)."""
    f = frame(eq, w, c, dc)
    a = f[:, 1:]
    metric = jnp.einsum("pai,pbi->pab", a, a)
    inv = inv2(metric)
    cov = jnp.stack(
        [jnp.real(w @ (bc_side[:, 0] - 1j * bc_side[:, 1])), jnp.real(w @ (bc_side[:, 2] - 1j * bc_side[:, 3]))],
        axis=-1,
    )
    B = jnp.einsum("pab,pb->pa", inv, cov)
    normal = jnp.cross(a[:, 0], a[:, 1])
    da = jnp.linalg.norm(normal, axis=1)
    J = det3(f)
    normal = normal / da[:, None] * jnp.sign(J)[:, None]
    # Second fundamental form from second derivatives of x(theta, zeta) in cylindrical components.
    v = jnp.real(w @ _series_columns(eq, c, [(2, 0), (1, 1), (0, 2)]))
    Rtt, Rtz, Rzz, Ztt, Ztz, Zzz = (v[:, k] for k in range(6))
    R, Rt, Rz = a[:, 1, 1], a[:, 0, 0], a[:, 1, 0]  # e_zeta = (R_zeta, R, Z_zeta)
    zero = jnp.zeros_like(R)
    xtt = jnp.stack([Rtt, zero, Ztt], -1)
    xtz = jnp.stack([Rtz, Rt, Ztz], -1)
    xzz = jnp.stack([Rzz - R, 2 * Rz, Zzz], -1)
    n_tt, n_tz, n_zz = (jnp.sum(normal * x, 1) for x in (xtt, xtz, xzz))
    grad = B[:, 0] ** 2 * n_tt + 2 * B[:, 0] * B[:, 1] * n_tz + B[:, 1] ** 2 * n_zz
    return Face(inv, B, cov, da, J, grad, normal, jnp.sum(B * cov, axis=1))


def face(eq: EquilibriumData, region: int, side: int, theta, zeta) -> Face:
    """Face data on the inner (side=0) or outer (side=1) boundary of ``region``.

    The covariant field (Btemn..Bzomn) is the one-sided limit stored by SPEC/SPECTRE.
    """
    w = wave(eq, theta, zeta)
    c, dc = coefficients(eq.rz[region], eq.rz[region + 1], radial_power(eq, region), float(side))
    return face_from_coefficients(eq, w, c, dc, eq.bc[region, side])


def interface_faces(eq: EquilibriumData, interface: int, theta, zeta):
    """(minus, plus) faces of internal interface ``interface`` (1-based, 1..regions-1)."""
    if not 1 <= interface < eq.regions:
        raise ValueError("internal interface index required")
    return face(eq, interface - 1, 1, theta, zeta), face(eq, interface, 0, theta, zeta)
