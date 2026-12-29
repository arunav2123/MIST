"""Energy density of a region at one radius, after the pointwise elimination of a_r, b_theta and b_zeta.

b = curl a in the gauge a_zeta = 0, with a_theta = alpha(r) and a_r = i beta(r) in exp[i(m theta + n zeta)]. With
N = diag(n), M = diag(m), c = M N^-1 and alpha_r = d alpha / dr,

    J b^r = i p,  p = -N alpha;      J b^theta = -N beta;      J b^zeta = alpha_r + M beta.

The tangential part of |b|^2 is written with the covariant components b_t, b_z as independent variables (Legendre
transform), so that the metric enters through the products of the radial equations of MIST, truncated to the
window in the same way: the convolution matrices S of schur / J and Jtt, Jtz, Jzz of J h^ab (real symmetric), and
i At, i Az of v^a = h^ab g_br (At, Az real antisymmetric). The integrand of 2W = sJ int (|b|^2 - mu a.b) J dr is

    sJ { p' S p + 2 b_t' (-N beta + At N alpha) + 2 b_z' (alpha_r + M beta + Az N alpha) - b' [J h] b }
    + 2 mu sJ alpha' N beta.

beta, b_t and b_z enter without radial derivatives. Stationarity in beta is the radial component of curl b = mu b,
b_t = c b_z + mu alpha; stationarity in b_z then gives b_z = D^-1 (alpha_r + R alpha), with

    D = Jzz + Jtz c + c Jtz + c Jtt c,        R = (c At + Az) N - mu (Jtz + c Jtt).

Both hold at every radial Gauss node, which leaves

    2W = int dr [alpha_r' Q11 alpha_r + 2 alpha_r' Q10 alpha + alpha' Q00 alpha],
    Q11 = sJ D^-1,   Q10 = sJ D^-1 R,   Q00 = sJ [N S N + mu (At N - N At) - mu^2 Jtt + R' D^-1 R].

sJ D is symmetric positive definite (D is negative definite for sJ = -1).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve

from mist import geometry as geo

from .fourier import Modes, project


def sym(a):
    return (a + a.T) / 2


def jacobian_range(eq, w, inner, outer, power, r):
    """min(J) max(J) over the angular grid at radius r: positive where the coordinates do not fold."""
    J = jax.lax.stop_gradient(geo.det3(geo.frame(eq, w, *geo.coefficients(inner, outer, power, r))))
    return jnp.min(J) * jnp.max(J)


class Metric(NamedTuple):
    """Convolution matrices (L, L), real, of a region at one radius, and the combinations D and R of them."""

    Jtt: jnp.ndarray  # J h^tt
    Jtz: jnp.ndarray  # J h^tz
    Jzz: jnp.ndarray  # J h^zz
    S: jnp.ndarray  # schur / J
    At: jnp.ndarray  # v^theta = i At
    Az: jnp.ndarray  # v^zeta = i Az
    D: jnp.ndarray
    R: jnp.ndarray
    sJ: jnp.ndarray  # sign(J)


def convolutions(eq, md: Modes, grid, w, inner, outer, power, r):
    """The Jacobian on the angular grid at radius r of the region between the interfaces ``inner`` and ``outer``, and
    the convolution matrices (6, L, L), complex, of J h^tt, J h^tz, J h^zz, schur / J, v^theta, v^zeta."""
    c, dc = geo.coefficients(inner, outer, power, r)
    f = geo.frame(eq, w, c, dc)
    J = geo.det3(f)
    g = jnp.einsum("pai,pbi->pab", f, f)
    h = geo.inv2(g[:, 1:, 1:])
    v = jnp.einsum("pab,pb->pa", h, g[:, 1:, 0])
    schur = g[:, 0, 0] - jnp.sum(v * g[:, 1:, 0], axis=1)
    return J, project(md, grid, jnp.stack([J * h[:, 0, 0], J * h[:, 0, 1], J * h[:, 1, 1], schur / J,
                                           v[:, 0], v[:, 1]]))


def symmetry_defect(P):
    """The largest part of the matrices of ``convolutions`` that stellarator symmetry requires to vanish
    (``node_matrices``)."""
    P0 = jax.lax.stop_gradient(P)
    size_h, size_s = jnp.max(jnp.abs(P0[:3])), jnp.max(jnp.abs(P0[3]))
    return jnp.maximum(jnp.maximum(jnp.max(jnp.abs(P0[:3].imag)) / size_h, jnp.max(jnp.abs(P0[3].imag)) / size_s),
                       jnp.max(jnp.abs(P0[4:].real)) / jnp.sqrt(size_h * size_s))


def metric(eq, md: Modes, grid, w, inner, outer, power, mu, r):
    """``Metric`` at radius r of the region between the interfaces ``inner`` and ``outer``; also the Jacobian on
    the angular grid and the complex convolution matrices (6, L, L) from which the real ones are taken."""
    J, P = convolutions(eq, md, grid, w, inner, outer, power, r)
    Jtt, Jtz, Jzz, S = P[0].real, P[1].real, P[2].real, P[3].real
    At, Az = P[4].imag, P[5].imag
    n, cc = md.n, md.m / md.n
    D = Jzz + Jtz * cc[None, :] + cc[:, None] * Jtz + cc[:, None] * Jtt * cc[None, :]
    Rm = (cc[:, None] * At + Az) * n[None, :] - mu * (Jtz + cc[:, None] * Jtt)
    return Metric(Jtt, Jtz, Jzz, S, At, Az, D, Rm, jnp.sign(jnp.mean(J))), J, P


def node_matrices(eq, md: Modes, grid, w, inner, outer, power, mu, r):
    """Q00, Q10, Q11 (L, L) at radius r of the region between the interfaces ``inner`` and ``outer``.

    Also sJ = sign(J); fold = min(J) max(J), positive where the coordinates do not fold; and defect, the largest
    part of a convolution matrix that stellarator symmetry requires to vanish and that is discarded: relative to
    the largest entry for J h^ab and for schur / J, and to sqrt(max |schur / J| max |J h^ab|) for v^a, which may
    vanish identically and grows as that scale towards the coordinate axis.
    """
    L = md.m.shape[0]
    k, J, P = metric(eq, md, grid, w, inner, outer, power, mu, r)
    n = md.n
    # Cholesky gives NaN if sJ D is not positive definite (folded coordinates): fold reports it.
    X = cho_solve(cho_factor(k.sJ * sym(k.D), lower=True), jnp.concatenate([k.R, jnp.eye(L)], axis=1))
    Q10, Q11 = X[:, :L], X[:, L:]
    Q00 = k.sJ * (n[:, None] * k.S * n[None, :] + mu * (k.At * n[None, :] - n[:, None] * k.At)
                  - mu**2 * k.Jtt) + k.R.T @ Q10
    J0 = jax.lax.stop_gradient(J)
    return Q00, Q10, Q11, k.sJ, jnp.min(J0) * jnp.max(J0), symmetry_defect(P)
