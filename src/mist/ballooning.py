"""Interface ballooning equation along a field line (short-wavelength limit, finite pressure).

For eta = A(zeta) exp(i m alpha) on interface j, with alpha the field-line label of the minus side
(B_- . grad alpha = 0), A slowly varying along the line and m > 0, the local wavevector is k = m grad(alpha).

1. Normal field. A displaced interface stays a flux surface, b.n = div_s(eta B) = B.grad(eta) + s eta with
   s = div_s B = d_a(da B^a)/da the surface divergence of the one-sided field (the convergence of its flux
   tubes, s = B.grad ln|grad psi| for a local flux function psi). So b.n = i U exp(i m alpha) with

       U_- = -i (B_-^zeta A' + s_- A),       U_+ = m g A - i (B_+^zeta A' + s_+ A),       g = B_+ . grad(alpha).

   g measures the misalignment of the plus-side field with the minus-side lines (zero if the rotational
   transform is continuous); complex A lets the local wavevector rotate between the two field directions.

2. Response. Each side answers with a Beltrami field, curl b = mu b. With khat = k/|k|, t = n x khat (n from
   the minus to the plus side) and tau = B.t = n.(khat x B), the tangential field at the interface is
   b_k = -+i c b_n, b_t = -i (mu/|k|) b_n (upper sign: plus side), so the one-sided stiffness B.b / eta is

       minus:  c_- |U_-|^2 / |k|  -  mu_- tau_- U_- / |k|,        plus:  c_+ |U_+|^2 / |k|  +  mu_+ tau_+ U_+ / |k|.

   The first term is the potential-field (field-line bending) response. The second is the parallel-current
   (kink) term of the Beltrami field: it is of degree zero in |k|, like the normal term
   D = [[n.(B.grad)B]], so it does not become small at large m unless B.k does. c = coth(|k| d) when the
   neighbouring interface or wall, at normal distance d, is held fixed (``neighbours="fixed"``, the
   default; c -> 1 for |k| d >> 1); c = 1 for an isolated interface (``neighbours="far"``).

The energy and norm per unit label are

    E[A] = int dzeta w { [ c_- |B_-^z A' + s_- A|^2 + c_+ |m g A - i (B_+^z A' + s_+ A)|^2 ] / (m |grad alpha|)
                         + ( D + mu_+ tau_+ g / |grad alpha| ) |A|^2
                         + ( mu_+ tau_+ B_+^z - mu_- tau_- B_-^z ) Im(conj(A) A') / (m |grad alpha|) },
    N[A] = int dzeta w |A|^2,          w = da * d(theta)/d(alpha),

and lambda = min E/N. Bending costs fall as 1/m while misalignment costs grow as m, so at finite pressure
an O(1) negative D (bad curvature times a pressure jump) can win over a band of m: this is the MRxMHD
analogue of ballooning. ``beltrami=False`` drops the mu terms and ``divergence=False`` the s terms; both
False with ``neighbours="far"`` is the model of version 0.2.0, which overestimates the instability at
moderate m (it lets a constant A cost no bending energy).

It is a WKB model for a mode that lives on one interface: the motion of the neighbouring interfaces is
neglected, and the wavenumber is fixed at |k| = m |grad alpha|, without the contribution of A'. The latter
requires the fields on the two sides to be nearly parallel: its error grows with the angle between them and
does not decrease as m increases. Checked against the exact multi-region cylinder (tests/test_cylinder.py)
and, on NCSX, against the global operator with one interface displaced.

The field line is integrated with RK4 together with X = d(theta)/d(alpha) (dX/dzeta = d_theta(pitch) X),
which gives grad(alpha) = (1, -pitch)/X. Everything is differentiable with JAX.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import geometry as geo
from .eig import generalized_eigh
from .fieldline import pitch_from_face
from .io import EquilibriumData


class LineCoefficients(NamedTuple):
    zeta: jnp.ndarray  # nodes along the line (physical toroidal angle)
    theta: jnp.ndarray
    w: jnp.ndarray  # da * X
    grad_alpha: jnp.ndarray  # |grad alpha| (surface metric)
    misalign: jnp.ndarray  # g = B_+ . grad alpha
    bz_minus: jnp.ndarray  # B_-^zeta
    bz_plus: jnp.ndarray
    drive: jnp.ndarray  # D = [[n.(B.grad)B]]
    # Beltrami-current term and distances to the neighbours (defaults: none, isolated interface)
    tau_minus: jnp.ndarray | float = 0.0  # tau = n.(khat x B), khat = grad(alpha)/|grad alpha|
    tau_plus: jnp.ndarray | float = 0.0
    mu_minus: jnp.ndarray | float = 0.0  # Beltrami multiplier of the region on each side
    mu_plus: jnp.ndarray | float = 0.0
    gap_minus: jnp.ndarray | float = np.inf  # normal distance to the next interface inward (inf: axis region)
    gap_plus: jnp.ndarray | float = np.inf  # normal distance to the next interface or the wall outward
    div_minus: jnp.ndarray | float = 0.0  # s = div_s B = d_a(da B^a)/da of the one-sided field
    div_plus: jnp.ndarray | float = 0.0


def surface_divergence(eq: EquilibriumData, region: int, side: int, theta, zeta):
    """div_s B = d_a(da B^a)/da of the one-sided field on a face (equal to -d_n(B.n) there)."""

    def flux(t, z):
        f = geo.face(eq, region, side, t, z)
        return f.da * f.B[:, 0], f.da * f.B[:, 1], f.da

    one, zero = jnp.ones_like(theta), jnp.zeros_like(theta)
    (_, _, da), (dt, _, _) = jax.jvp(flux, (theta, zeta), (one, zero))  # every point depends on its own angles only
    _, (_, dz, _) = jax.jvp(flux, (theta, zeta), (zero, one))
    return (dt + dz) / da


def line_coefficients(eq: EquilibriumData, interface: int, theta0: float, zeta0: float, periods: float,
                      points_per_period: int = 64) -> LineCoefficients:
    """Trace the minus-side field line through (theta0, zeta0) over +-periods/2 field periods."""
    pitch = pitch_from_face(eq, interface - 1, 1)
    period = 2 * np.pi / eq.nfp
    n = int(round(periods * points_per_period))
    h = periods * period / n
    half = n // 2

    def rhs(y, z):
        th, X = y[0:1], y[1]
        p, dp = jax.jvp(lambda t: pitch(t, jnp.full_like(t, z)), (th,), (jnp.ones_like(th),))
        return jnp.stack([p[0], dp[0] * X])

    def rk4(sign):
        def step(carry, _):
            y, z = carry
            s = sign * h
            k1 = rhs(y, z)
            k2 = rhs(y + s / 2 * k1, z + s / 2)
            k3 = rhs(y + s / 2 * k2, z + s / 2)
            k4 = rhs(y + s * k3, z + s)
            y = y + s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return (y, z + s), y

        return step

    y0 = jnp.array([theta0, 1.0])
    _, fwd = jax.lax.scan(rk4(1.0), (y0, zeta0), None, length=n - half)
    _, bwd = jax.lax.scan(rk4(-1.0), (y0, zeta0), None, length=half)
    ys = jnp.concatenate([bwd[::-1], y0[None], fwd])
    zeta = zeta0 + h * (jnp.arange(n + 1) - half)
    theta, X = ys[:, 0], ys[:, 1]
    fm, fp = geo.interface_faces(eq, interface, jnp.mod(theta, 2 * np.pi), zeta)
    p = fm.B[:, 0] / fm.B[:, 1]
    ga = jnp.stack([jnp.ones_like(p), -p], -1) / X[:, None]
    grad_alpha = jnp.sqrt(jnp.einsum("pa,pab,pb->p", ga, fm.inv, ga))
    misalign = jnp.sum(fp.B * ga, axis=1)
    khat = jnp.einsum("pab,pb->pa", fm.inv, ga) / grad_alpha[:, None]  # contravariant unit wavevector
    orient = jnp.sign(fm.J) * fm.da  # n = sign(J) e_theta x e_zeta / da points from the minus to the plus side
    tau = lambda f: orient * (khat[:, 0] * f.B[:, 1] - khat[:, 1] * f.B[:, 0])
    # e_r of a non-axis region joins the two interfaces at fixed angles, so |J|/da is the normal distance
    gap_minus = jnp.abs(fm.J) / fm.da if interface > 1 else jnp.full_like(zeta, np.inf)
    gap_plus = jnp.abs(fp.J) / fp.da
    return LineCoefficients(zeta, theta, fm.da * X, grad_alpha, misalign, fm.B[:, 1], fp.B[:, 1],
                            fp.grad - fm.grad, tau(fm), tau(fp), eq.mu[interface - 1], eq.mu[interface],
                            gap_minus, gap_plus, surface_divergence(eq, interface - 1, 1, theta, zeta),
                            surface_divergence(eq, interface, 0, theta, zeta))


def _midpoint(a):
    return (a[1:] + a[:-1]) / 2


def _coth_gap(x, gap):
    """coth(x * gap), equal to 1 where gap is infinite (safe under autodiff)."""
    finite = jnp.isfinite(gap)
    return jnp.where(finite, 1.0 / jnp.tanh(x * jnp.where(finite, gap, 1.0)), 1.0)


def line_bands(c: LineCoefficients, m: float, beltrami: bool = True, neighbours: str = "fixed",
               divergence: bool = True, mass: str = "area"):
    """Bands of the Hermitian tridiagonal stiffness and the lumped mass on all nodes of the line, for m > 0.

    Returns (diag, upper, mass): K[i, i] = diag[i], K[i, i + 1] = upper[i] = conj(K[i + 1, i]).
    beltrami: include the mu (parallel current) terms. divergence: include s = div_s B in the normal field.
    neighbours: "fixed" (neighbouring interfaces and wall held fixed at their normal distance: factor
    coth(|k| d) on each side) or "far" (isolated interface).
    mass: "area" (N = int w |A|^2: the eigenvalue is the stiffness per unit area, comparable to the global
    operator) or "inertia" (N = int w (c_- + c_+) |A|^2 / (m |grad alpha|): kinetic energy of incompressible
    fluid of unit density on both sides, so the eigenvalue is omega^2 with mu0 = rho = 1).
    """
    if neighbours not in ("far", "fixed"):
        raise ValueError('neighbours must be "far" or "fixed"')
    if mass not in ("area", "inertia"):
        raise ValueError('mass must be "area" or "inertia"')
    h = c.zeta[1] - c.zeta[0]
    full = lambda a: _midpoint(jnp.broadcast_to(jnp.asarray(a, dtype=float), c.zeta.shape))
    w, g, gam = _midpoint(c.w), _midpoint(c.grad_alpha), _midpoint(c.misalign)
    bm, bp, D = _midpoint(c.bz_minus), _midpoint(c.bz_plus), _midpoint(c.drive)
    cm = cp = jnp.ones_like(w)
    if neighbours == "fixed":
        cm, cp = _coth_gap(m * g, full(c.gap_minus)), _coth_gap(m * g, full(c.gap_plus))
    W = w / (m * g)
    P = W * (cm * bm**2 + cp * bp**2)  # |A'|^2
    Q = w * (cp * m * gam**2 / g + D)  # |A|^2
    C = w * cp * 2 * gam * bp / g  # Im(conj(A) A')
    S = jnp.zeros_like(w)  # Re(conj(A) A')
    if divergence:
        sm, sp = full(c.div_minus), full(c.div_plus)
        Q = Q + W * (cm * sm**2 + cp * sp**2)
        S = 2 * W * (cm * bm * sm + cp * bp * sp)
    if beltrami:
        tm, tp = full(c.tau_minus), full(c.tau_plus)
        Q = Q + w * c.mu_plus * tp * gam / g
        C = C + w * (c.mu_plus * tp * bp - c.mu_minus * tm * bm) / (m * g)
    d = jnp.array([-1.0, 1.0]) / h
    s = jnp.array([0.5, 0.5])
    anti = (jnp.outer(s, d) - jnp.outer(d, s)) / 2j
    sym = (jnp.outer(s, d) + jnp.outer(d, s)) / 2
    cell = h * (P[:, None, None] * jnp.outer(d, d) + Q[:, None, None] * jnp.outer(s, s) + C[:, None, None] * anti
                + S[:, None, None] * sym)
    ncell = cell.shape[0]
    idx = jnp.arange(ncell)
    diag = jnp.zeros(ncell + 1).at[idx].add(jnp.real(cell[:, 0, 0])).at[idx + 1].add(jnp.real(cell[:, 1, 1]))
    wm = w if mass == "area" else W * (cm + cp)
    lumped = jnp.zeros(ncell + 1).at[idx].add(h * wm / 2).at[idx + 1].add(h * wm / 2)
    return diag, cell[:, 0, 1], lumped


def line_operator(c: LineCoefficients, m: float, beltrami: bool = True, neighbours: str = "fixed",
                  divergence: bool = True, mass: str = "area"):
    """Hermitian stiffness K and lumped mass N on interior nodes (A = 0 at both ends), for m > 0.

    Dense form of ``line_bands`` (same arguments).
    """
    diag, upper, lumped = line_bands(c, m, beltrami, neighbours, divergence, mass)
    K = jnp.diag(diag[1:-1]).astype(complex) + jnp.diag(upper[1:-1], 1) + jnp.diag(jnp.conj(upper[1:-1]), -1)
    return K, jnp.diag(lumped[1:-1]).astype(complex)


class BallooningResult(NamedTuple):
    values: jnp.ndarray  # lowest eigenvalues (mass="area": stiffness per unit area, comparable to the global H)
    envelope: jnp.ndarray  # lowest envelope A on the full node set
    coefficients: LineCoefficients


def solve(eq: EquilibriumData, interface: int, m: float, theta0: float = 0.0, zeta0: float = 0.0,
          periods: float = 30.0, points_per_period: int = 64, coefficients: LineCoefficients | None = None,
          nvals: int = 4, beltrami: bool = True, neighbours: str = "fixed",
          divergence: bool = True, mass: str = "area") -> BallooningResult:
    """Lowest eigenvalues of the interface ballooning equation for carrier m > 0 on one field line.

    mass="area": stiffness per unit area (default); mass="inertia": omega^2 (see ``line_bands``)."""
    c = coefficients if coefficients is not None else line_coefficients(eq, interface, theta0, zeta0, periods,
                                                                        points_per_period)
    K, N = line_operator(c, m, beltrami, neighbours, divergence, mass)
    val, vec = generalized_eigh(K, N)
    return BallooningResult(val[:nvals], jnp.pad(vec[:, 0], (1, 1)), c)


def m_scan(eq: EquilibriumData, interface: int, ms, theta0: float = 0.0, zeta0: float = 0.0, periods: float = 30.0,
           points_per_period: int = 64, beltrami: bool = True, neighbours: str = "fixed", divergence: bool = True):
    """Lowest eigenvalue for each carrier m on one field line (coefficients traced once)."""
    c = line_coefficients(eq, interface, theta0, zeta0, periods, points_per_period)
    f = jax.jit(lambda m: generalized_eigh(*line_operator(c, m, beltrami, neighbours, divergence))[0][0])
    return np.array([float(f(float(m))) for m in ms]), c
