"""Short-wavelength interface symbol, exact planar slab, and Sturm-Liouville line solver (JAX).

Leading isolated-interface symbol (mu0 = 1), from the potential-field response exp(-|k||x|) on
either side of the interface:

    lambda_0(q, k) = [(B_-^a k_a)^2 + (B_+^a k_a)^2] / |k|,   |k|^2 = h^ab k_a k_b.

Valid for |k| large compared with geometry/field scales and 1/(distance to the neighbouring
interfaces). Two terms of degree zero in |k| are known in closed form and dominate where field
alignment cancels the leading term:

* the normal term D = [[n.(B.grad)B]], returned as ``normal_drive``, which carries the finite-pressure
  drive;
* the Beltrami-current term (``beltrami_term``): a region with curl B = mu B responds with curl b = mu b
  instead of a potential field, which adds  mu_+ (B_+.t)(B_+.khat) - mu_- (B_-.t)(B_-.khat),
  khat = k/|k|, t = n x khat (n from the minus to the plus side).

Geometric corrections of the same degree that multiply (B.k)^2/|k|^2 are not included.
"""
from __future__ import annotations

import jax.numpy as jnp

from . import geometry as geo
from .io import EquilibriumData


def principal_symbol(eq: EquilibriumData, interface: int, k, theta, zeta):
    """(tension, normal_drive, area) at the given points for covector k = (k_theta, k_zeta)."""
    k = jnp.asarray(k, dtype=float)
    fm, fp = geo.interface_faces(eq, interface, theta, zeta)
    norm = jnp.sqrt(jnp.einsum("i,pij,j->p", k, fm.inv, k))
    tension = ((fm.B @ k) ** 2 + (fp.B @ k) ** 2) / norm
    return tension, fp.grad - fm.grad, fm.da


def beltrami_term(eq: EquilibriumData, interface: int, k, theta, zeta):
    """Degree-zero Beltrami-current term of the symbol at the given points for covector k."""
    k = jnp.asarray(k, dtype=float)
    fm, fp = geo.interface_faces(eq, interface, theta, zeta)
    norm = jnp.sqrt(jnp.einsum("i,pij,j->p", k, fm.inv, k))
    khat = jnp.einsum("pij,j->pi", fm.inv, k) / norm[:, None]
    orient = jnp.sign(fm.J) * fm.da
    tau = lambda f: orient * (khat[:, 0] * f.B[:, 1] - khat[:, 1] * f.B[:, 0])  # n.(khat x B)
    return (eq.mu[interface] * tau(fp) * (fp.B @ k) - eq.mu[interface - 1] * tau(fm) * (fm.B @ k)) / norm


def symbol_on_grid(eq: EquilibriumData, k, grid: int = 48):
    """Symbol on every internal interface over one field period: arrays (interfaces, grid*grid)."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    out = [principal_symbol(eq, j, k, theta, zeta) for j in range(1, eq.regions)]
    return tuple(jnp.stack(x) for x in zip(*out))


def slab(k, B, thickness, drive):
    """Exact constant-field, mu=0 planar shell response with two fixed walls.

    B: (n+1, 2) tangential fields of the n+1 layers, thickness (n+1,), drive (n,) diagonal term.
    Layer of thickness d contributes (B.k)^2/|k| [[coth, -csch], [-csch, coth]](|k| d).
    """
    k = jnp.asarray(k, dtype=float)
    B = jnp.asarray(B, dtype=float)
    d = jnp.asarray(thickness, dtype=float)
    n = d.shape[0] - 1
    mag = jnp.linalg.norm(k)
    scale = (B @ k) ** 2 / mag
    t = jnp.exp(-mag * d)
    den = -jnp.expm1(-2 * mag * d)
    coth = (1 + t * t) / den
    csch = 2 * t / den
    diag = jnp.asarray(drive, dtype=float) + (scale * coth)[:-1] + (scale * coth)[1:]
    off = -(scale * csch)[1:-1]
    return jnp.diag(diag) + jnp.diag(off, 1) + jnp.diag(off, -1) if n > 1 else jnp.diag(diag)


def line(phi, P, Q, R):
    """-(P u')' - Q u = lambda R u, u = 0 at both ends, uniform grid.

    Returns (eigenvalues, eigenfunctions on the full grid normalized in the R-weighted L2 norm).
    """
    phi, P, Q, R = (jnp.asarray(a, dtype=float) for a in (phi, P, Q, R))
    dx = phi[1] - phi[0]
    face = (P[1:] + P[:-1]) / (2 * dx**2)
    mass = R[1:-1]
    diag = (face[1:] + face[:-1] - Q[1:-1]) / mass
    off = -face[1:-1] / jnp.sqrt(mass[:-1] * mass[1:])
    A = jnp.diag(diag) + jnp.diag(off, 1) + jnp.diag(off, -1)
    val, u = jnp.linalg.eigh(A)
    u = u / jnp.sqrt(mass[:, None] * dx)
    return val, jnp.pad(u, ((1, 1), (0, 0)))


def interchange_threshold(eq: EquilibriumData, interface: int, theta, zeta):
    """Local short-wavelength stability data of an interface (finite-pressure diagnostic).

    With the O(1) normal term, the local stiffness of a packet with covector k is
        lambda(q, k) ~ k.T k / |k| + D(q),   T = B_- B_-^T + B_+ B_+^T,   D = [[n.(B.grad)B]].
    Over directions of fixed |k| the tension is minimized at |k| sigma(q), sigma = smallest root of
    det(T - sigma h) = 0 (h = inverse surface metric), which is O(|B|^2 sin^2 of the angle between
    B_- and B_+). Where D < 0 the interface is locally unstable for |k| < k_c = -D / sigma, so the global
    spectrum is not bounded below by truncation-independent values until the window resolves k_c.
    D_min = min_q D(q) is a lower bound on the short-wavelength limit of the lowest eigenvalue; it is
    reached only where B_- and B_+ are parallel (see ``mist.ballooning`` for the limit itself).

    Returns (D, sigma, k_c, area) on the given points (k_c = 0 where D >= 0).
    """
    fm, fp = geo.interface_faces(eq, interface, theta, zeta)
    T = fm.B[:, :, None] * fm.B[:, None, :] + fp.B[:, :, None] * fp.B[:, None, :]
    sigma = smallest_generalized_root(T, fm.inv)
    D = fp.grad - fm.grad
    return D, sigma, jnp.where(D < 0, -D / sigma, 0.0), fm.da


def smallest_generalized_root(T, h):
    """Smaller root of det(T - s h) = 0 for stacked symmetric 2x2 T (psd) and h (pd)."""
    a = h[:, 0, 0] * h[:, 1, 1] - h[:, 0, 1] ** 2
    b = -(T[:, 0, 0] * h[:, 1, 1] + T[:, 1, 1] * h[:, 0, 0] - 2 * T[:, 0, 1] * h[:, 0, 1])
    c = T[:, 0, 0] * T[:, 1, 1] - T[:, 0, 1] ** 2
    disc = jnp.sqrt(jnp.maximum(b * b - 4 * a * c, 0.0))
    return 2 * c / (-b + disc)  # stable form of the smaller root
