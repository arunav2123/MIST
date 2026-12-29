"""Local Hessian blocks of one region: face maps, the Schur complement of the region energy, the closure, and the
kinetic blocks.

Face of a region at radius r, with the one-sided equilibrium field: Ct, Cz are the convolution matrices of
sign(J) da B^theta and sign(J) da B^zeta. On a displaced face the tangential vector potential is that of the ideal
displacement, a = eta n x B: a_theta = -Cz eta, a_zeta = Ct eta. The gauge a_zeta = 0 of ``node`` is reached with
the gauge function chi = -(i N)^-1 Ct eta, which fixes a_theta on the face:

    alpha = T eta,   T = -N^-1 (M Ct + N Cz).

Under this change of gauge the term -mu a.b of the energy changes by the surface terms mu sJ <chi J b^r>, outer
face minus inner face, whose quadratic form in eta is that of the gauge matrix G = -sym(Ct T). With S the Schur
complement of the region energy on (alpha_inner, alpha_outer),

    Hloc[0, 0] = sym(T0' S00 T0 - mu sJ G0),   Hloc[0, 1] = T0' S01 T1,   Hloc[1, 1] = sym(T1' S11 T1 + mu sJ G1),

and Hloc[f, e] is +B.b da on the inner face (f = 0) and -B.b da on the outer face (f = 1) per unit eta of face e,
as in MIST. The gauge term is of first order in mu: without it the blocks of the reference cases are off by 2e-3
to 0.36 of their norm for |mu| between 0.1 and 0.8.

Axis region: a Zernike element on 0 <= r <= axis_radius, followed for axis_radius < 1 by annular elements with
uniform boundaries; or a conducting core of radius axis_radius (alpha = 0 there, the closure of MIST) and annular
elements with boundaries in geometric progression.

Kinetic blocks (``Resolution.mass_norm = "kinetic"``). A plasma region is filled with incompressible fluid of
density 1. For a normal displacement eta of its faces the displacement xi of least kinetic energy is the potential
flow xi = grad phi, laplace phi = 0, n.xi = eta: curl-free and divergence-free with a given normal flux, which is the
stationary field of the region energy at mu = 0. n = sJ e_theta x e_zeta / da points to increasing r on both faces,
so J xi^r = sJ da eta there, and with J xi^r = -i N alpha of ``node``

    alpha = i sJ Tk eta,   Tk = N^-1 A,   A the area matrix (convolution matrix of da) of the face.

The Schur complement S0 of the region energy at mu = 0 is real symmetric and acts on i times a real vector as on
the real vector; the sign sJ is common to the two faces. So, with the integrals over the angles as means, as in
the area matrix,

    int |xi|^2 dV = eta' Kloc eta,   Kloc[f, e] = Tk_f' S0[f, e] Tk_e      (``kinetic_blocks``; no gauge term).

A conducting core (axis = "cut") is impermeable to the fluid, as a fixed boundary is.

Measured. Exact cylinder (modified Bessel functions), the elements alone: annulus 0.6 < r < 1.1 with |m| <= 12,
7.9e-16 of the block of a harmonic at (elements, order) = (4, 12) and 1.4e-8 at the default (2, 6); axis region
r < 0.9 with |m| <= 40, 7.0e-8, 5.7e-12 and at most 4.6e-14 with 2, 3 and 4 to 12 functions. The assembled matrix
on a torus of major radius R0 against the cylinder: at most 2.0e-4, 2.0e-6, 2.0e-8 of the block of a harmonic at
R0 = 1e2, 1e3, 1e4 (toroidicity), the eigenvalues omega^2 at most 8.1e-8 at 1e4. Rigid shift of all interfaces of a
free-boundary equilibrium, xi = x + i y in the sector n0 = 1, for which v' M v is twice the plasma volume over
(2 pi)^2: 9.3e-15 on a circular torus of aspect ratio 3, 8.5e-9 on the tokamak reference case with |m| <= 10 and
3.3e-5 on W7-X with |m| <= 7, |j| <= 4, where finer elements change no digit (the harmonics of eta outside the
window).
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from mist import geometry as geo

from . import radial
from .element import chain, condense, condense_blocks, stiffness
from .fourier import Modes, project
from .node import jacobian_range, node_matrices, sym

ELEMENT_MATRICES = 6  # matrices of the size of the element matrix that one element takes while it is condensed


def element_batch(res, L: int, nb: int, count: int):
    """How ``count`` elements with nb functions per harmonic, on L harmonics, are taken within the memory
    ``res.element_memory`` (GiB), by the estimate of ``ELEMENT_MATRICES`` matrices (nb L, nb L) an element: None,
    all at once; k >= 1, k at a time; 0, one at a time, summed node after node and condensed by blocks, where not
    even one fits."""
    if math.isinf(res.element_memory):
        return None
    fit = int(res.element_memory * 2**30 // (ELEMENT_MATRICES * 8 * (nb * L) ** 2))
    return None if fit >= count else fit


def face_matrices(eq, md: Modes, grid, w, inner, outer, power, bc_side, r):
    """Convolution matrices (4, L, L), real, of sign(J) da B^theta, sign(J) da B^zeta, n.(B.grad)B da and da on a
    face; and the discarded imaginary part relative to their size. Not defined at r = 0 of the axis region (da = 0)."""
    c, dc = geo.coefficients(inner, outer, power, r)
    F = geo.face_from_coefficients(eq, w, c, dc, bc_side)
    s = jnp.sign(F.J)
    P = project(md, grid, jnp.stack([s * F.da * F.B[:, 0], s * F.da * F.B[:, 1], F.da * F.grad, F.da]))
    P0 = jax.lax.stop_gradient(P)
    return P.real, jnp.max(jnp.abs(P0.imag)) / jnp.max(jnp.abs(P0))


def face_maps(eq, md: Modes, grid, w, inner, outer, power, bc_side, r):
    """T (eta -> alpha), the gauge matrix G, curv (n.(B.grad)B da) and area (da) of a face, all (L, L) real;
    and the discarded imaginary part of the four convolution matrices relative to their size.

    Not defined at r = 0 of the axis region (da = 0).
    """
    (Ct, Cz, curv, area), defect = face_matrices(eq, md, grid, w, inner, outer, power, bc_side, r)
    T = -((md.m / md.n)[:, None] * Ct + Cz)
    return T, -sym(Ct @ T), curv, area, defect


def axis_edges(res) -> np.ndarray:
    """Boundaries (axis_elements + 1,) of the annular elements of the axis region, from axis_radius to 1: uniform
    outside the Zernike element, in geometric progression outside a conducting core."""
    return (np.linspace if res.axis == "zernike" else np.geomspace)(res.axis_radius, 1, res.axis_elements + 1)


def tables(res, nfp: int):
    """Constants of the compiled program, (disc, tab). tab = (x, wx, phi, dphi): Gauss rule on [-1, 1] and the
    annular basis at its points. disc = (rho, wq, A, dA): rule and basis of the Zernike element on its unit
    interval (None if res.axis == "cut")."""
    x, wx = radial.gauss(res.quad or res.order)
    disc = None
    if res.axis == "zernike":
        m = res.labels(nfp)[:, 0]
        rho, wq = radial.axis_rule(res.zernike_order, int(np.abs(m).max()), res.axis_quad)
        disc = (rho, wq, *radial.zernike(m, res.zernike_order, rho))
    return disc, (x, wx, *radial.lobatto(res.order, x))


def element_matrices(eq, md: Modes, grid, w, tab, edges, inner, outer, power, mu):
    """Matrices (E, nb L, nb L) of the annular elements between consecutive edges (E + 1,) before condensation,
    nb = order + 1, the two vertex functions first. Also sJ, and the fold indicator and the symmetry defect over
    the Gauss nodes."""
    x, wx, phi, dphi = tab
    a, h = edges[:-1], edges[1:] - edges[:-1]
    r = a[:, None] + h[:, None] * jnp.asarray((x + 1) / 2)  # (E, q)
    node = lambda rr: node_matrices(eq, md, grid, w, inner, outer, power, mu, rr)
    Q00, Q10, Q11, sJ, fold, defect = jax.vmap(jax.vmap(node))(r)
    A = jnp.asarray(phi)
    element = lambda q00, q10, q11, he: stiffness(q00, q10, q11, A, jnp.asarray(dphi) * (2 / he),
                                                  jnp.asarray(wx) * (he / 2))
    return jax.vmap(element)(Q00, Q10, Q11, h), sJ[0, 0], jnp.min(fold), jnp.max(defect)


def disc_matrix(eq, md: Modes, grid, w, disc, r0, inner, outer, power, mu):
    """Matrix ((N + 1) L, (N + 1) L) of the Zernike element on 0 <= r <= r0 before condensation, the boundary
    function last. Also sJ, and the fold indicator and the symmetry defect over its nodes."""
    rho, wq, A, dA = disc
    node = lambda r: node_matrices(eq, md, grid, w, inner, outer, power, mu, r)
    Q00, Q10, Q11, sJ, fold, defect = jax.vmap(node)(jnp.asarray(r0 * rho))
    K = stiffness(Q00, Q10, Q11, jnp.asarray(A), jnp.asarray(dA / r0), jnp.asarray(r0 * wq))
    return K, sJ[0], jnp.min(fold), jnp.max(defect)


def element_sum(eq, md, grid, w, inner, outer, power, mu, r, A, dA, wq, by_blocks: bool):
    """Element matrix summed one radial node after the other: that of ``element.stiffness`` (nb L, nb L) or, by
    blocks, its upper blocks (L, L) for the pairs i <= j of np.triu_indices(nb), each an array of its own
    (``element.condense_blocks``). The memory does not depend on the number of nodes.

    r, wq (nq,); A, dA (nq, nb) or, per harmonic, (nq, L, nb). Also sJ at the first node, and the fold indicator
    and the symmetry defect over the nodes (the ends of the element are not nodes).
    """
    L, nb = md.m.shape[0], A.shape[-1]
    pairs = list(zip(*np.triu_indices(nb)))

    def add(K, node):
        r, A, dA, wq = node
        Q00, Q10, Q11, sJ, fold, defect = node_matrices(eq, md, grid, w, inner, outer, power, mu, r)
        if by_blocks:  # block (i, j): function i of the row harmonic with function j of the column harmonic
            f, g = jnp.atleast_2d(A).T[:, :, None], jnp.atleast_2d(dA).T[:, :, None]  # (nb, 1 or L, 1)
            K = tuple(k + wq * (f[i] * f[j].T * Q00 + g[i] * g[j].T * Q11 + g[i] * f[j].T * Q10 + f[i] * g[j].T * Q10.T)
                      for k, (i, j) in zip(K, pairs))
        else:
            K = K + stiffness(Q00[None], Q10[None], Q11[None], A[..., None, :], dA[..., None, :], wq[None])
        return K, (sJ, fold, defect)

    zero = tuple(jnp.zeros((L, L)) for _ in pairs) if by_blocks else jnp.zeros((nb * L, nb * L))
    K, (sJ, fold, defect) = jax.lax.scan(add, zero, (r, A, dA, wq))
    return K, sJ[0], jnp.min(fold), jnp.max(defect)


def interval_schur(eq, md: Modes, grid, w, tab, edges, inner, outer, power, mu, batch=None):
    """Schur complement S (2L, 2L) of the region energy on alpha at edges[0] and edges[-1].

    One annular element between consecutive edges (E + 1,); tab as in ``tables``. Also sJ, the fold indicator
    over the Gauss nodes and the two ends of the interval, and the symmetry defect over the nodes.

    batch (``element_batch``): None, the elements all at once; k >= 1, k at a time; 0, one after the other, each
    summed node after node and condensed by blocks. The same S to rounding, from less memory.
    """
    L = md.m.shape[0]
    ends = jax.vmap(lambda rr: jacobian_range(eq, w, inner, outer, power, rr))(jnp.stack([edges[0], edges[-1]]))
    if batch is None:
        K, sJ, fold, defect = element_matrices(eq, md, grid, w, tab, edges, inner, outer, power, mu)
        S = jax.vmap(lambda k: condense(k, 2 * L, True))(K)
    else:
        x, wx, phi, dphi = (jnp.asarray(t) for t in tab)

        def one(ends_of_element):
            a, b = ends_of_element
            if batch:
                K, *rest = element_matrices(eq, md, grid, w, tab, jnp.stack([a, b]), inner, outer, power, mu)
                return (condense(K[0], 2 * L, True), *rest)
            h = b - a
            K, *rest = element_sum(eq, md, grid, w, inner, outer, power, mu, a + h * (x + 1) / 2, phi,
                                   dphi * (2 / h), wx * (h / 2), True)
            return (condense_blocks(K, phi.shape[1], (0, 1)), *rest)

        S, sJ, fold, defect = jax.lax.map(one, (edges[:-1], edges[1:]), batch_size=batch or 1)
        sJ, fold, defect = sJ[0], jnp.min(fold), jnp.max(defect)
    return chain(S), sJ, jnp.minimum(fold, jnp.min(ends)), defect


def disc_schur(eq, md: Modes, grid, w, disc, r0, inner, outer, power, mu, by_blocks: bool = False):
    """Schur complement (L, L) of the Zernike element on 0 <= r <= r0 on alpha(r0), with sJ, the fold indicator and
    the symmetry defect over its nodes. by_blocks: the element summed node after node and condensed by blocks
    (``element_sum``), the same matrix to rounding from about a fifth of the memory."""
    L = md.m.shape[0]
    if not by_blocks:
        K, sJ, fold, defect = disc_matrix(eq, md, grid, w, disc, r0, inner, outer, power, mu)
        return condense(K, L, False), sJ, fold, defect
    rho, wq, A, dA = disc
    N = A.shape[-1] - 1
    K, sJ, fold, defect = element_sum(eq, md, grid, w, inner, outer, power, mu, jnp.asarray(r0 * rho),
                                      jnp.asarray(np.moveaxis(A, 1, 0)), jnp.asarray(np.moveaxis(dA, 1, 0) / r0),
                                      jnp.asarray(r0 * wq), True)
    return condense_blocks(K, N + 1, (N,)), sJ, fold, defect


def close(eq, md: Modes, grid, w, S, sJ, inner, outer, power, mu, bc, axis: bool = False):
    """Blocks of a region from the Schur complement of its energy: S (2L, 2L) on alpha at r = 0 and r = 1, or
    in the axis region (L, L) on alpha at r = 1, where only the outer face moves.

    Returns Hloc (2, 2, L, L) [face, eta], Cloc (2, L, L) = (curv_inner, -curv_outer), Mloc (L, L) = area of
    the outer face, and the symmetry defect of the faces.
    """
    L = md.m.shape[0]
    Z = jnp.zeros((L, L))
    T1, G1, c1, a1, d1 = face_maps(eq, md, grid, w, inner, outer, power, bc[1], 1.0)
    H11 = sym(T1.T @ (S if axis else S[L:, L:]) @ T1 + mu * sJ * G1)
    if axis:
        return jnp.stack([jnp.stack([Z, Z]), jnp.stack([Z, H11])]), jnp.stack([Z, -c1]), a1, d1
    T0, G0, c0, _, d0 = face_maps(eq, md, grid, w, inner, outer, power, bc[0], 0.0)
    H01 = T0.T @ S[:L, L:] @ T1
    Hloc = jnp.stack([jnp.stack([sym(T0.T @ S[:L, :L] @ T0 - mu * sJ * G0), H01]), jnp.stack([H01.T, H11])])
    return Hloc, jnp.stack([c0, -c1]), a1, jnp.maximum(d0, d1)


def kinetic_blocks(n, S0, area_in, area_out):
    """Kinetic blocks Kloc (2, 2, L, L) [face, eta] of a plasma region: eta' Kloc eta = int |xi|^2 dV of the
    potential flow that the normal displacements eta of its two faces drive.

    n (L,): toroidal mode numbers. S0 (2L, 2L): Schur complement of the region energy at mu = 0 on alpha at the
    two faces. area_in, area_out (L, L): area matrices of the faces (``face_maps``; Mloc of ``close`` of the
    region inside and of this one). Axis region: S0 holds its outer block alone and area_in is zero.
    """
    L = n.shape[0]
    Tk = jnp.stack([area_in, area_out]) / n[:, None]
    return jnp.einsum("fji,fjek,ekl->feil", Tk, S0.reshape(2, L, 2, L), Tk)


def schur_pair(schur, mu):
    """S, S0, sJ, fold, defect of ``schur(mu) -> (S, sJ, fold, defect)``: the Schur complement at mu and, as S0,
    at mu = 0, in one map over the two values. What does not depend on mu (the metric of the nodes and its
    Cholesky factor) is computed once. Measured against two calls: 0.75 to 0.87 of the time of the assembly with
    21 to 261 harmonics."""
    S, sJ, fold, defect = jax.vmap(schur)(jnp.stack([mu, jnp.zeros_like(mu)]))
    return S[0], S[1], sJ[0], fold[0], defect[0]


def annulus_blocks(eq, md: Modes, grid, w, tab, E: int, inner, outer, mu, bc, r_end, kinetic: bool = False,
                   batch=None):
    """Blocks of an annular region with E uniform elements on [0, r_end] and alpha(r_end) on its outer end.

    Returns Hloc, Cloc, Mloc of ``close``, sJ, the fold indicator and the symmetry defect. The faces are at
    r = 0 and r = 1; with r_end < 1 (conducting wall inside the vacuum region) only Hloc[0, 0] has a meaning.
    kinetic: also S0 (2L, 2L), the Schur complement of the same elements at mu = 0 (``kinetic_blocks``).
    batch: how the elements are taken (``interval_schur``).
    """
    power = geo.radial_power(eq, 1)
    edges = r_end * jnp.asarray(np.linspace(0, 1, E + 1))
    schur = lambda mu: interval_schur(eq, md, grid, w, tab, edges, inner, outer, power, mu, batch)
    if kinetic:
        S, S0, sJ, fold, defect = schur_pair(schur, mu)
    else:
        S, sJ, fold, defect = schur(mu)
    Hloc, Cloc, Mloc, d = close(eq, md, grid, w, S, sJ, inner, outer, power, mu, bc)
    out = Hloc, Cloc, Mloc, sJ, fold, jnp.maximum(defect, d)
    return (*out, S0) if kinetic else out


def axis_schur(eq, md: Modes, grid, w, tabs, res, inner, outer, power, mu):
    """Schur complement S (L, L) of the energy of the axis region on alpha at r = 1, with sJ, the fold indicator
    and the symmetry defect of ``interval_schur``.

    tabs = (disc, tab) of ``tables``: the Zernike element on 0 <= r <= res.axis_radius and the
    res.axis_elements annular elements between res.axis_radius and 1 (``axis_edges``). The elements are taken
    within ``res.element_memory`` (``element_batch``).
    """
    disc, tab = tabs
    L = md.m.shape[0]
    if res.axis_elements:
        edges = jnp.asarray(axis_edges(res))
        B, sJ, fold, defect = interval_schur(eq, md, grid, w, tab, edges, inner, outer, power, mu,
                                             element_batch(res, L, res.order + 1, res.axis_elements))
    if res.axis == "zernike":
        S, sJ, fold_d, defect_d = disc_schur(eq, md, grid, w, disc, res.axis_radius, inner, outer, power, mu,
                                             element_batch(res, L, res.zernike_order + 1, 1) == 0)
        if res.axis_elements:  # alpha at axis_radius is shared by the disc and the first annular element
            S = sym(B[L:, L:] - B[L:, :L] @ jnp.linalg.solve(S + B[:L, :L], B[:L, L:]))
            fold, defect = jnp.minimum(fold_d, fold), jnp.maximum(defect_d, defect)
        else:
            fold, defect = jnp.minimum(fold_d, jacobian_range(eq, w, inner, outer, power, 1.0)), defect_d
    else:
        S = B[L:, L:]
    return S, sJ, fold, defect


def axis_blocks(eq, md: Modes, grid, w, tabs, res, kinetic: bool = False):
    """Blocks of the axis region, in the layout of ``annulus_blocks``; only the outer face moves.

    kinetic: also S0 (2L, 2L) of ``kinetic_blocks``, the Schur complement at mu = 0 on alpha at r = 1 as its
    outer block.
    """
    L = md.m.shape[0]
    inner, outer, mu, power = eq.rz[0], eq.rz[1], eq.mu[0], geo.radial_power(eq, 0)
    schur = lambda mu: axis_schur(eq, md, grid, w, tabs, res, inner, outer, power, mu)
    if kinetic:
        S, S0, sJ, fold, defect = schur_pair(schur, mu)
    else:
        S, sJ, fold, defect = schur(mu)
    Hloc, Cloc, Mloc, d = close(eq, md, grid, w, S, sJ, inner, outer, power, mu, eq.bc[0], True)
    out = Hloc, Cloc, Mloc, sJ, fold, jnp.maximum(defect, d)
    return (*out, jnp.zeros((2 * L, 2 * L)).at[L:, L:].set(S0)) if kinetic else out
