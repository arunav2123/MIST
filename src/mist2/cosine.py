"""The field-periodic family, n = 0 (mod Nfp), for displacements of even (cosine) parity.

    eta_i = v_i0 + sqrt(2) sum_k v_ik cos(m_k theta + n_k zeta),     m > 0, or m = 0 and n > 0.

These displacements change the volumes V_i. The second variation of the energy conserves the toroidal and the poloidal
flux, the helicity K_i and p V^gamma in every plasma region, and the two fluxes in a vacuum region:

    H = H(mu) + sum_i [ K_i,eta K_i,eta' / (2 K_i,mu) + gamma p_i / V_i  V_i,eta V_i,eta' ],
    d mu_i = -K_i,eta . eta / K_i,mu,       d p_i = -gamma p_i V_i,eta . eta / V_i.                               (1)

H(mu) is the matrix at fixed mu, p and fluxes, K_i,eta the derivative of the helicity at fixed mu and fluxes. A plasma
region adds two matrices of rank one, which vanish for the sines and for n0 != 0 (mod Nfp).

Helicity. The conserved quantity is int A.B dV with the loop integrals of A along the ideal interfaces held fixed. In
the axis region A_zeta is therefore fixed on the interface and free on the axis; the first variation of the energy is
then the force -int (B^2 / 2) n.xi dA. With A_zeta = 0 on the axis, the helicity of SPECTRE there, it is not.

Gauge. ``node`` divides by n. Here, for every harmonic,

    n != 0:          a_zeta = 0,   a_theta = alpha;           n = 0, m != 0:   a_theta = 0,   a_zeta = alpha;
    (m, n) = (0, 0): a_r = 0,      a_theta and a_zeta two radial functions.

With a_r = i beta (none for (0, 0)), J b^r = i p, J b^theta = t, J b^zeta = z and S, At, Az, J h of ``node``,

    p = m a_zeta - n a_theta,     t = -a_zeta' - n beta,     z = a_theta' + m beta,     u = (t - At p, z - Az p),
    2 W = sJ int dr [ p' S p + u' [J h]^-1 u - mu (beta' p + a_theta' t + a_zeta' z) ];

beta is eliminated at every radial node. a_theta, a_zeta, t, z have the parity of eta, p and beta the other one: the
matrices are real, with half the harmonics of the window.

Faces. a = eta n x B + grad chi on a displaced face, chi given by the gauge. The harmonic (0, 0) has no chi:
a_theta,00 = -(Cz eta)_00 and a_zeta,00 = (Ct eta)_00 conserve the fluxes. With P = m Ct + n Cz a region has the energy
a' S a +- mu sJ sym(X' P) (outer, inner face), X = Ct / n, or -Cz / m for n = 0.

Helicity from the same elements. Let S(mu) be the Schur complement of the region energy on alpha at the faces and A the
face values of the equilibrium field: its fluxes in the harmonic (0, 0), zero otherwise. For a perturbation a

    int a.B dV = k' a,   k = -S'(mu) A - (sJ / 2) [a_theta A_zeta - a_zeta A_theta]_00 (outer minus inner face),
    K_i,eta . eta = 2 k' a,     K_i,mu = 2 d,     d = -A' S''(mu) A / 2,     d mu = -k' a / d,                    (2)

with d > 0 as long as |mu| is below the first eigenvalue of the region. A follows from the mean B_theta and B_zeta on
the faces in the file.

Measured (tests/test_mist2_cosine.py). Cylinder in a torus of major radius 1e4, fixed and free boundary, both signs of
the Jacobian: every harmonic within 1e-6 of the exact response, (0, 0) and its d mu included. Uniform dilation, which
conserves fluxes and helicity: force within 3.3e-3 on NCSX (|m| <= 10, |j| <= 3, gamma = 4 / 3); d mu = -mu within 1e-6
on a tokamak. The same elements for sines: within 1e-7 of ``assemble_sine``. The even part of the limit n0 -> 0 differs
from H(mu) by one negative eigenvalue per annular region, the poloidal flux that the limit does not conserve.
SPECTRE at fixed helicity with shifted interfaces (QAS3, 5 regions, central differences): d [[p + B^2 / 2]] within 4e-5
to 4e-4 for |m|, |n| <= 6 with |m| <= 14, |j| <= 5, and 11 to 16 times that with |m| <= 10, |j| <= 3.

d mu is far more sensitive than H, since the two faces of a thin region nearly cancel in it: it needs a window that
holds the harmonics of the interfaces, and a face field (``CosineOperator.field``) better than about 1e-4. The largest
difference to SPECTRE in the runs above is in the last region: d mu = 0.86 here, and 0.71, 0.80 and 0.83 in SPECTRE with
(mpol, ntor) = (8, 6), (10, 8) and (12, 9).
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular

from mist import geometry as geo

from . import radial
from .element import chain, condense, stiffness
from .fourier import parity_pairs, window
from .node import convolutions, jacobian_range, sym, symmetry_defect
from .operator import Resolution, _map_regions
from .periodic import sine_basis
from .region import axis_edges, face_matrices


class CosineOperator(NamedTuple):
    """H v = lambda M v for eta_i = v[i, 0] + sum_k v[i, k] (e_mn + e_-m-n) / sqrt(2), e_mn = exp[i (m theta +
    n zeta)]."""

    H: np.ndarray  # (N K, N K), interface-major
    M: np.ndarray  # (N K, N K) area matrix
    labels: np.ndarray  # (K, 2) m, n: (0, 0) first, then m = 0 with n > 0 and m > 0
    basis: np.ndarray  # (L, K) cosines in the harmonics res.labels(Nfp)
    fold: float  # as in ``Operator``
    defect: float
    volume: np.ndarray  # (R,) volume of the regions / (2 pi)^2
    dV: np.ndarray  # (R, N K) its change per unit v
    dmu: np.ndarray  # (R, N K) change of mu per unit v; zero in a vacuum region
    flux: np.ndarray  # (R, 2) toroidal and poloidal flux / (2 pi) (axis region: 0 for the poloidal flux)
    field: np.ndarray  # (R,) B_theta, B_zeta on the faces: field of the elements against that of the file, relative


class FixedMu(NamedTuple):
    """The operator at fixed mu, pressure and fluxes, and what the terms of (1) need."""

    H: jnp.ndarray  # (N K, N K)
    M: jnp.ndarray
    fold: jnp.ndarray
    defect: jnp.ndarray
    dV: jnp.ndarray  # (R, N K)
    k: jnp.ndarray  # (R, N K) half the derivative of the helicity
    d: jnp.ndarray  # (R,) half its derivative with respect to mu
    flux: jnp.ndarray  # (R, 2) a_theta, a_zeta: outer minus inner face
    faces: jnp.ndarray  # (R, 2, 2, K) equilibrium field of the elements: face, (B_theta, B_zeta), cosine
    field: jnp.ndarray  # (R,) its difference from the file


def cosine_basis(labels) -> np.ndarray:
    """(L, K) orthonormal columns: e_00, then (e_mn + e_-m-n) / sqrt(2) for m > 0, and for m = 0 with n > 0."""
    half, mirror, zero = parity_pairs(labels)
    S = np.zeros((len(labels), len(half) + 1))
    S[zero, 0] = 1
    for c, (a, b) in enumerate(zip(half, mirror)):
        S[a, c + 1] = S[b, c + 1] = 2**-0.5
    return S


class _Maps(NamedTuple):
    """Constant matrices of a parity. e: harmonics of eta, a_theta, a_zeta, t, z ((0, 0) first, for the cosines alone);
    k: harmonics of p and beta (no (0, 0)); alpha: a_theta,00 and a_zeta,00 (cosines alone), then one unknown per k."""

    Se: np.ndarray  # (L, e) eta in the harmonics of the window
    So: np.ndarray  # (L, k) functions of the other parity
    m: np.ndarray  # (k,)
    n: np.ndarray  # (k,)
    Dp: np.ndarray  # (k, alpha) p = Dp alpha
    At: np.ndarray  # (e, alpha) a_theta
    Az: np.ndarray  # (e, alpha) a_zeta
    Bt: np.ndarray  # (e, k) t = -Az alpha' + Bt beta
    Bz: np.ndarray  # (e, k) z = At alpha' + Bz beta


def _maps(labels, parity: str) -> _Maps:
    half, _, _ = parity_pairs(labels)
    cos, sin = cosine_basis(labels), sine_basis(labels)
    m, n = np.asarray(labels, dtype=float)[half].T
    K, z = len(half), int(parity == "cosine")
    k = np.arange(K)
    Dp, At, Az = np.zeros((K, K + 2 * z)), np.zeros((K + z, K + 2 * z)), np.zeros((K + z, K + 2 * z))
    Dp[k, k + 2 * z] = np.where(n != 0, -n, m)
    At[k + z, k + 2 * z], Az[k + z, k + 2 * z] = n != 0, n == 0
    if z:
        At[0, 0] = Az[0, 1] = 1
    pad = np.zeros((z, K))
    return _Maps(cos if z else sin, sin if z else cos[:, 1:], m, n, Dp, At, Az, np.vstack([pad, np.diag(-n)]),
                 np.vstack([pad, np.diag(m)]))


def _node(eq, md, grid, w, mp: _Maps, inner, outer, power, mu, r):
    """Q00, Q10, Q11 (alpha, alpha) at radius r after the elimination of beta (module docstring), with sJ, the fold
    indicator and the symmetry defect of ``node.node_matrices``."""
    J, P = convolutions(eq, md, grid, w, inner, outer, power, r)
    sJ = jnp.sign(jnp.mean(J))
    ee = lambda X: mp.Se.T @ X @ mp.Se
    Jtt, Jtz, Jzz = ee(P[0].real), ee(P[1].real), ee(P[2].real)
    S = mp.So.T @ P[3].real @ mp.So
    At, Az = mp.Se.T @ P[4].imag @ mp.So, mp.Se.T @ P[5].imag @ mp.So
    a = mp.Dp.shape[1]
    # (t - At p, z - Az p) = F (alpha', alpha, beta)
    F = jnp.block([[-mp.Az, -At @ mp.Dp, mp.Bt], [mp.At, -Az @ mp.Dp, mp.Bz]])
    # Cholesky gives NaN if the coordinates fold: fold reports it.
    X = solve_triangular(jnp.linalg.cholesky(sJ * sym(jnp.block([[Jtt, Jtz], [Jtz.T, Jzz]]))), F, lower=True)
    X1, X0, Xb = X[:, :a], X[:, a : 2 * a], X[:, 2 * a :]
    # helicity terms: beta' p + a_theta' t + a_zeta' z = beta' Cb alpha + alpha'' C1 alpha
    Cb = mp.Dp + mp.Bt.T @ mp.At + mp.Bz.T @ mp.Az
    C1 = mp.At.T @ mp.Az - mp.Az.T @ mp.At
    Kb = jnp.concatenate([Xb.T @ X1, Xb.T @ X0 - mu * sJ * Cb / 2], axis=1)
    Y = jnp.linalg.solve(Xb.T @ Xb, Kb)
    Q11 = X1.T @ X1 - Kb[:, :a].T @ Y[:, :a]
    Q10 = X1.T @ X0 - mu * sJ * C1 / 2 - Kb[:, :a].T @ Y[:, a:]
    Q00 = X0.T @ X0 + sJ * mp.Dp.T @ S @ mp.Dp - Kb[:, a:].T @ Y[:, a:]
    J0 = jax.lax.stop_gradient(J)
    return Q00, Q10, Q11, sJ, jnp.min(J0) * jnp.max(J0), symmetry_defect(P)


def _elements(eq, md, grid, w, mp, tab, edges, inner, outer, power, mu):
    """Schur complement of the region energy on alpha at edges[0] and edges[-1], one annular element between
    consecutive edges; sJ, fold indicator, symmetry defect. Compare ``region.interval_schur``."""
    x, wx, phi, dphi = tab
    a, h = edges[:-1], edges[1:] - edges[:-1]
    r = a[:, None] + h[:, None] * jnp.asarray((x + 1) / 2)
    node = lambda rr: _node(eq, md, grid, w, mp, inner, outer, power, mu, rr)
    Q00, Q10, Q11, sJ, fold, defect = jax.vmap(jax.vmap(node))(r)
    element = lambda q00, q10, q11, he: condense(
        stiffness(q00, q10, q11, jnp.asarray(phi), jnp.asarray(dphi) * (2 / he), jnp.asarray(wx) * (he / 2)),
        2 * mp.Dp.shape[1], True)
    return chain(jax.vmap(element)(Q00, Q10, Q11, h)), (sJ[0, 0], jnp.min(fold), jnp.max(defect))


def _axis(eq, md, grid, w, mp, disc, tab, res, inner, outer, power, mu):
    """Schur complement of the axis region on alpha at r = 1, as ``region.axis_schur`` for a Zernike element."""
    rho, wq, A, dA = disc
    r0, a = res.axis_radius, mp.Dp.shape[1]
    node = lambda r: _node(eq, md, grid, w, mp, inner, outer, power, mu, r)
    Q00, Q10, Q11, sJ, fold, defect = jax.vmap(node)(jnp.asarray(r0 * rho))
    S = condense(stiffness(Q00, Q10, Q11, jnp.asarray(A), jnp.asarray(dA / r0), jnp.asarray(r0 * wq)), a, False)
    info = sJ[0], jnp.min(fold), jnp.max(defect)
    if res.axis_elements:
        B, other = _elements(eq, md, grid, w, mp, tab, jnp.asarray(axis_edges(res)), inner, outer, power, mu)
        S = sym(B[a:, a:] - B[a:, :a] @ jnp.linalg.solve(S + B[:a, :a], B[:a, a:]))
        info = info[0], jnp.minimum(info[1], other[1]), jnp.maximum(info[2], other[2])
    return S, info


def _tables(res, labels, mp: _Maps):
    """Rules and radial functions: annular elements, and the Zernike element with the exponents of every unknown. alpha
    of a harmonic m starts as r^|m|, a_theta of m = 0 as r^2, a_zeta,00 with a free value on the axis."""
    x, wx = radial.gauss(res.quad or res.order)
    N = res.zernike_order
    rho, wq = radial.axis_rule(N, int(np.abs(np.asarray(labels)[:, 0]).max()), res.axis_quad)
    A, dA = radial.zernike(mp.m, N, rho)
    if mp.Dp.shape[1] > len(mp.m):
        head = [radial.zernike([0], N, rho, scalar=s) for s in (False, True)]
        A, dA = (np.concatenate([head[0][q], head[1][q], X]) for q, X in enumerate((A, dA)))
    return (rho, wq, A, dA), (x, wx, *radial.lobatto(res.order, x))


def _face(eq, md, grid, w, mp: _Maps, inner, outer, power, bc_side, r):
    """T (alpha, e): eta -> alpha on the face; the gauge matrix sym(X' P), the curvature and the area matrix (e, e); and
    the symmetry defect."""
    C, defect = face_matrices(eq, md, grid, w, inner, outer, power, bc_side, r)
    Ct, Cz, curv, area = (mp.Se.T @ c @ mp.Se for c in C)
    z = mp.Se.shape[1] - len(mp.m)
    m, n, toroidal = mp.m[:, None], np.where(mp.n != 0, mp.n, 1)[:, None], mp.n[:, None] != 0
    ct, cz = Ct[z:], Cz[z:]
    T = jnp.where(toroidal, -(cz + (m / n) * ct), ct)
    if z:
        T = jnp.concatenate([-Cz[:1], Ct[:1], T])
    X = jnp.where(toroidal, ct / n, -cz / np.where(toroidal, 1, m))
    return T, sym(X.T @ (m * ct + mp.n[:, None] * cz)), curv, area, defect


def _equilibrium(S, sJ, mu, B, outer_known, axis):
    """Values A of (a_theta, a_zeta)_00 of the equilibrium field on the outer face, zero on the inner one (axis region:
    a_zeta zero on the outer face), from the mean covariant field B = (inner, outer) x (B_theta, B_zeta): half
    the derivatives of the energy with respect to them are +-sJ (B_zeta - mu a_zeta / 2) and
    -+sJ (B_theta - mu a_theta / 2), outer and inner face. S: the (0, 0) part of the Schur complement. Least squares."""
    skew = mu / 2 * jnp.asarray([[0.0, 1.0], [-1.0, 0.0]])
    rhs = lambda b: jnp.stack([b[1], -b[0]])
    if axis:
        M, f = (sJ * S + skew)[:, :1], rhs(B[1])
    else:
        M = jnp.concatenate([-sJ * S[:2, 2:], outer_known * (sJ * S[2:, 2:] + skew)])
        f = jnp.concatenate([rhs(B[0]), outer_known * rhs(B[1])])
    A = jnp.linalg.solve(M.T @ M, M.T @ f)
    return jnp.concatenate([A, jnp.zeros(1)]) if axis else A


def _face_field(mp: _Maps, g, sJ, mu, A):
    """(B_theta, B_zeta) x cosines (2, e) of the equilibrium field on a face, from half the derivatives g (alpha,) of
    the energy with respect to alpha there; sJ with the sign of the face (outer +, inner -), A its (a_theta, a_zeta)_00.
    On a flux surface m B_zeta = n B_theta for every harmonic."""
    g = g * sJ
    toroidal, m, n = mp.n != 0, mp.m, np.where(mp.n != 0, mp.n, 1)
    Bt = jnp.where(toroidal, m / n * g[2:], -g[2:])
    Bz = jnp.where(toroidal, g[2:], 0.0)
    return jnp.stack([jnp.append(-g[1] + mu * A[0] / 2, Bt), jnp.append(g[0] + mu * A[1] / 2, Bz)])


def _file_harmonics(eq, labels):
    """(e, mn): cosine coefficients of the file, cos(m theta - n zeta), to those of ``cosine_basis``."""
    half, _, _ = parity_pairs(labels)
    names = [(0, 0)] + [tuple(int(v) for v in labels[k]) for k in half]
    out = np.zeros((len(names), len(eq.m_np)))
    for q, (m, n) in enumerate(zip(eq.m_np, -eq.n_np)):
        name = (int(m), int(n)) if m > 0 or (m == 0 and n >= 0) else (int(-m), int(-n))
        if name in names:
            out[names.index(name), q] = 1 if name == (0, 0) else 2**-0.5
    return out


@partial(jax.jit, static_argnames=("res", "parity"))
def _regions(eq, res: Resolution, parity: str, wall):
    """Per region: block (2 e, 2 e) of H on (inner, outer) eta at fixed mu, area matrix of the outer face, sJ, fold,
    defect, dV (2 e,), k (2 e,), d, flux (2,), faces (2, 2, e)."""
    R = eq.regions
    labels = res.labels(eq.nfp)
    mp = _maps(labels, parity)
    md, grid, w = window(eq, res, 0.0)
    disc, tab = _tables(res, labels, mp)
    a, e, even = mp.Dp.shape[1], mp.Se.shape[1], parity == "cosine"
    zero = int(np.flatnonzero((eq.m_np == 0) & (eq.n_np == 0))[0])

    def region(inner, outer, mu, bc, r_end, axis):
        power = geo.radial_power(eq, 0 if axis else 1)
        if axis:
            schur = lambda u: _axis(eq, md, grid, w, mp, disc, tab, res, inner, outer, power, u)
        else:
            edges = r_end * jnp.asarray(np.linspace(0, 1, res.elements + 1))
            schur = lambda u: _elements(eq, md, grid, w, mp, tab, edges, inner, outer, power, u)
        T1, G1, c1, area1, d1 = _face(eq, md, grid, w, mp, inner, outer, power, bc[1], 1.0)
        if axis:
            T0, G0, c0, area0, d0 = jnp.zeros((0, e)), 0 * G1, 0 * c1, 0 * area1, 0.0
        else:
            T0, G0, c0, area0, d0 = _face(eq, md, grid, w, mp, inner, outer, power, bc[0], 0.0)
        T = jax.scipy.linalg.block_diag(T0, T1)
        k, d, flux, faces = jnp.zeros(2 * e), jnp.ones(()), jnp.zeros(2), jnp.zeros((2, 2, e))
        if even:
            first = lambda u: jax.jvp(schur, (u,), (jnp.ones_like(u),), has_aux=True)
            (S, S1, info), (_, S2, _) = jax.jvp(first, (mu,), (jnp.ones_like(mu),))
            at = np.arange(2) if axis else np.array([0, 1, a, a + 1])  # (a_theta, a_zeta)_00 of the faces
            flux = _equilibrium(S[np.ix_(at, at)], info[0], mu, bc[:, zero, ::2], r_end == 1, axis)
            A = jnp.zeros(S.shape[0]).at[at[-2:]].set(flux)
            k = (-S1 @ A).at[at[-2:]].add(-info[0] / 2 * jnp.stack([flux[1], -flux[0]]))
            k, d = T.T @ k, -A @ S2 @ A / 2
            g = S @ A
            faces = faces.at[1].set(_face_field(mp, g[-a:], info[0], mu, flux))
            if not axis:
                faces = faces.at[0].set(_face_field(mp, g[:a], -info[0], mu, jnp.zeros(2)))
        else:
            S, info = schur(mu)
        sJ, fold, defect = info
        block = jax.scipy.linalg.block_diag(c0 - mu * sJ * G0, mu * sJ * G1 - c1)
        ends = jnp.stack([jacobian_range(eq, w, inner, outer, power, rr) for rr in ((1.0,) if axis else (0.0, r_end))])
        dV = jnp.concatenate([-area0[0], area1[0]]) * even
        return (sym(T.T @ S @ T + block), area1, sJ, jnp.minimum(fold, jnp.min(ends)),
                jnp.maximum(defect, jnp.maximum(d0, d1)), dV, k, d, flux, faces)

    core = region(eq.rz[0], eq.rz[1], eq.mu[0], eq.bc[0], 1.0, True)
    r_end = jnp.ones(R - 1)
    if eq.free:
        r_end = r_end.at[-1].set(wall)
    rest = _map_regions(lambda q: region(*q, False), (eq.rz[1:R], eq.rz[2 : R + 1], eq.mu[1:R], eq.bc[1:R], r_end),
                        res.region_batch)
    return tuple(jnp.concatenate([x[None], y]) for x, y in zip(core, rest))


def fixed_mu(eq, res: Resolution, parity: str = "cosine", wall=None) -> FixedMu:
    """The family n = 0 (mod Nfp) at fixed mu, pressure and fluxes; parity "cosine" or "sine" (the sines change neither
    volumes nor helicities: H is that of ``assemble_sine``, without its limit)."""
    if parity not in ("cosine", "sine"):
        raise ValueError('parity must be "cosine" or "sine"')
    if res.n0 != 0:
        raise ValueError("this is the family n0 = 0; every other family is that of assemble")
    if res.mass_norm != "area":
        raise ValueError('mass_norm = "area" is required: "kinetic" is an incompressible fluid, which cannot follow a '
                         'change of volume, and "exb" is not provided for this family')
    if res.axis != "zernike":
        raise ValueError('axis = "zernike" is required: a conducting core would hold the current of the axis')
    res.check(eq, 0.5, wall)  # the window, grid and radial setting; the test on n0 is that of the gauge of ``assemble``
    b = float(res.wall if wall is None else wall) if eq.free else 1.0
    H0, area, sJ, fold, defect, dV, k, d, flux, faces = _regions(eq, replace(res, wall=1.0), parity, b)
    R, N, e = eq.regions, eq.regions - 1, area.shape[-1]
    # faces 0 .. R of the regions; the interfaces are 1 .. N
    H = jnp.zeros(((R + 1) * e, (R + 1) * e))
    M = jnp.zeros((N * e, N * e))
    rows = jnp.zeros((2, R, (R + 1) * e))
    for i in range(R):
        s = slice(i * e, (i + 2) * e)
        H = H.at[s, s].add(H0[i])
        rows = rows.at[:, i, s].set(jnp.stack([dV[i], k[i]]))
        if i < N:
            M = M.at[i * e : (i + 1) * e, i * e : (i + 1) * e].set(sym(area[i]))
    field = jnp.zeros(R)
    if parity == "cosine":
        file = jnp.einsum("eq,ifqc->ifce", _file_harmonics(eq, res.labels(eq.nfp)), eq.bc[:, :, :, ::2])
        file = file.at[0, 0].set(0.0)  # the coordinate axis
        field = jnp.linalg.norm((faces - file).reshape(R, -1), axis=1) / jnp.linalg.norm(file.reshape(R, -1), axis=1)
    s = slice(e, (N + 1) * e)
    return FixedMu(sym(H[s, s]), M, jnp.minimum(fold, sJ * sJ[0] * jnp.abs(fold)), jnp.max(defect), rows[0, :, s],
                   rows[1, :, s], d, flux, faces, field)


def volumes(eq, res: Resolution) -> np.ndarray:
    """(R,) volume of the regions / (2 pi)^2: the mean of R^2 dZ/dtheta / 2 over the angles, outer minus inner face."""
    theta, zeta = (np.asarray(x) for x in geo.angle_grid(eq.nfp, max(res.grid, 3 * eq.min_grid())))
    phase = np.outer(theta, eq.m_np) - np.outer(zeta, eq.n_np)
    rz = np.asarray(eq.rz)
    r, z = np.cos(phase) @ rz[:, :, 0].T, np.cos(phase) @ (eq.m_np[:, None] * rz[:, :, 3].T)
    inside = np.abs(np.mean(r**2 * z, axis=0)) / 2
    inside[0] = 0.0  # the coordinate axis
    return np.diff(inside)


def assemble_cosine(eq, res: Resolution, gamma: float = 5 / 3, wall=None) -> CosineOperator:
    """The operator of the family n = 0 (mod Nfp), even parity, in the window of ``res`` (n0 = 0): the second variation
    of the energy at conserved fluxes, helicity and p V^gamma of every plasma region (module docstring).

    gamma: adiabatic index; 0 holds the pressures. The number of negative eigenvalues does not increase with gamma.
    wall: as in ``assemble``. The mass matrix is the area matrix.
    """
    if not gamma >= 0:
        raise ValueError("gamma must not be negative")
    op = fixed_mu(eq, res, "cosine", wall)
    P = eq.plasma_regions
    H, dV, k, d = (np.asarray(x) for x in (op.H, op.dV, op.k, op.d))
    V = volumes(eq, res)
    dmu, flux, field = -k / d[:, None], np.array(op.flux), np.array(op.field)
    # vacuum region: mu = 0, and its outer face carries a normal field, which the elements do not have
    dmu[P:], flux[P:], field[P:] = 0.0, np.nan, np.nan
    p = np.asarray(eq.pressure)[:P]
    H = H + (dmu[:P].T * d[:P]) @ dmu[:P] + (dV[:P].T * (gamma * p / V[:P])) @ dV[:P]
    labels = np.asarray(res.labels(eq.nfp)).astype(int)
    half, _, zero = parity_pairs(labels)
    return CosineOperator((H + H.T) / 2, np.asarray(op.M), labels[[zero] + half], cosine_basis(labels),
                          float(np.min(op.fold)), float(op.defect), V, dV, dmu, flux, field)
