"""Perturbed magnetic field of a mode inside the regions, from the spectral-element solution of the region problem.

Inside a region there is no displacement: the region answers the motion of its faces with the linearised Beltrami
field b = curl a (curl b = mu b; mu = 0 in the vacuum region). In the variables of ``node`` (a_zeta = 0,
a_theta = alpha, a_r = i beta) the harmonics exp[i(m theta + n zeta)] of the field are, at every radius,

    J b^r = -i N alpha,
    J b^theta = -N beta           = Jtt b_t + Jtz b_z - At N alpha,
    J b^zeta  = alpha_r + M beta  = Jtz b_t + Jzz b_z - Az N alpha,

with the covariant components b_z = D^-1 (alpha_r + R alpha) and b_t = c b_z + mu alpha. So the field needs
alpha(r) alone. On a displaced face alpha = T eta (``region.face_maps``), on a conductor alpha = 0, and on a
resistive wall that carries the normal flux P_w, alpha = i N^-1 P_w. Inside, alpha is the stationary point of the
region energy with these face values: the element matrices before condensation (``region.element_matrices``,
``region.disc_matrix``) give alpha on the element boundaries and then the interior functions of every element.
div b = 0 (c J b^theta + J b^zeta = alpha_r) and the radial component of curl b = mu b hold identically at every
radius; the other two components hold in the weak sense of the elements.

alpha is a polynomial of degree ``order`` in an annular element, so the tangential components, which take
alpha_r, are one order less accurate than J b^r and discontinuous across the element boundaries at the level of
their error; the error of H is the square of that of the field. eta is only boundary data of the region problems:
``mode_fields`` solves them on finer elements than those of H (``field_resolution``): 17 to 22 ms a call in place
of 8 to 11 ms with 21 to 35 harmonics, and 0.36 s in place of 0.10 s with 261, at the peak memory of the assembly
of H.
"""
from __future__ import annotations

import math
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_factor, cho_solve

from mist import geometry as geo
from mist.fields import RegionField
from mist.io import EquilibriumData

from . import radial
from .element import condense
from .fourier import Modes, window
from .node import metric, sym
from .operator import Resolution, _map_regions, _program_key, check
from .region import axis_edges, disc_matrix, element_matrices, face_maps, tables
from .wall import check_wall

_CHUNK = 64  # radii of one call of the compiled evaluation: one program serves every number of radii
_BATCH_BYTES = 2**30  # device memory that the element matrices of the regions mapped at once may take
_ELEMENT_MATRICES = 6  # matrices of the size of the element matrix that one element takes while it is condensed


def field_resolution(res: Resolution) -> Resolution:
    """Radial setting of the field solve of ``mode_fields`` for the window of ``res``, nowhere coarser than ``res``.

    Annular elements of order 10 at least, four per region at least. Axis region with a Zernike element: order 16
    at least and radius 0.1 at most, with three annular elements at least between it and the first interface and
    none of them wider than those of ``res``. Axis region with a conducting core: the radius of ``res`` and six
    elements at least per decade of the radius, in geometric progression.

    Measured in the four cases of ``mode_fields`` against MIST with 112 steps, largest tangential component outside
    the axis region: 6.1e-8 with this setting, where (elements, order) = (4, 12) gives 3.8e-9, (3, 10) 5.2e-7 and
    (4, 8) 3.1e-6; (2, 10) and (3, 8) leave 4.2e-6 and 8.8e-6 in J b^zeta of W7-X, above the 3.5e-6 of MIST at its
    default. A Zernike element of order 8 on the whole axis region leaves 9.1e-4 on NCSX at r >= 0.1. Next to a
    conducting core the error is largest at the core and grows with the poloidal mode number: with elements of
    order 10 whose outer radius is 3.16, 2.15, 1.78, 1.47 times the inner one (2, 3, 4, 6 per decade), J b^theta
    has the error 2.0e-3, 1.0e-4, 9.7e-6, 2.8e-7 of its largest value in the window |m| <= 5 and 5.1e-5, 1.3e-6,
    8.3e-8, 1.6e-9 in |m| <= 2 (NCSX at finite pressure, cores of radius 1e-2 to 1e-4 alike)."""
    order = max(res.order, 10)
    new = dict(order=order, elements=max(res.elements, 4), quad=res.quad and max(res.quad, order))
    if res.axis == "zernike":
        N = max(res.zernike_order, 16)
        new.update(axis_order=N, axis_quad=res.axis_quad and res.axis_quad + N - res.zernike_order)
        if res.axis_radius > 0.1:
            count = 0.9 * res.axis_elements / (1 - res.axis_radius) if res.axis_elements else 0
            new.update(axis_radius=0.1, axis_elements=max(3, math.ceil(count - 1e-9)))
    else:
        new.update(axis_elements=max(res.axis_elements, math.ceil(-6 * math.log10(res.axis_radius) - 1e-9)))
    return replace(res, **new)


def _field_batch(eq: EquilibriumData, res: Resolution, fine: Resolution) -> int | None:
    """Annular regions that the field solve on the elements of ``fine`` maps at once (None: all). With
    res.region_batch, as many as take the memory of that many regions of H; otherwise as many as keep the element
    matrices within about 1 GiB, one at least."""
    cost = lambda r: r.elements * (r.order + 1) ** 2
    if res.region_batch is not None:
        batch = max(1, res.region_batch * cost(res) // cost(fine))
    else:
        batch = max(1, _BATCH_BYTES // (_ELEMENT_MATRICES * 8 * cost(fine) * len(res.labels(eq.nfp)) ** 2))
    return None if batch >= eq.regions - 1 else batch


def chain_coefficients(K, first, last, cap=None):
    """Coefficients (E, nb, L, C) of alpha in adjacent annular elements with the matrices K (E, nb L, nb L), for
    alpha = first and alpha = last (L, C) on the two ends of the chain.

    cap (L, L): the first end is free instead (``first`` is not used) and carries the energy alpha' cap alpha of
    what lies inside it, the Zernike element: one more interval with alpha = 0 on its far end.
    """
    E, (L, C) = K.shape[0], last.shape
    S, X = jax.vmap(lambda k: condense(k, 2 * L, True, solution=True))(K)
    if cap is not None:
        S = jnp.concatenate([jnp.zeros((1, 2 * L, 2 * L)).at[0, L:, L:].set(cap), S])
        first = jnp.zeros((L, C))
    n = S.shape[0]
    values = [first[None], last[None]]
    if n > 1:  # alpha on the common boundaries: the block tridiagonal system of the intervals, eliminated outwards
        B, D = S[:, :L, L:], S[:-1, L:, L:] + S[1:, :L, :L]
        d, rhs, solved = D[0], -B[0].T @ first, []
        for j in range(1, n - 1):
            W = jnp.linalg.solve(d, jnp.concatenate([B[j], rhs], axis=1))
            solved.append(W)
            d, rhs = D[j] - B[j].T @ W[:, :L], -B[j].T @ W[:, L:]
        inner = [jnp.linalg.solve(d, rhs - B[n - 1] @ last)]
        for W in reversed(solved):
            inner.insert(0, W[:, L:] - W[:, :L] @ inner[0])
        values.insert(1, jnp.stack(inner))
    values = jnp.concatenate(values)[n - E:]
    ends = jnp.concatenate([values[:-1], values[1:]], axis=1)  # (E, 2 L, C)
    return jnp.concatenate([ends, -X @ ends], axis=1).reshape(E, -1, L, C)


def tangential(eq, md: Modes, grid, w, inner, outer, power, mu, r, alpha, dalpha):
    """J b^theta and J b^zeta (L, C) at radius r of a region from alpha and d alpha / dr (L, C) there."""
    k = metric(eq, md, grid, w, inner, outer, power, mu, r)[0]
    cc = md.m / md.n
    bz = k.sJ * cho_solve(cho_factor(k.sJ * sym(k.D), lower=True), dalpha + k.R @ alpha)
    bt = cc[:, None] * bz + mu * alpha
    na = md.n[:, None] * alpha
    return k.Jtt @ bt + k.Jtz @ bz - k.At @ na, k.Jtz @ bt + k.Jzz @ bz - k.Az @ na


@partial(jax.jit, static_argnames=("res",))
def _coefficients_jit(eq: EquilibriumData, res: Resolution, n0, wall, outer, eta, alpha_w):
    """Coefficients of alpha for the displacements eta (N, L, C) of the interfaces: the Zernike element
    (axis_order + 1, L, C) and the annular elements (axis_elements, order + 1, L, C) of the axis region (None
    where there is none), the elements of the other regions (R - 1, elements, order + 1, L, C), and with alpha_w
    (L, C) on the surface s = wall those between the wall and the conductor at s = outer."""
    R = eq.regions
    md, grid, w = window(eq, res, n0)
    disc, tab = tables(res, eq.nfp)
    L, C = eta.shape[1:]
    zero = jnp.zeros((L, C))
    e = jnp.concatenate([eta, zero[None]])  # the outer face of region i moves by e[i]; the wall does not
    unit = jnp.asarray(np.linspace(0, 1, res.elements + 1))
    matrices = lambda i, power, edges: element_matrices(eq, md, grid, w, tab, edges, eq.rz[i], eq.rz[i + 1], power,
                                                        eq.mu[i])[0]

    power = geo.radial_power(eq, 0)
    a1 = face_maps(eq, md, grid, w, eq.rz[0], eq.rz[1], power, eq.bc[0, 1], 1.0)[0] @ e[0]
    zernike = annuli = None
    K = matrices(0, power, jnp.asarray(axis_edges(res))) if res.axis_elements else None
    if res.axis == "zernike":
        Kd = disc_matrix(eq, md, grid, w, disc, res.axis_radius, eq.rz[0], eq.rz[1], power, eq.mu[0])[0]
        cap, X = condense(Kd, L, False, solution=True)
        a0 = a1
        if res.axis_elements:
            annuli = chain_coefficients(K, None, a1, cap)
            a0 = annuli[0, 0]
        zernike = jnp.concatenate([-(X @ a0).reshape(res.zernike_order, L, C), a0[None]])
    else:
        annuli = chain_coefficients(K, zero, a1)

    rest = behind = None
    if R > 1:
        ones = geo.radial_power(eq, 1)
        r_end = jnp.ones(R - 1)
        on_end = jnp.zeros((R - 1, L, C))  # alpha on the outer end beside that of a displaced face
        if eq.free:
            r_end = r_end.at[-1].set(wall)
            if alpha_w is not None:
                on_end = on_end.at[-1].set(alpha_w)

        def region(args):
            inner, outer_rz, mu, bc, r_end, e0, e1, on_end = args
            K = element_matrices(eq, md, grid, w, tab, r_end * unit, inner, outer_rz, ones, mu)[0]
            T0 = face_maps(eq, md, grid, w, inner, outer_rz, ones, bc[0], 0.0)[0]
            T1 = face_maps(eq, md, grid, w, inner, outer_rz, ones, bc[1], 1.0)[0]
            return (chain_coefficients(K, T0 @ e0, T1 @ e1 + on_end),)

        args = (eq.rz[1:R], eq.rz[2:R + 1], eq.mu[1:R], eq.bc[1:R], r_end, e[:R - 1], e[1:R], on_end)
        rest = _map_regions(region, args, res.region_batch)[0]
        if eq.free and alpha_w is not None:
            behind = chain_coefficients(matrices(R - 1, ones, wall + (outer - wall) * unit), alpha_w, zero)
    return zernike, annuli, rest, behind


@partial(jax.jit, static_argnames=("res",))
def _tangential_jit(eq: EquilibriumData, res: Resolution, n0, region, r, alpha, dalpha):
    """``tangential`` at the radii r (K,) of the regions ``region`` (K,)."""
    md, grid, w = window(eq, res, n0)
    power = jnp.asarray(np.stack([geo.radial_power(eq, 0), geo.radial_power(eq, 1)]))  # axis region, the others
    point = lambda i, rr, a, da: tangential(eq, md, grid, w, eq.rz[i], eq.rz[i + 1], power[jnp.minimum(i, 1)],
                                            eq.mu[i], rr, a, da)
    return jax.vmap(point)(region, r, alpha, dalpha)


def _tangential(eq: EquilibriumData, res: Resolution, n0, region, r, alpha, dalpha):
    """J b^theta and J b^zeta (K, L, C) at the radii r (K,) of the regions ``region`` (K,), ``_CHUNK`` radii to a
    call of the compiled program; the last call is filled up with its last radius. The program depends on the
    window alone: one serves every radial setting and every number of radii."""
    count = r.size
    if count == 0:
        return np.zeros_like(alpha), np.zeros_like(alpha)
    res = Resolution(m0=res.m0, n0=0, band=res.band, grid=res.grid, m_range=res.m_range, j_range=res.j_range)
    fill = -count % _CHUNK
    args = [np.concatenate([a, np.repeat(a[-1:], fill, axis=0)]) for a in (region, r, alpha, dalpha)]
    parts = [_tangential_jit(eq, res, n0, *(jnp.asarray(a[k:k + _CHUNK]) for a in args))
             for k in range(0, count + fill, _CHUNK)]
    return tuple(np.concatenate([np.asarray(part[c]) for part in parts])[:count] for c in (0, 1))


def _alpha(res: Resolution, m, edges, coef, zernike, r):
    """alpha and d alpha / dr (K, L, C) at the radii r (K,): the Zernike element inside edges[0] (if ``zernike``)
    and the annular elements between consecutive edges."""
    alpha = np.zeros((r.size,) + (coef if zernike is None else zernike).shape[-2:])
    dalpha = np.zeros_like(alpha)
    inside = np.full(r.size, zernike is not None) & ((r < edges[0]) | (edges.size == 1))
    if inside.any():
        A, dA = radial.zernike(m, res.zernike_order, r[inside] / edges[0])
        alpha[inside] = np.einsum("lkj,jlc->klc", A, zernike)
        dalpha[inside] = np.einsum("lkj,jlc->klc", dA, zernike) / edges[0]
    if not inside.all():
        s = r[~inside]
        e = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, edges.size - 2)
        h = np.diff(edges)[e]
        phi, dphi = radial.lobatto(res.order, 2 * (s - edges[e]) / h - 1)
        alpha[~inside] = np.einsum("ki,kilc->klc", phi, coef[e])
        dalpha[~inside] = np.einsum("ki,kilc->klc", dphi * (2 / h)[:, None], coef[e])
    return alpha, dalpha


def mode_fields(eq: EquilibriumData, res: Resolution, eta, wall_flux=None, outer: float = 1.0, radii=None,
                samples: int = 8, refine: bool = True) -> list[RegionField]:
    """Perturbed field of the interface displacement ``eta`` (N L,), real or complex, in every region: the
    harmonics exp[i(m theta + n zeta)] of P = J b^r, J b^theta and J b^zeta, in the convention of
    ``mist.fields.mode_fields``.

    Conducting wall at s = res.wall of the vacuum region (or the fixed boundary). With ``wall_flux`` (L,) the
    surface s = res.wall is a resistive wall that carries that normal flux P_w, and the vacuum continues to a
    conducting wall at s = outer (``wall.resistive_wall`` gives eta and P_w of a wall mode); the vacuum region
    then comes back as two entries, as in MIST.

    refine: the region problems are solved on the elements of ``field_resolution(res)`` (default) or on those of
    ``res``.
    Measured on the lowest mode of the tokamak, W7-X (free and fixed boundary) and NCSX with the default radial
    setting of H, against MIST with 112 steps: largest difference over the nodes, relative to the largest value of
    the component in the region, for P, J b^theta, J b^zeta. Outside the axis region 4.5e-9, 6.1e-8, 3.3e-8 (MIST
    at its default of 14 steps: 1.7e-5, 1.6e-5, 3.5e-6; on the elements of ``res``: 1.0e-4, 1.9e-3, 1.0e-3). In
    the axis region at r >= 0.1: 5.6e-7, 1.8e-6, 5.0e-7, the error of that reference (MIST at its default: 1.1e-3,
    5.1e-3, 9.5e-4); the highest eigenvector and a random displacement give the same there (NCSX and W7-X against
    a conducting core of radius 1e-4: 1.5e-6 at most in J b^theta). A repeated call takes 17 to 22 ms in these
    windows of 21 to 35 harmonics, where H takes 3 to 5 ms, and 0.36 s with 261 harmonics, where H takes 0.08 s.
    The regions are mapped in batches that keep the element matrices within 1 GiB, so the peak memory is that of
    the assembly of H (1.5 GiB with 261 harmonics); the radii are not part of the compiled program. The result is
    a list of numpy arrays: the function is not traced by JAX.

    Close to the axis the Zernike element is regular (alpha ~ r^|m|), while a conducting core of vanishing radius,
    the closure of MIST, takes the exponents of the truncated window (NCSX with |j| <= 1: 0.975 to 1.014 for
    |m| = 1). Measured against a core of radius 1e-9, relative to the largest J b^theta of the region: the two
    agree to 2.4e-8 in axisymmetry for |m| <= 3 to 14 and, in a stellarator, to 9.4e-7 outside the Zernike element
    of the field solve (r > 0.1). Inside it they differ in the harmonics m = +-1 of J b^theta, by an amount that
    grows as log(1 / r): at r in [1e-2, 0.1], [1e-3, 1e-2], [1e-4, 1e-3], [1e-5, 1e-4], NCSX 9.1e-4, 3.4e-3,
    8.2e-3, 1.3e-2 and W7-X 3.4e-5, 1.3e-4, 3.1e-4, 4.9e-4 (P and J b^zeta: 2.8e-5 at most). Neither axis_order
    (8 to 32) nor the width of the window in m (up to |m| <= 16) removes the difference; the toroidal window does:
    for the same displacement, at r in [1e-5, 1e-4], NCSX 1.3e-2, 3.0e-3, 9.0e-4, 1.5e-6, 8.8e-9 with |j| <= 1, 2,
    3, 5, 8 and W7-X 4.9e-4, 2.9e-3, 1.5e-4, 1.0e-6, 9.3e-9 with |j| <= 2, 3, 4, 6, 9. The truncation of that
    window changes the field more than the closures differ (J b^theta at r < 0.1 against the widest window:
    NCSX 0.54, 2.4e-2, 2.3e-3, 1.3e-4; W7-X 0.15, 6.3e-3, 1.8e-3, 1.0e-5 for the first four widths). So inside
    r = 0.1 of a stellarator the field is that of the toroidal window: for the field close to the axis keep the
    Zernike element and widen j_range, with eta zero on the new harmonics, until the field no longer changes.

    radii: one array of radial coordinates per entry of the result (None: the default of that entry), each within
    the range of its entry: (0, 1] in the axis region ([axis_radius, 1] with axis = "cut"; the field is not
    defined on the coordinate axis itself), [0, 1] in an annular region, [0, wall] in the vacuum region and
    [wall, outer] behind a resistive wall. ``[f.r for f in mist.fields.mode_fields(...)]`` gives the field on
    the radial nodes of MIST. Default: the boundaries of every element of the field solve and ``samples`` - 1
    uniform points between them (the Zernike element: ``samples`` uniform points from axis_radius / samples).

    On the common boundary of two elements the tangential components are those of the outer element, except at
    the outer end of an entry.
    """
    check(eq, res)
    if samples < 1:
        raise ValueError("samples must be a positive number of radii per element")
    fine = field_resolution(res) if refine else res
    res = replace(fine, region_batch=_field_batch(eq, res, fine))
    mn = res.labels(eq.nfp)
    m, n = mn[:, 0], mn[:, 1].astype(float)
    L, R, wall = len(mn), eq.regions, float(res.wall)
    eta = np.asarray(eta)
    if eta.size != (R - 1) * L:
        raise ValueError(f"eta needs (interfaces) x (harmonics) = {R - 1} x {L} entries, not {eta.size}")
    split = lambda a: jnp.asarray(np.stack([np.real(a), np.imag(a)], axis=-1))
    alpha_w = None
    if wall_flux is None:
        if float(outer) != 1.0:
            raise ValueError("outer is the conducting wall behind a resistive wall: it needs wall_flux")
    else:
        check_wall(eq, wall, outer)
        if np.size(wall_flux) != L:
            raise ValueError(f"wall_flux needs one entry per harmonic, {L}, not {np.size(wall_flux)}")
        alpha_w = split(1j * np.asarray(wall_flux).reshape(L) / n)
    key, n0 = _program_key(res), jnp.asarray(float(res.n0))
    coef = _coefficients_jit(eq, key, n0, jnp.asarray(wall), jnp.asarray(float(outer)), split(eta.reshape(R - 1, L)),
                             alpha_w)
    zernike, annuli, rest, behind = (None if a is None else np.asarray(a) for a in coef)

    # entries: region, boundaries of its annular elements, their coefficients and those of the Zernike element
    unit = np.linspace(0, 1, res.elements + 1)
    entries = [(0, axis_edges(res), annuli, zernike)]
    entries += [(i, (wall if i == R - 1 else 1.0) * unit, rest[i - 1], None) for i in range(1, R)]
    if behind is not None:
        entries.append((R - 1, wall + (outer - wall) * unit, behind, None))
    if radii is None:
        radii = [None] * len(entries)
    if len(radii) != len(entries):
        raise ValueError(f"radii needs one array (or None) per entry of the result: {len(entries)}")

    step = np.linspace(0, 1, samples + 1)[1:]
    points = []  # region, radii, alpha and d alpha / dr of every entry
    for k, ((i, edges, coef, zernike), r) in enumerate(zip(entries, radii)):
        if r is None:
            r = np.concatenate([edges[0] * step if zernike is not None else edges[:1]]
                               + [a + (b - a) * step for a, b in zip(edges[:-1], edges[1:])])
        r = np.asarray(r, dtype=float).reshape(-1)
        lo = 0.0 if zernike is not None else edges[0]
        inside = (r >= lo - 1e-12) & (r <= edges[-1] + 1e-12) & ((r > 0) | (zernike is None))  # False for NaN
        if not inside.all():
            raise ValueError(f"radii of entry {k} (region {i}) must lie in "
                             f"{'(' if zernike is not None else '['}{lo:g}, {edges[-1]:g}]")
        points.append((np.full(r.size, i), r, *_alpha(res, m, edges, coef, zernike, r)))
    region, r, alpha, dalpha = (np.concatenate(a) for a in zip(*points))
    Jbt, Jbz = _tangential(eq, key, n0, region, r, alpha, dalpha)
    z = lambda a: a[..., 0] + 1j * a[..., 1]
    P, Jbt, Jbz = -1j * n * z(alpha), z(Jbt), z(Jbz)
    out, start = [], 0
    for (i, *_), (_, r, *_) in zip(entries, points):
        s = slice(start, start + r.size)
        out.append(RegionField(i, r, P[s], Jbt[s], Jbz[s]))
        start += r.size
    return out
