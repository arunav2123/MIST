"""Interface Hessian of a stepped-pressure (MRxMHD) equilibrium, fixed or free boundary, in JAX.

For a displacement eta of the internal ideal interfaces in one nontrivial Floquet sector
(n mod Nfp != 0), each region responds with a linearized Beltrami field b (constant mu, no
change of mu, flux or helicity, which vanish by field-period symmetry in this sector). With
P = J b^r and D_theta, D_zeta angular derivatives the regional ODE is

    D_theta b_zeta - D_zeta b_theta = mu P
    d_r P      = -D_theta (J b^theta) - D_zeta (J b^zeta)
    d_r b_zeta = D_zeta b_r - mu J b^theta,

with P = d_a(J B^a |grad r| eta) on a displaced face. The normal traction Hessian is

    H eta = [[ B.b ]]  +  [[ n.(B.grad)B ]] eta ,   [[f]] = outer - inner,

where n.(B.grad)B = d_n(p + B^2/2) because p is constant and grad(B^2/2) = (B.grad)B in a
Beltrami region. Finite pressure enters through the equilibrium: the tangential field jumps at
each interface so that [[p + B^2/2]] = 0, which makes [[n.(B.grad)B]] the interface analogue of
the pressure/curvature drive. In this sector the adiabatic dp = -gamma p dV/V vanishes since
dV = 0 for every interface.

Free boundary: the vacuum region between the plasma boundary and the computational boundary is one
more region with mu = 0 and p = 0 (curl b = 0, the same equations), and the plasma boundary one more
interface. The net toroidal and poloidal currents linked by the vacuum region are loop integrals of the
(0, 0) harmonic and do not change in a nontrivial sector. The wall is perfectly conducting: P = J b^r = 0
on it, the condition already used on a fixed boundary. It is the computational boundary or a coordinate
surface inside the vacuum region (``Resolution.wall``); the equilibrium field may cross it, the perturbed
normal flux may not.

``assemble`` returns H = H_bend + H_curv on the area Gram matrix M; the eigenproblem is
H v = lambda M v. lambda is static energy curvature per unit area, not omega^2.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import geometry as geo
from .io import EquilibriumData


@dataclass(frozen=True)
class Resolution:
    """Spectral and radial truncation of the interface operator.

    Harmonics are exp[i(m theta + n zeta)] with m in [m_min, m_max] and n = n0 + j Nfp,
    j in [j_min, j_max]. By default m0 +- band and j in [-band, band].

    wall: free-boundary equilibria only. Position of the perfectly conducting wall as the radial
    coordinate of the vacuum region: 1 is the computational boundary of the equilibrium, smaller values
    the coordinate surface that fraction of the way from the plasma boundary (linear interpolation in
    R, Z at fixed angles, as SPEC/SPECTRE do).
    """

    m0: int = 6
    n0: int = -1
    band: int = 3
    steps: int = 14
    grid: int = 48
    cut: float = 0.01
    m_range: tuple | None = None
    j_range: tuple | None = None
    wall: float = 1.0

    def labels(self, nfp: int) -> np.ndarray:
        mlo, mhi = self.m_range if self.m_range else (self.m0 - self.band, self.m0 + self.band)
        jlo, jhi = self.j_range if self.j_range else (-self.band, self.band)
        m, j = np.array([(m, j) for m in range(mlo, mhi + 1) for j in range(jlo, jhi + 1)]).T
        return np.column_stack([m, self.n0 + j * nfp])

    def check(self, eq: EquilibriumData):
        mn = self.labels(eq.nfp)
        if self.n0 % eq.nfp == 0 and not (eq.axisymmetric and np.all(mn[:, 1] != 0)):
            # n = 0 mod Nfp: volumes, fluxes and helicities change and the elimination divides by n.
            # In an axisymmetric equilibrium toroidal mode numbers decouple, so n != 0 is enough.
            raise ValueError("this elimination requires a nontrivial Floquet sector (n0 mod Nfp != 0), "
                             "or toroidal mode numbers n != 0 in an axisymmetric equilibrium")
        if not 0 < self.cut < 1 or self.steps < 2:
            raise ValueError("invalid core cutoff or radial steps")
        if not 0 < self.wall <= 1:
            raise ValueError("wall must lie in (0, 1]: radial coordinate of the vacuum region")
        if self.wall != 1 and not eq.free:
            raise ValueError("wall applies to free-boundary equilibria (the fixed boundary is the wall)")
        dm = np.ptp(mn[:, 0])
        dj = np.ptp((mn[:, 1] - self.n0) // eq.nfp)
        if self.grid <= 2 * max(dm, dj):
            raise ValueError("angular quadrature aliases matrix differences: increase grid")
        if self.grid < eq.min_grid():
            raise ValueError("angular grid aliases equilibrium harmonics")


class Operator(NamedTuple):
    H: jnp.ndarray  # full Hessian (N L, N L), complex
    M: jnp.ndarray  # area Gram matrix
    H_bend: jnp.ndarray  # magnetic (field-line bending + compression) response [[B.b]]
    H_curv: jnp.ndarray  # block-diagonal [[n.(B.grad)B]] term
    mn: np.ndarray  # (L, 2) harmonic labels (m, n)


class _Spectral(NamedTuple):
    dm: np.ndarray  # (Lm, Lm) differences of the poloidal mode numbers of the window
    dj: np.ndarray  # (Lj, Lj) differences of the toroidal indices j
    dt: jnp.ndarray  # (L,1) i m
    dz: jnp.ndarray  # (L,1) i n


def _spectral(res: Resolution, nfp: int, n0=None) -> _Spectral:
    """n0: toroidal mode number of the window as a (possibly traced) scalar; None takes res.n0.

    Only the toroidal derivative i n depends on n0: the convolution indices are differences of labels.
    The window is the product of a range of m and a range of j (m-major), so the differences are kept
    per factor: two small tables instead of two L x L ones.
    """
    mn = res.labels(nfp)
    m, n = mn.T
    j = (n - res.n0) // nfp
    dz = jnp.asarray(1j * n[:, None]) if n0 is None else (1j * (n0 + jnp.asarray(j * nfp, dtype=float)))[:, None]
    mu, ju = np.unique(m), np.unique(j)
    return _Spectral(mu[:, None] - mu, ju[:, None] - ju, jnp.asarray(1j * m[:, None]), dz)


def _angles(eq: EquilibriumData, res: Resolution):
    """Angular quadrature points and the grid shape (n_theta, n_zeta).

    Nothing depends on zeta in an axisymmetric equilibrium, so one toroidal point is exact there and the
    work per radial node drops by a factor ``grid``.
    """
    if eq.axisymmetric:
        return jnp.asarray(2 * np.pi * np.arange(res.grid) / res.grid), jnp.zeros(res.grid), (res.grid, 1)
    theta, zeta = geo.angle_grid(eq.nfp, res.grid)
    return theta, zeta, (res.grid, res.grid)


def _project(sp: _Spectral, grid, a):
    """Convolution matrices of grid functions a (..., n_theta*n_zeta) in the Floquet basis.

    grid: (n_theta, n_zeta), or one integer for a square grid.
    """
    nt, nz = (grid, grid) if isinstance(grid, int) else grid
    F = jnp.fft.fft2(a.reshape(a.shape[:-1] + (nt, nz))) / (nt * nz)
    if nz == 1:  # zeta-independent functions couple equal toroidal mode numbers only
        out = F[..., sp.dm % nt, 0][..., :, None, :, None] * (sp.dj == 0)[None, :, None, :]
    else:
        out = F[..., (sp.dm % nt)[:, None, :, None], (sp.dj % nz)[None, :, None, :]]
    L = sp.dt.shape[0]
    return out.reshape(out.shape[:-4] + (L, L))  # [m, j, m', j'] -> [harmonic, harmonic']


def _region_matrix(eq, sp, grid, w, inner, outer, power, mu, r):
    """Radial ODE matrix A(r): d/dr (P, b_zeta) = A (P, b_zeta)."""
    return _region_ops(eq, sp, grid, w, inner, outer, power, mu, r)[:2]


def _region_ops(eq, sp, grid, w, inner, outer, power, mu, r):
    """A(r), the fold indicator, and the maps state -> J b^theta, J b^zeta at radius r."""
    c, dc = geo.coefficients(inner, outer, power, r)
    f = geo.frame(eq, w, c, dc)
    J = geo.det3(f)
    g = jnp.einsum("pai,pbi->pab", f, f)
    iv = geo.inv2(g[:, 1:, 1:])
    v = jnp.einsum("pab,pb->pa", iv, g[:, 1:, 0])
    schur = g[:, 0, 0] - jnp.sum(v * g[:, 1:, 0], axis=1)
    funcs = jnp.stack(
        [J * iv[:, 0, 0], J * iv[:, 0, 1], v[:, 0], J * iv[:, 1, 0], J * iv[:, 1, 1], v[:, 1], schur / J]
    )
    Pj = _project(sp, grid, funcs)
    # On the state (P, b_zeta): J b^theta = (D_theta b_zeta - mu P) / D_zeta, so every map below is a
    # pair of blocks whose columns are scaled by c1 = -mu / (i n) and c2 = m / n.
    c1, c2 = (-mu / sp.dz).T, (sp.dt / sp.dz).T
    flux = [jnp.hstack([Pj[3 * a] * c1 - Pj[3 * a + 2], Pj[3 * a] * c2 + Pj[3 * a + 1]]) for a in range(2)]
    br = jnp.hstack([Pj[6] + Pj[2] * c1, Pj[2] * c2 + Pj[5]])
    A = jnp.vstack([-sp.dt * flux[0] - sp.dz * flux[1], sp.dz * br - mu * flux[0]])
    return A, jnp.min(J) * jnp.max(J), flux[0], flux[1]


def _segment_blocks(A_nodes, A_mid, nodes):
    """Fourth-order Lobatto (Hermite-Simpson) relation Lb x_k + Rb x_{k+1} = 0 of every radial segment."""
    s = A_nodes.shape[1]
    dx = jnp.diff(nodes)[:, None, None]
    I = jnp.eye(s)
    Al, Ar = A_nodes[:-1], A_nodes[1:]
    Lb = -I - dx / 6 * (Al + 2 * A_mid + dx / 2 * (A_mid @ Al))
    Rb = I - dx / 6 * (Ar + 2 * A_mid - dx / 2 * (A_mid @ Ar))
    return Lb, Rb


def _merge(Da, Db):
    """Response of two adjacent radial intervals from their responses: the shared P is eliminated."""
    nb = Da.shape[0] // 2
    a00, a01, a10, a11 = Da[:nb, :nb], Da[:nb, nb:], Da[nb:, :nb], Da[nb:, nb:]
    b00, b01, b10, b11 = Db[:nb, :nb], Db[:nb, nb:], Db[nb:, :nb], Db[nb:, nb:]
    X = jnp.linalg.solve(a11 - b00, jnp.hstack([-a10, b01]))  # shared P from the two outer P
    X0, X1 = X[:, :nb], X[:, nb:]
    return jnp.block([[a00 + a01 @ X0, a01 @ X1], [b10 @ X0, b11 + b10 @ X1]])


def _response(A_nodes, A_mid, nodes):
    """Response D: (P_first, P_last) -> (b_first, b_last) of the radial interval covered by the nodes.

    Fourth-order Lobatto (Hermite-Simpson) collocation. Each segment is reduced to its own response;
    adjacent intervals are then merged pairwise (continuity of b_zeta) until one response of the whole
    interval is left. The work is linear in the number of segments and every level of the tree is one
    batched solve.
    """
    Lb, Rb = _segment_blocks(A_nodes, A_mid, nodes)
    nb = A_nodes.shape[1] // 2
    D = jnp.linalg.solve(
        jnp.concatenate([Lb[:, :, nb:], Rb[:, :, nb:]], axis=2), -jnp.concatenate([Lb[:, :, :nb], Rb[:, :, :nb]], axis=2)
    )
    while D.shape[0] > 1:
        pairs = D.shape[0] // 2
        merged = jax.vmap(_merge)(D[0 : 2 * pairs : 2], D[1 : 2 * pairs : 2])
        D = jnp.concatenate([merged, D[2 * pairs :]])
    return D[0]


def _end_states(D, rhs_first, rhs_last):
    """(P, b_zeta) at the first and the last node for P prescribed at both ends, one column each."""
    nb = D.shape[0] // 2
    b0 = D[:nb, :nb] @ rhs_first + D[:nb, nb:] @ rhs_last
    b1 = D[nb:, :nb] @ rhs_first + D[nb:, nb:] @ rhs_last
    return jnp.concatenate([rhs_first, b0]), jnp.concatenate([rhs_last, b1])


def _collocation_solve(A_nodes, A_mid, nodes, rhs_first, rhs_last):
    """Two-point solve with P prescribed at both ends: the states at the first and last node."""
    return _end_states(_response(A_nodes, A_mid, nodes), rhs_first, rhs_last)


def _collocation_states(A_nodes, A_mid, nodes, rhs_first, rhs_last):
    """The same problem as one dense solve, returning the states at every node: (K, 2 L, columns)."""
    K, s, _ = A_nodes.shape
    nb = s // 2
    nseg = K - 1
    Lb, Rb = _segment_blocks(A_nodes, A_mid, nodes)
    a = np.arange(nseg)
    top = jnp.zeros((nseg, s, K, s), dtype=Lb.dtype)
    top = top.at[a, :, a, :].set(Lb).at[a, :, a + 1, :].set(Rb)
    bottom = np.zeros((s, K, s))
    bottom[np.arange(nb), 0, np.arange(nb)] = 1.0
    bottom[nb + np.arange(nb), K - 1, np.arange(nb)] = 1.0
    big = jnp.concatenate([top.reshape(nseg * s, K * s), jnp.asarray(bottom).reshape(s, K * s)])
    ncol = rhs_first.shape[1]
    rhs = jnp.concatenate([jnp.zeros((nseg * s, ncol), dtype=complex), rhs_first, rhs_last])
    return jnp.linalg.solve(big, rhs).reshape(K, s, ncol)


def _face_terms(eq, sp, grid, w, inner, outer, power, mu, bc_side, r):
    """Operators of one face of a region at radial coordinate r, with the one-sided field bc_side.

    drive: eta -> P on the displaced face; W: state (P, b_zeta) -> B.b da; curv: n.(B.grad)B da; area: da.
    """
    c, dc = geo.coefficients(inner, outer, power, r)
    f = geo.face_from_coefficients(eq, w, c, dc, bc_side)
    sJ = jnp.sign(f.J)
    drive = sp.dt * _project(sp, grid, sJ * f.da * f.B[:, 0]) + sp.dz * _project(sp, grid, sJ * f.da * f.B[:, 1])
    Pt, Pz = _project(sp, grid, jnp.stack([f.da * f.B[:, 0], f.da * f.B[:, 1]]))
    W = jnp.hstack([Pt * (-mu / sp.dz).T, Pt * (sp.dt / sp.dz).T + Pz])  # B.b da on the state (P, b_zeta)
    curv = _project(sp, grid, f.da * f.grad)
    area = _project(sp, grid, f.da)
    return drive, W, curv, area


def _region_response(eq, sp, grid, w, nodes, inner, outer, power, mu):
    """Response of the radial interval covered by ``nodes`` in one region, and its fold indicator."""
    mids = (nodes[1:] + nodes[:-1]) / 2
    fn = lambda r: _region_matrix(eq, sp, grid, w, inner, outer, power, mu, r)
    A_nodes, s1 = jax.vmap(fn)(nodes)
    A_mid, s2 = jax.vmap(fn)(mids)
    return _response(A_nodes, A_mid, nodes), jnp.minimum(jnp.min(s1), jnp.min(s2))


def _region_close(eq, sp, grid, w, D, inner, outer, power, mu, bc, inner_r, inner_active):
    """Local Hessian blocks of one region from its radial response D.

    Returns Hloc (2, 2, L, L) [face, eta] for faces (inner, outer), Cloc (2, L, L) and Mloc (L, L).
    """
    L = sp.dt.shape[0]
    face_terms = lambda r, side: _face_terms(eq, sp, grid, w, inner, outer, power, mu, bc[side], r)
    d0, W0, c0, _ = face_terms(inner_r, 0)
    d1, W1, c1, a1 = face_terms(1.0, 1)
    d0 = d0 * inner_active
    zero = jnp.zeros((L, L), dtype=complex)
    rhs_first = jnp.hstack([d0, zero])
    rhs_last = jnp.hstack([zero, d1])
    y0, y1 = _end_states(D, rhs_first, rhs_last)
    H00, H01 = W0 @ y0[:, :L], W0 @ y0[:, L:]
    H10, H11 = W1 @ y1[:, :L], W1 @ y1[:, L:]
    Hloc = jnp.stack([jnp.stack([H00, H01]), -jnp.stack([H10, H11])])
    Cloc = jnp.stack([c0, -c1])
    return Hloc, Cloc, a1


def _region_blocks(eq, sp, grid, theta, zeta, w, nodes, inner, outer, power, mu, bc, inner_r, inner_active):
    """Local Hessian blocks of one region.

    Returns Hloc (2, 2, L, L) [face, eta] for faces (inner, outer), Cloc (2, L, L), Mloc (L, L),
    and the minimum Jacobian sign product (positive if the region is not folded).
    """
    D, fold = _region_response(eq, sp, grid, w, nodes, inner, outer, power, mu)
    Hloc, Cloc, a1 = _region_close(eq, sp, grid, w, D, inner, outer, power, mu, bc, inner_r, inner_active)
    return Hloc, Cloc, a1, fold


def _program_key(res: Resolution) -> Resolution:
    """The part of a resolution that shapes the compiled program: everything but n0 and wall, which
    enter as numbers. Calculations that differ only in those two share one compilation."""
    return replace(res, n0=0, wall=1.0)


def _mode_labels(res: Resolution, nfp: int, n0):
    """(L, 2) labels (m, n); a JAX array if the mode number is given as an array."""
    if n0 is None:
        return res.labels(nfp)
    mn = res.labels(nfp)
    j = (mn[:, 1] - res.n0) // nfp
    return jnp.stack([jnp.asarray(mn[:, 0], dtype=float), n0 + jnp.asarray(j * nfp, dtype=float)], axis=1)


def assemble(eq: EquilibriumData, res: Resolution, n0=None, wall=None) -> Operator:
    """Assemble the interface Hessian H = H_bend + H_curv and the area matrix M.

    n0, wall: optional values in place of res.n0 and res.wall. They may be JAX arrays, so the function
    can be mapped over them (``jax.vmap``) or differentiated with respect to the wall position. The
    guards of ``Resolution.check`` are the caller's in that case.

    The toroidal mode number and the wall position are numbers of the compiled program, not part of
    it: changing them does not recompile.
    """
    a = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    b = jnp.asarray(res.wall if wall is None else wall, dtype=float) if eq.free else None
    H, M, Hbend, Cfull = _assemble_jit(eq, _program_key(res), a, b)
    return Operator(H, M, Hbend, Cfull, _mode_labels(res, eq.nfp, n0))


@partial(jax.jit, static_argnames=("res",))
def _assemble_jit(eq: EquilibriumData, res: Resolution, n0, wall):
    nfp, R = eq.nfp, eq.regions
    N = R - 1
    sp = _spectral(res, nfp, n0)
    L = sp.dt.shape[0]
    theta, zeta, grid = _angles(eq, res)
    w = geo.wave(eq, theta, zeta)

    # Axis region: geometric radial nodes from the conducting cutoff, P = 0 there.
    nodes0 = jnp.asarray(np.geomspace(res.cut, 1, 2 * res.steps + 1))
    blocks = [
        _region_blocks(
            eq, sp, grid, theta, zeta, w, nodes0, eq.rz[0], eq.rz[1], geo.radial_power(eq, 0),
            eq.mu[0], eq.bc[0], res.cut, 0.0,
        )
    ]
    if R > 1:
        # Outer end of the radial integration: 1, except in the vacuum region of a free-boundary
        # equilibrium, where the conducting wall may sit inside the region (res.wall). The normal
        # perturbed field vanishes there (P = 0), as on a fixed boundary.
        unit = np.linspace(0, 1, res.steps + 1)
        nodes = jnp.asarray(np.tile(unit, (R - 1, 1)))
        if eq.free:
            nodes = nodes.at[-1].set(wall * jnp.asarray(unit))
        ones = geo.radial_power(eq, 1)
        vm = jax.vmap(
            lambda nd, inner, outer, mu, bc: _region_blocks(
                eq, sp, grid, theta, zeta, w, nd, inner, outer, ones, mu, bc, 0.0, 1.0
            )
        )
        blocks.append(vm(nodes, eq.rz[1:R], eq.rz[2 : R + 1], eq.mu[1:R], eq.bc[1:R]))
    Hloc = jnp.concatenate([blocks[0][0][None]] + ([blocks[1][0]] if R > 1 else []))
    Cloc = jnp.concatenate([blocks[0][1][None]] + ([blocks[1][1]] if R > 1 else []))
    Mloc = jnp.concatenate([blocks[0][2][None]] + ([blocks[1][2]] if R > 1 else []))

    # Padded block indices: 0 = core cutoff, 1..N = interfaces, N+1 = fixed outer wall.
    reg = np.arange(R)
    face_idx = np.stack([reg, reg + 1], 1)  # (R, 2): inner, outer face of each region
    fi = np.repeat(face_idx, 2, axis=1).reshape(R, 2, 2)  # [region, face, eta] -> face index
    ei = np.tile(face_idx, (1, 2)).reshape(R, 2, 2)  # -> eta index
    Hb = jnp.zeros((N + 2, N + 2, L, L), dtype=complex)
    Hb = Hb.at[fi.ravel(), ei.ravel()].add(Hloc.reshape(-1, L, L))
    Cb = jnp.zeros((N + 2, L, L), dtype=complex)
    Cb = Cb.at[face_idx.ravel()].add(Cloc.reshape(-1, L, L))
    Hb, Cb = Hb[1 : N + 1, 1 : N + 1], Cb[1 : N + 1]
    eye = jnp.eye(N)
    Cfull = jnp.einsum("ab,aij->aibj", eye, Cb).reshape(N * L, N * L)
    Mfull = jnp.einsum("ab,aij->aibj", eye, Mloc[:N]).reshape(N * L, N * L)
    Hbend = Hb.transpose(0, 2, 1, 3).reshape(N * L, N * L)
    return Hbend + Cfull, Mfull, Hbend, Cfull


class WallBlocks(NamedTuple):
    """Coupling of a thin wall inside the vacuum region to the plasma boundary (all (L, L), complex)."""

    H_bw: jnp.ndarray  # B.b da on the plasma boundary per unit normal flux P_w through the wall
    H_wb: jnp.ndarray  # wall row: -sign(J) [[phi]] per unit displacement of the plasma boundary
    H_ww: jnp.ndarray  # wall row per unit P_w: vacuum energy of the flux through the wall
    stiffness: jnp.ndarray  # surface Laplacian of the wall, int grad_s(psi)* . grad_s(kappa) dS / (2 pi)^2


def wall_blocks(eq: EquilibriumData, res: Resolution, outer: float = 1.0, n0=None, wall=None) -> WallBlocks:
    """Vacuum response with the normal flux P_w = J b^r through the surface s = res.wall left free.

    The vacuum region is split at s = res.wall; beyond it the vacuum extends to a perfectly conducting
    wall at s = outer. In vacuum b = grad(phi) and phi = b_zeta / (i n) harmonic by harmonic. The first
    variation of the vacuum energy with respect to P_w is -sign(J) [[phi]] (outer minus inner side), so
    the three blocks extend the interface Hessian to the unknowns (eta, P_w): the extended matrix is
    Hermitian, and eliminating P_w returns the Hessian with the conducting wall at s = outer.

    n0, wall: optional values in place of res.n0 and res.wall, as in ``assemble``; neither recompiles.
    """
    a = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    b = jnp.asarray(res.wall if wall is None else wall, dtype=float)
    return _wall_blocks_jit(eq, _program_key(res), float(outer), a, b)


@partial(jax.jit, static_argnames=("res", "outer"))
def _wall_blocks_jit(eq: EquilibriumData, res: Resolution, outer: float, n0, wall) -> WallBlocks:
    i = eq.regions - 1
    sp = _spectral(res, eq.nfp, n0)
    unit = np.linspace(0, 1, res.steps + 1)
    L = sp.dt.shape[0]
    theta, zeta, grid = _angles(eq, res)
    w = geo.wave(eq, theta, zeta)
    inner, outer_rz, mu, power = eq.rz[i], eq.rz[i + 1], eq.mu[i], geo.radial_power(eq, i)
    fn = lambda r: _region_matrix(eq, sp, grid, w, inner, outer_rz, power, mu, r)[0]

    def solve(a, b, rhs_first, rhs_last):
        nodes = a + (b - a) * jnp.asarray(unit)
        mids = (nodes[1:] + nodes[:-1]) / 2
        return _collocation_solve(jax.vmap(fn)(nodes), jax.vmap(fn)(mids), nodes, rhs_first, rhs_last)

    I = jnp.eye(L, dtype=complex)
    zero = jnp.zeros((L, L), dtype=complex)
    d0, W0, _, _ = _face_terms(eq, sp, grid, w, inner, outer_rz, power, mu, eq.bc[i, 0], 0.0)
    # Plasma boundary to the wall: columns (eta, P_w). Wall to the outer conductor: columns P_w.
    y0, yw = solve(0.0, wall, jnp.hstack([d0, zero]), jnp.hstack([zero, I]))
    yp, _ = solve(wall, outer, I, zero)
    phi_in = yw[L:] / sp.dz
    phi_out = yp[L:] / sp.dz

    c, dc = geo.coefficients(inner, outer_rz, power, wall)
    f = geo.frame(eq, w, c, dc)
    sJ = jnp.sign(jnp.mean(geo.det3(f)))
    a = f[:, 1:]
    metric = jnp.einsum("pai,pbi->pab", a, a)
    inv = geo.inv2(metric)
    da = jnp.sqrt(metric[:, 0, 0] * metric[:, 1, 1] - metric[:, 0, 1] ** 2)
    Ctt, Ctz, Czz = _project(sp, grid, jnp.stack([da * inv[:, 0, 0], da * inv[:, 0, 1], da * inv[:, 1, 1]]))
    dt, dz = sp.dt, sp.dz
    stiff = dt.conj() * Ctt * dt.T + dt.conj() * Ctz * dz.T + dz.conj() * Ctz * dt.T + dz.conj() * Czz * dz.T
    return WallBlocks(W0 @ y0[:, L:], sJ * phi_in[:, :L], -sJ * (phi_out - phi_in[:, L:]), stiff)


def fold_check(eq: EquilibriumData, res: Resolution) -> np.ndarray:
    """Minimum of min(J)*max(J) on the collocation nodes of each region (must be positive)."""
    sp = _spectral(res, eq.nfp)
    theta, zeta = geo.angle_grid(eq.nfp, res.grid)
    w = geo.wave(eq, theta, zeta)
    out = []
    for i in range(eq.regions):
        end = res.wall if eq.free and i == eq.regions - 1 else 1.0
        nodes = np.geomspace(res.cut, 1, 2 * res.steps + 1) if i == 0 else np.linspace(0, end, res.steps + 1)
        vals = [
            _region_matrix(eq, sp, res.grid, w, eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), eq.mu[i], r)[1]
            for r in nodes
        ]
        out.append(float(min(vals)))
    return np.array(out)
