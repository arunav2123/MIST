"""References for the tests of mist2: region blocks of MIST and the exact straight cylinder (helpers, no tests).

MIST. ``mist_blocks`` is the regional part of ``mist.operator._assemble_jit`` with the number of radial steps
as the only static argument: the axis cut and the wall are numbers of one compiled program. It also returns the
face matrices C_t = conv(sJ da B^theta), C_z = conv(sJ da B^zeta). The collocation of MIST is of fourth order in
1 / steps. Its raw blocks are not Hermitian: the diagonal blocks carry -/+ mu sJ [C_t, C_z] / 2 on the inner /
outer face (``commutator_part``); mist2 is the Hermitian part.

Region blocks of an assembled operator. The radial solve of a region does not depend on the one-sided field
harmonics ``bc``, and the blocks of the region are homogeneous in the ``bc`` of its own faces (the map T from
eta to a_theta of degree one, the gauge matrix and the curvature of degree two). With ``bc`` zeroed in every
second region each interface block of H_bend and H_curv therefore holds the block of one region alone;
``region_blocks`` collects them from two assemblies, for ``mist.assemble`` and ``mist2.assemble`` alike.

Exact cylinder. Straight cylinder in the chart (s, theta, z), r = r_in + s width, Jacobian sJ width r. The node
matrices are diagonal in the harmonics: J h^tt = schur / J = sJ width / r, J h^zz = sJ width r, v^a = 0, and on a
face C_t = B_theta(r), C_z = sJ r B_z(r). The chart harmonic (m, n) is the physical harmonic (sJ m, k = n) of
tests/cylinder.py, whose ``region_response`` T gives the exact blocks Hloc[0, e] = r_in T[0, e],
Hloc[1, e] = -r_out T[1, e] (axis region: Hloc[1, 1] = -a T[1, 1]).

Kinetic matrix (``mist2.Resolution.mass_norm = "kinetic"``). A plasma region is filled with incompressible fluid of
density 1 and the displacement of least kinetic energy with n.xi = eta on its faces is the potential flow
xi = grad phi. By Gauss' theorem, with P = J xi^r = sJ da eta on a face and the integrals over the angles as means,

    int |xi|^2 dV = sJ (<P, phi> on the outer face - <P, phi> on the inner face).

MIST: at mu = 0 the radial equations of ``mist.operator`` are those of the potential flow, with the state
(P, b_zeta) = (J xi^r, i n phi). ``mist_kinetic_blocks`` takes the response (P, P) -> (b_zeta, b_zeta) of a region from
MIST's collocation with ``steps`` radial steps and closes it with the flux of the displacement: no element, basis,
node matrix or Schur complement of mist2 enters, only the geometry of ``mist.geometry`` and the truncation to the
window of the radial equations. Its blocks are Hermitian to MIST's radial error and real for a stellarator-symmetric
equilibrium (measured at 112 steps: anti-Hermitian part 3.0e-12 to 4.6e-9, imaginary part at most 3.5e-14).

Exact cylinder: phi = f(r) exp[i(m theta + k z)] with f'' + f' / r - (m^2 / r^2 + k^2) f = 0, f = a I_m(|k| r) +
b K_m(|k| r), and f' = eta on the faces. Since laplace phi = 0, int (f'^2 + (m^2 / r^2 + k^2) f^2) r dr = [r f f']
between the faces: ``cylinder_kinetic``. Neither the sign of m nor that of k enters, so the block is that of both
orientations of the chart.
"""
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special
from scipy.linalg import eigh

import mist as mx
import mist2
from mist import geometry as geo
from mist import operator as mop
from mist2 import operator as op2
from tests import cylinder as cyl

ROOT = Path(__file__).resolve().parents[1]
R0, NFP = 100.0, 100
RADII = np.array([0.7, 1.0, 1.3])
REGIONS = ((0.8, 1.0, 0.0), (-0.6, 1.0, 0.2), (0.0, 0.95, 0.5))  # (mu, c1, c2) of tests/cylinder.Region

# Equilibria of the repository and their harmonic windows: 21 to 35 harmonics, n != 0 in every sector.
CASES = {
    "g3v08": dict(path="tests/data/G3V08L3Fi_compare.h5", n0=-1, m_range=(4, 8), j_range=(-2, 2), grid=48),
    "tokamak": dict(path="examples/free_boundary/tokamak/tokamak_opt.h5", n0=1, m_range=(-10, 10), j_range=(0, 0),
                    grid=64),
    "w7x_vacuum": dict(path="examples/free_boundary/w7x_vacuum/w7x_vacuum_opt.h5", n0=1, m_range=(-3, 3),
                       j_range=(-2, 2), grid=64),
    "ncsx_vac": dict(path="examples/ncsx_vacuum/L2/ncsx_vac_refined.h5", n0=-1, m_range=(-5, 5), j_range=(-1, 1),
                     grid=48),
    "ncsx_p1.00": dict(path="examples/ncsx_finite_beta/runs/p1.00/ncsx_p1.00_refined.h5", n0=-1, m_range=(-5, 5),
                       j_range=(-1, 1), grid=48),
    "cylinder": dict(mirror=False, n0=50, m_range=(-3, 4), j_range=(-1, 1), grid=32),  # Jacobian < 0
    "cylinder_mirror": dict(mirror=True, n0=50, m_range=(-3, 4), j_range=(-1, 1), grid=32),
}
FAST = ("cylinder", "ncsx_p1.00", "tokamak")  # run by default; the other cases are marked slow
STEPS = 112  # radial steps of the MIST reference
CUTS = (1e-2, 1e-3, 1e-4)

# Radial settings of mist2 (keywords of mist2.Resolution besides the window).
SETTINGS = {
    "default": {},
    "accurate": dict(axis_order=6, axis_radius=0.1, axis_elements=3),
    "reference": dict(order=8, axis_order=6, axis_radius=0.03, axis_elements=4),
    "fine": dict(order=8, elements=4),
    "zernike8": dict(axis_order=8),
    "zernike12": dict(axis_order=12),
    "disc0.3": dict(order=8, axis_radius=0.3, axis_elements=2),
    "disc0.03": dict(order=8, axis_radius=0.03, axis_elements=4),
    **{f"cut{c:g}": dict(order=10, axis="cut", axis_radius=c, axis_elements=8) for c in CUTS},  # MIST's closure
    "limit": dict(order=10, axis="cut", axis_radius=1e-7, axis_elements=14),
    "coarse core": dict(axis="cut", axis_radius=1e-2, axis_elements=2),  # element boundaries 1e-2, 1e-1, 1
}


def params(names=tuple(CASES), fast=FAST):
    """pytest parameters of the cases ``names``; those outside ``fast`` are marked slow."""
    return [name if name in fast else pytest.param(name, marks=pytest.mark.slow) for name in names]


def herm(a):
    return (a + np.swapaxes(np.conj(a), -1, -2)) / 2


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@lru_cache(maxsize=None)
def load(name):
    """(equilibrium, window) of a case; the window holds n0, m_range, j_range, grid."""
    case = dict(CASES[name])
    if "mirror" in case:
        regions = [cyl.Region(*g) for g in REGIONS]
        return cyl.torus_equilibrium(RADII, regions, R0, NFP, case.pop("mirror")), case
    path = ROOT / case.pop("path")
    if not path.exists():
        pytest.skip(f"equilibrium {path.relative_to(ROOT)} not present")
    return mx.load_equilibrium(str(path)), case


def mirror_image(eq):
    """Z -> -Z with mu -> -mu: the same plasma in a left-handed chart, sJ = -1 in every region."""
    return eq.replace(rz=eq.rz * jnp.asarray([1.0, 1.0, -1.0, -1.0]), mu=-eq.mu)  # Rbc, Rbs, Zbc, Zbs


def walls(eq):
    """Wall positions of the comparisons: the computational boundary, and halfway for a free boundary."""
    return (1.0, 0.5) if eq.free else (1.0,)


class Blocks(NamedTuple):
    """Region blocks of MIST (raw, complex) and its face matrices; faces (inner, outer)."""

    Hloc: np.ndarray  # (R, 2, 2, L, L) [face, eta]: +B.b da on the inner, -B.b da on the outer face
    Cloc: np.ndarray  # (R, 2, L, L) n.(B.grad)B da, (+inner, -outer)
    Mloc: np.ndarray  # (R, L, L) area matrix of the outer face
    fold: np.ndarray  # (R,) min of min(J) max(J) on the radial nodes
    drive: np.ndarray  # (R, 2, L, L) eta -> P = J b^r on the face
    Ct: np.ndarray  # (R, 2, L, L) conv(sJ da B^theta)
    Cz: np.ndarray  # (R, 2, L, L) conv(sJ da B^zeta)
    sJ: np.ndarray  # (R,) sign of the Jacobian


@partial(jax.jit, static_argnames=("res",))
def _mist_blocks(eq, res, n0, wall, cut):
    R = eq.regions
    sp = mop._spectral(res, eq.nfp, n0)
    theta, zeta, grid = mop._angles(eq, res)
    w = geo.wave(eq, theta, zeta)
    power0, ones = geo.radial_power(eq, 0), geo.radial_power(eq, 1)
    nodes0 = jnp.exp(jnp.log(cut) * (1 - jnp.asarray(np.linspace(0, 1, 2 * res.steps + 1))))  # geomspace(cut, 1)
    axis = mop._region_blocks(eq, sp, grid, theta, zeta, w, nodes0, eq.rz[0], eq.rz[1], power0, eq.mu[0], eq.bc[0],
                              cut, 0.0)
    unit = np.linspace(0, 1, res.steps + 1)
    nodes = jnp.asarray(np.tile(unit, (R - 1, 1))).at[-1].set(wall * jnp.asarray(unit))
    rest = jax.vmap(lambda nd, inner, outer, mu, bc: mop._region_blocks(
        eq, sp, grid, theta, zeta, w, nd, inner, outer, ones, mu, bc, 0.0, 1.0))(
        nodes, eq.rz[1:R], eq.rz[2:], eq.mu[1:R], eq.bc[1:R])

    def face(inner, outer, power, mu, bc_side, r):
        c, dc = geo.coefficients(inner, outer, power, r)
        f = geo.face_from_coefficients(eq, w, c, dc, bc_side)
        s = jnp.sign(f.J)
        C = mop._project(sp, grid, jnp.stack([s * f.da * f.B[:, 0], s * f.da * f.B[:, 1]]))
        drive = mop._face_terms(eq, sp, grid, w, inner, outer, power, mu, bc_side, r)[0]
        return drive, C[0], C[1], jnp.sign(jnp.mean(f.J))

    faces = []
    for side, r0, r in ((0, cut, 0.0), (1, 1.0, 1.0)):
        a = face(eq.rz[0], eq.rz[1], power0, eq.mu[0], eq.bc[0, side], r0)
        b = jax.vmap(lambda inner, outer, mu, bc: face(inner, outer, ones, mu, bc, r))(
            eq.rz[1:R], eq.rz[2:], eq.mu[1:R], eq.bc[1:R, side])
        faces.append([jnp.concatenate([x[None], y]) for x, y in zip(a, b)])
    drive, Ct, Cz = (jnp.stack([faces[0][k], faces[1][k]], axis=1) for k in range(3))
    return tuple(jnp.concatenate([x[None], y]) for x, y in zip(axis, rest)) + (drive, Ct, Cz, faces[1][3])


def mist_blocks(eq, window, steps, wall=1.0, cut=1e-2) -> Blocks:
    """Region blocks of MIST with ``steps`` radial steps, the wall at ``wall`` and the axis cut at ``cut``.

    The inner face of the axis region is taken at r = cut and the outer face of the last region at r = 1;
    neither enters H.
    """
    res = mop._program_key(mx.Resolution(steps=steps, **window))
    out = _mist_blocks(eq, res, jnp.asarray(float(window["n0"])), jnp.asarray(float(wall)), jnp.asarray(float(cut)))
    return Blocks(*(np.asarray(x) for x in out))


def assembled(Hloc, Cloc, Mloc):
    """H, M, H_bend, H_curv from region blocks: the scatter of ``mist.operator._assemble_jit``."""
    R, L = Hloc.shape[0], Hloc.shape[-1]
    N = R - 1
    Hb = np.zeros((N + 2, N + 2, L, L), dtype=Hloc.dtype)
    Cb = np.zeros((N + 2, L, L), dtype=Cloc.dtype)
    for i in range(R):
        for f in range(2):
            Cb[i + f] += Cloc[i, f]
            for e in range(2):
                Hb[i + f, i + e] += Hloc[i, f, e]
    eye = np.eye(N)
    Hc = np.einsum("ab,aij->aibj", eye, Cb[1:N + 1]).reshape(N * L, N * L)
    M = np.einsum("ab,aij->aibj", eye, Mloc[:N]).reshape(N * L, N * L)
    Hbend = Hb[1:N + 1, 1:N + 1].transpose(0, 2, 1, 3).reshape(N * L, N * L)
    return Hbend + Hc, M, Hbend, Hc


def local(Hloc, i):
    """The blocks of region i that enter H, as one matrix: [1, 1] of the axis region, [0, 0] of the last one."""
    R, L = Hloc.shape[0], Hloc.shape[-1]
    if i == 0:
        return Hloc[0, 1, 1]
    if i == R - 1:
        return Hloc[i, 0, 0]
    return Hloc[i].transpose(0, 2, 1, 3).reshape(2 * L, 2 * L)


def commutator_part(mu, sJ, Ct, Cz):
    """Anti-Hermitian part of MIST's raw diagonal blocks Hloc[i, f, f]: -/+ mu sJ [C_t, C_z] / 2, (R, 2, L, L)."""
    side = np.array([-0.5, 0.5])[None, :, None, None]
    return (np.asarray(mu) * sJ)[:, None, None, None] * side * (Ct @ Cz - Cz @ Ct)


def gauge_part(mn, mu, sJ, Ct, Cz):
    """Gauge term of the diagonal blocks in the layout of Hloc, (R, 2, 2, L, L): mu sJ (-G, +G) on the inner / outer
    face with G = -sym(C_t T) and T = -(M N^-1 C_t + C_z)."""
    T = -((mn[:, 0] / mn[:, 1])[:, None] * Ct.real + Cz.real)
    G = -Ct.real @ T
    G = (G + np.swapaxes(G, -1, -2)) / 2
    out = np.zeros(G.shape[:1] + (2, 2) + G.shape[-2:])
    out[:, 0, 0], out[:, 1, 1] = -G[:, 0], G[:, 1]
    return (np.asarray(mu) * sJ)[:, None, None, None, None] * out


def isolate(eq, parity):
    """The equilibrium with the field harmonics zeroed in the regions of the other parity."""
    keep = (np.arange(eq.regions) % 2 == parity).astype(float)
    return eq.replace(bc=eq.bc * jnp.asarray(keep)[:, None, None, None])


def region_blocks(assemble, eq):
    """Hloc (R, 2, 2, L, L) [face, eta] and Cloc (R, 2, L, L) of every region out of ``assemble(eq) -> Operator``.

    Two assemblies, each with the field of every second region zeroed. The entries that do not enter H (inner
    face of the axis region, outer face of the last region) are left zero.
    """
    R, N = eq.regions, eq.regions - 1
    Hloc = Cloc = None
    for parity in (0, 1):
        op = assemble(isolate(eq, parity))
        L = op.H.shape[0] // N
        Hb, Cb = (np.asarray(x).reshape(N, L, N, L).transpose(0, 2, 1, 3) for x in (op.H_bend, op.H_curv))
        if Hloc is None:
            Hloc, Cloc = np.zeros((R, 2, 2, L, L), dtype=Hb.dtype), np.zeros((R, 2, L, L), dtype=Cb.dtype)
        for i in range(parity, R, 2):  # region i lies between the interfaces i - 1 and i (0-based)
            for f in range(2):
                for e in range(2):
                    if 0 <= i - 1 + f < N and 0 <= i - 1 + e < N:
                        Hloc[i, f, e] = Hb[i - 1 + f, i - 1 + e]
                if 0 <= i - 1 + f < N:
                    Cloc[i, f] = Cb[i - 1 + f, i - 1 + f]
    return Hloc, Cloc


class Reference(NamedTuple):
    eq: mx.EquilibriumData
    window: dict
    mn: np.ndarray  # (L, 2) harmonic labels
    blocks: dict  # (wall, cut) -> Blocks


@lru_cache(maxsize=None)
def reference(name, steps=STEPS) -> Reference:
    """MIST blocks of a case for every wall of ``walls`` and every cut of ``CUTS`` (one compilation)."""
    eq, window = load(name)
    blocks = {(wall, cut): mist_blocks(eq, window, steps, wall, cut) for wall in walls(eq) for cut in CUTS}
    return Reference(eq, window, mx.Resolution(**window).labels(eq.nfp), blocks)


@lru_cache(maxsize=None)
def reference_operator(name, wall=1.0, cut=CUTS[-1]):
    """Herm(H), M, H_curv and the eigenvalues of the MIST reference (``STEPS`` steps), in NumPy."""
    b = reference(name).blocks[wall, cut]
    H, M, _, Hc = assembled(b.Hloc, b.Cloc, b.Mloc)
    return herm(H), herm(M), Hc, eigh(herm(H), herm(M), eigvals_only=True)


def resolution(name, setting="default", **kw) -> mist2.Resolution:
    """mist2.Resolution of a case with one of the radial ``SETTINGS``."""
    return mist2.Resolution(**{**load(name)[1], **SETTINGS[setting], **kw})


@lru_cache(maxsize=None)
def operator(name, setting="default", wall=1.0, mass_norm="area") -> mist2.Operator:
    """mist2.assemble of a case."""
    eq = load(name)[0]
    return mist2.assemble(eq, resolution(name, setting, mass_norm=mass_norm), wall=wall if eq.free else None)


@lru_cache(maxsize=None)
def blocks(name, setting="default", wall=1.0):
    """Region blocks (Hloc, Cloc) of mist2 for a case, from two assemblies of isolated regions."""
    eq, res = load(name)[0], resolution(name, setting)
    return region_blocks(lambda e: mist2.assemble(e, res, wall=wall if eq.free else None), eq)


def spectrum(op):
    """Eigenvalues of H on M in NumPy (ascending)."""
    return eigh(herm(np.asarray(op.H)), herm(np.asarray(op.M)), eigvals_only=True)


def cylinder_nodes(m, n, mu, sJ, r, width):
    """Q00, Q10, Q11 (nq, L, L) of the straight cylinder at the radii r (nq,) for the harmonics m, n (L,)."""
    Jtt, Jzz = sJ * width / r[:, None], sJ * width * r[:, None]  # J h^tt = schur / J, J h^zz
    c = (m / n)[None, :]
    D = sJ * (Jzz + c**2 * Jtt)
    Rm = -mu * c * Jtt
    diag = lambda q: q[:, :, None] * np.eye(len(m))
    return diag(sJ * (n[None, :] ** 2 - mu**2) * Jtt + Rm**2 / D), diag(Rm / D), diag(1 / D)


def cylinder_face(m, n, region, sJ, r):
    """Diagonals (L,) of T (eta -> a_theta on the face at radius r) and of the gauge matrix G = -C_t T."""
    Ct, Cz = region.Bth(r), sJ * r * region.Bz(r)
    T = -(m / n * Ct + Cz)
    return T, -Ct * T


def cylinder_exact(m, n, region, sJ, r_in, r_out):
    """Exact Hloc (L, 2, 2) [face, eta] of r_in < r < r_out; r_in = 0 is the axis region (entry [1, 1] only)."""
    out = np.zeros((len(m), 2, 2))
    for l in range(len(m)):
        T = cyl.region_response(int(sJ * m[l]), n[l], region, r_in, r_out, axis=(r_in == 0))
        out[l] = [[r_in * T[0, 0], r_in * T[0, 1]], [-r_out * T[1, 0], -r_out * T[1, 1]]]
    return out


def cylinder_potential(m, k, r_in, r_out):
    """(F, A, f, df) of the two solutions I_m(|k| r), K_m(|k| r), each scaled to one at one face: values F and radial
    derivatives A (2, 2) [face, solution] at (r_in, r_out), and the functions f(r), f'(r) -> (2,) [solution]."""
    am, q = abs(m), abs(k)
    si, sk = special.iv(am, q * r_out), special.kv(am, q * r_in)
    f = lambda r: np.stack([special.iv(am, q * r) / si, special.kv(am, q * r) / sk], axis=-1)
    df = lambda r: q * np.stack([special.ivp(am, q * r) / si, special.kvp(am, q * r) / sk], axis=-1)
    r = np.array([r_in, r_out])
    return f(r), df(r), f, df


def cylinder_kinetic(m, k, r_in, r_out):
    """Exact kinetic block (2, 2) [face, eta] of the harmonic exp[i(m theta + k z)] in r_in < r < r_out per unit
    length: eta' K eta = int |grad phi|^2 r dr of the potential flow with d phi / dr = eta on the two faces,
    K = diag(-r_in, r_out) F A^-1. r_in = 0 is the axis region, entry [1, 1] alone: r I_m / (|k| I_m') at r_out."""
    if r_in == 0:
        am, x = abs(m), abs(k) * r_out
        return np.array([[0.0, 0.0], [0.0, r_out**2 * special.iv(am, x) / (x * special.ivp(am, x))]])
    F, A, _, _ = cylinder_potential(m, k, r_in, r_out)
    return np.diag([-r_in, r_out]) @ F @ np.linalg.inv(A)


def cylinder_kinetic_matrix(m, k, radii, plasma):
    """Exact kinetic matrix (N, N) of one harmonic of the multi-region cylinder per unit length. radii: the N
    interface radii and the wall radius; the first ``plasma`` regions carry fluid (all of them, or all but the
    vacuum region of a free boundary)."""
    N = len(radii) - 1
    rr = np.concatenate([[0.0], radii])
    out = np.zeros((N, N))
    for i in range(plasma):
        K = cylinder_kinetic(m, k, rr[i], rr[i + 1])
        for a, fa in enumerate((i - 1, i)):  # interface (0-based) of the inner and outer face; -1 axis, N wall
            for b, fb in enumerate((i - 1, i)):
                if 0 <= fa < N and 0 <= fb < N:
                    out[fa, fb] += K[a, b]
    return out


@partial(jax.jit, static_argnames=("res",))
def _mist_kinetic(eq, res, n0, cut):
    P = eq.plasma_regions
    sp = mop._spectral(res, eq.nfp, n0)
    theta, zeta, grid = mop._angles(eq, res)
    w = geo.wave(eq, theta, zeta)
    L = sp.dt.shape[0]
    power0, ones = geo.radial_power(eq, 0), geo.radial_power(eq, 1)

    def flux(inner, outer, power, r):
        """conv(sJ da): eta -> P = J xi^r on the face at radius r; and sJ."""
        f = geo.frame(eq, w, *geo.coefficients(inner, outer, power, r))
        J = geo.det3(f)
        da = jnp.linalg.norm(jnp.cross(f[:, 1], f[:, 2]), axis=1)
        return mop._project(sp, grid, jnp.sign(J) * da), jnp.sign(jnp.mean(J))

    def blocks(D, F0, F1, sJ):
        phi = (D / jnp.tile(sp.dz, (2, 1))).reshape(2, L, 2, L)  # phi = b_zeta / (i n) on the faces per unit P
        F = jnp.stack([F0, F1])
        return sJ * jnp.einsum("f,fji,fjek,ekl->feil", jnp.asarray([-1.0, 1.0]), F.conj(), phi, F)

    nodes0 = jnp.exp(jnp.log(cut) * (1 - jnp.asarray(np.linspace(0, 1, 2 * res.steps + 1))))  # geomspace(cut, 1)
    D, _ = mop._region_response(eq, sp, grid, w, nodes0, eq.rz[0], eq.rz[1], power0, 0.0)
    F1, sJ = flux(eq.rz[0], eq.rz[1], power0, 1.0)
    out = blocks(D, jnp.zeros_like(F1), F1, sJ)[None]  # P = 0 on the core
    if P > 1:
        nodes = jnp.asarray(np.linspace(0, 1, res.steps + 1))

        def annulus(inner, outer):
            D, _ = mop._region_response(eq, sp, grid, w, nodes, inner, outer, ones, 0.0)
            return blocks(D, flux(inner, outer, ones, 0.0)[0], *flux(inner, outer, ones, 1.0))

        out = jnp.concatenate([out, jax.vmap(annulus)(eq.rz[1:P], eq.rz[2 : P + 1])])
    return out


def mist_kinetic_blocks(eq, window, steps, cut=CUTS[-1]) -> np.ndarray:
    """Kinetic blocks (P, 2, 2, L, L) [face, eta], complex, of the P plasma regions by the collocation of MIST at
    mu = 0 with ``steps`` radial steps: eta' K eta = int |xi|^2 dV of the potential flow that the normal
    displacements eta of the two faces of a region drive (module docstring). Axis region: a core of radius ``cut``
    that the fluid does not cross, entry [1, 1] alone."""
    res = mop._program_key(mx.Resolution(steps=steps, **window))
    return np.asarray(_mist_kinetic(eq, res, jnp.asarray(float(window["n0"])), jnp.asarray(float(cut))))


def face_major(Kloc, i):
    """Region i of blocks (R, 2, 2, L, L) [face, eta] as one matrix (2L, 2L)."""
    L = Kloc.shape[-1]
    return Kloc[i].transpose(0, 2, 1, 3).reshape(2 * L, 2 * L)


def kinetic_assembled(Kloc, N):
    """Kinetic matrix (N L, N L) of N interfaces from the blocks (P, 2, 2, L, L) of the plasma regions: region i lies
    between the interfaces i - 1 and i (0-based); the coordinate axis and a fixed boundary do not move."""
    L = Kloc.shape[-1]
    M = np.zeros((N, L, N, L), dtype=Kloc.dtype)
    for i in range(Kloc.shape[0]):
        for f in range(2):
            for e in range(2):
                if 0 <= i - 1 + f < N and 0 <= i - 1 + e < N:
                    M[i - 1 + f, :, i - 1 + e, :] += Kloc[i, f, e]
    return M.reshape(N * L, N * L)


class KineticReference(NamedTuple):
    Kloc: np.ndarray  # (P, 2, 2, L, L) real Hermitian part of the blocks of MIST
    M: np.ndarray  # (N L, N L) kinetic matrix assembled from them
    skew: float  # largest anti-Hermitian part of a region block of MIST relative to the block
    imag: float  # largest imaginary part relative to the largest entry


@lru_cache(maxsize=None)
def kinetic_reference(name, steps=STEPS, cut=CUTS[-1]) -> KineticReference:
    """Kinetic blocks and matrix of a case by the collocation of MIST (``mist_kinetic_blocks``)."""
    eq, window = load(name)
    raw = mist_kinetic_blocks(eq, window, steps, cut)
    P, L = raw.shape[0], raw.shape[-1]
    K = np.stack([herm(face_major(raw, i)).real.reshape(2, L, 2, L).transpose(0, 2, 1, 3) for i in range(P)])
    skew = max(float(np.abs(face_major(raw, i) - herm(face_major(raw, i))).max() / np.abs(face_major(raw, i)).max())
               for i in range(P))
    M = kinetic_assembled(K, eq.regions - 1)
    return KineticReference(K, (M + M.T) / 2, skew, float(np.abs(raw.imag).max() / np.abs(raw).max()))


def kinetic_blocks(eq, res, wall=None) -> np.ndarray:
    """Kinetic blocks (R, 2, 2, L, L) [face, eta] of the regions as mist2 scatters them into M: Mloc of
    ``mist2.operator._region_blocks`` (zero in the vacuum region of a free boundary)."""
    key = op2._program_key(res)
    n0 = jnp.asarray(float(res.n0))
    wall = jnp.asarray(float(res.wall if wall is None else wall)) if eq.free else None
    return np.asarray(_kinetic_blocks(eq, key, n0, wall))


@partial(jax.jit, static_argnames=("res",))
def _kinetic_blocks(eq, res, n0, wall):
    return op2._region_blocks(eq, res, n0, wall)[2]
