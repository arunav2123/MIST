"""Kinetic mass matrix of mist2 (``Resolution.mass_norm = "kinetic"``) on the dense route, ``mist2.assemble``.

v' M v is the sum over the plasma regions of int |xi|^2 dV, the integrals over the angles as means, for incompressible
fluid of density 1 that the normal displacement eta of the interfaces drives: the potential flow of every region.
References that share no element, basis, node matrix or Schur complement with mist2:

  exact cylinder     modified Bessel functions (``ref.cylinder_kinetic``): the elements alone, and the assembled
                     matrix on a torus of major radius 1e2 to 1e4;
  MIST               its collocation solver at mu = 0 with the flux of the displacement as boundary data
                     (``ref.mist_kinetic_blocks``), region by region on the reference equilibria;
  rigid shift        of a free-boundary plasma, a potential flow known in closed form: v' M v is twice the volume;
  Alfven wave        of a uniform field, H = k^2 B^2 M: the eigenvalue is omega^2 and omega tau_A = |n|;
  short wavelength   da (coth(|k| d_-) + coth(|k| d_+)) / |k|, the inertia of ``mist.ballooning``.

Then the identities of the matrix (symmetry, block-tridiagonal form, the vacuum region and the fixed boundary, as
many negative eigenvalues as with the area matrix), its radial convergence, its derivatives, the option and the
command line. The block route (``mist2.blocks``) is not tested here.
"""
from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, special
from scipy.linalg import eigh

import mist2
from mist import geometry as geo
from mist import mrxbalo
from mist.ballooning import _coth_gap
from mist2 import cli, element, radial, region, sensitivity
from mist2 import operator as op2
from mist2.wall import resistive_wall
from tests import cylinder as cyl
from tests import mist2_reference as ref

herm, rel = ref.herm, ref.rel
Region = cyl.Region
NFP = ref.NFP
FREE_RADII = np.array([0.7, 1.0, 1.6])  # two interfaces (the second is the plasma boundary), then the wall
REGIONS = [Region(*g) for g in ref.REGIONS]  # mu = 0.8, -0.6, 0; the last one is the vacuum region of a free boundary
# annulus 0.6 < r < 1.1 and axis region r < 0.9: the harmonics of tests/test_mist2_elements.py
M_ANN, N_ANN = (x.ravel().astype(float)
                for x in np.meshgrid([-7, -2, -1, 0, 1, 3, 12], [-2.0, 0.5, 1.45], indexing="ij"))
M_AXIS = np.repeat([0, 1, -1, 2, -2, 3, -3, 6, -6, 12, -12, 20, -20, 40, -40], 2).astype(float)
N_AXIS = np.tile([0.3, -1.5], len(M_AXIS) // 2)
TORUS = dict(m_range=(-3, 4), j_range=(0, 0), grid=32)
AXIAL = (0.5, -2.0, 1.45)  # axial wavenumbers k = n / R0 of the harmonics on the torus
NEGATIVE = {"tokamak": 2, "cylinder": 2, "cylinder_mirror": 2}  # negative eigenvalues of H (measured); else none


def kinetic(name, setting="default", wall=1.0):
    """mist2.assemble of a case with the kinetic matrix."""
    return ref.operator(name, setting, wall, "kinetic")


def sym(a):
    return (a + a.T) / 2


def stiffness(*arrays):
    """``element.stiffness`` of NumPy arrays (Q00, Q10, Q11, A, dA, wq)."""
    return element.stiffness(*map(jnp.asarray, arrays))


def annulus(m, n, sJ, r_in, r_out, E, p, q):
    """Kloc (2, 2, L, L) of ``region.kinetic_blocks`` for the annulus of the straight cylinder: E elements of degree
    p with q Gauss points, the node matrices of ``ref.cylinder_nodes`` at mu = 0 and da = r."""
    x, wx = radial.gauss(q)
    phi, dphi = radial.lobatto(p, x)
    L, width, h = len(m), r_out - r_in, 1.0 / E
    S = []
    for e in range(E):
        Q = ref.cylinder_nodes(m, n, 0.0, sJ, r_in + h * (e + (x + 1) / 2) * width, width)
        S.append(element.condense(stiffness(*Q, phi, dphi * 2 / h, wx * h / 2), 2 * L, True))
    eye = jnp.eye(L)
    return np.asarray(region.kinetic_blocks(jnp.asarray(n), element.chain(jnp.stack(S)), r_in * eye, r_out * eye))


def axis(m, n, sJ, a, N):
    """Kloc (2, 2, L, L) of the axis region r < a with one Zernike element of N interior functions."""
    L = len(m)
    rho, wq = radial.axis_rule(N, int(np.abs(m).max()))
    A, dA = radial.zernike(m, N, rho)
    Q = ref.cylinder_nodes(m, n, 0.0, sJ, a * rho, a)
    S0 = jnp.zeros((2 * L, 2 * L)).at[L:, L:].set(element.condense(stiffness(*Q, A, dA, wq), L, False))
    return np.asarray(region.kinetic_blocks(jnp.asarray(n), S0, jnp.zeros((L, L)), a * jnp.eye(L)))


def by_harmonic(K):
    """(L, 2, 2) [face, eta] of every harmonic out of blocks (2, 2, L, L), and the largest entry that couples two
    harmonics."""
    d = np.arange(K.shape[-1])
    rest = K.copy()
    rest[:, :, d, d] = 0.0
    return K[:, :, d, d].transpose(2, 0, 1), float(np.abs(rest).max())


def worst(K, exact):
    """Largest error of a harmonic, relative to the largest entry of its exact 2 x 2 block."""
    return float((np.abs(by_harmonic(K)[0] - exact).max(axis=(1, 2)) / np.abs(exact).max(axis=(1, 2))).max())


def test_closed_form_is_the_kinetic_energy_of_the_potential_flow():
    """Identity. ``ref.cylinder_kinetic`` against int (f'^2 + (m^2 / r^2 + k^2) f^2) r dr of the flow with f' = eta
    on the faces, by adaptive quadrature: measured 1.4e-15 on 0.6 < r < 1.1 and 1.1e-15 in the axis region r < 0.9.
    The 2 x 2 block of a harmonic is symmetric and positive definite, and its off-diagonal entry is negative (two
    faces that move the same way carry the fluid between them). For k -> 0 it is the block of f = a r^m + b r^-m,
    with x = m ln(r_out / r_in): diag(r_in^2, r_out^2) coth(x) / m and -r_in r_out / (m sinh(x)); axis region
    a^2 / m (measured at k = 1e-4: 5.8e-10 and 3.4e-10, the terms of order k^2)."""
    rng = np.random.default_rng(0)
    error = 0.0
    for m, k in [(0, 0.5), (1, -2.0), (3, 1.45), (12, 0.5), (-7, -2.0)]:
        K = ref.cylinder_kinetic(m, k, 0.6, 1.1)
        _, A, f, df = ref.cylinder_potential(m, k, 0.6, 1.1)
        assert abs(K[0, 1] - K[1, 0]) < 1e-14 * np.abs(K).max() and K[0, 1] < 0 < np.linalg.eigvalsh(herm(K)).min()
        for _ in range(3):
            eta = rng.standard_normal(2)
            c = np.linalg.solve(A, eta)
            density = lambda r: ((df(r) @ c) ** 2 + (m * m / r**2 + k * k) * (f(r) @ c) ** 2) * r
            energy = integrate.quad(density, 0.6, 1.1, epsabs=0, epsrel=1e-13, limit=400)[0]
            error = max(error, abs(eta @ K @ eta / energy - 1))
    assert error < 1e-12
    error = 0.0
    for m, k in [(0, 0.3), (1, -1.5), (20, 0.3)]:  # f = I_m(|k| r) / (|k| I_m'(|k| a)), f'(a) = 1
        q, norm = abs(k), abs(k) * special.ivp(m, abs(k) * 0.9)
        density = lambda r: ((q * special.ivp(m, q * r)) ** 2 + (m * m / r**2 + k * k) * special.iv(m, q * r) ** 2) * r
        energy = integrate.quad(density, 0, 0.9, epsabs=0, epsrel=1e-13, limit=400)[0] / norm**2
        error = max(error, abs(ref.cylinder_kinetic(m, k, 0.0, 0.9)[1, 1] / energy - 1))
    assert error < 1e-12
    m, r0, r1 = 3, 0.6, 1.1
    x = m * np.log(r1 / r0)
    plane = np.array([[r0**2 / np.tanh(x), -r0 * r1 / np.sinh(x)], [-r0 * r1 / np.sinh(x), r1**2 / np.tanh(x)]]) / m
    assert np.abs(ref.cylinder_kinetic(m, 1e-4, r0, r1) - plane).max() < 1e-8 * plane.max()
    assert abs(ref.cylinder_kinetic(m, 1e-4, 0.0, 0.9)[1, 1] / (0.81 / m) - 1) < 1e-8


@pytest.mark.parametrize("sJ", [1.0, -1.0])
def test_annular_elements_match_the_exact_potential_flow(sJ):
    """Annulus 0.6 < r < 1.1, |m| <= 12, k = -2, 0.5, 1.45, both orientations; harmonics do not couple. Measured:
    (E, p, q) = (4, 12, 12) 7.9e-16; the default (2, 6, 6) 1.4e-8; (4, 6, 6) 2.2e-11; (2, 8, 8) 3.1e-11; (1, 6, 6)
    3.1e-5."""
    exact = np.stack([ref.cylinder_kinetic(m, k, 0.6, 1.1) for m, k in zip(M_ANN, N_ANN)])
    K = annulus(M_ANN, N_ANN, sJ, 0.6, 1.1, 4, 12, 12)
    assert worst(K, exact) < 1e-13 and by_harmonic(K)[1] < 1e-13 * np.abs(exact).max()
    err = {(E, p): worst(annulus(M_ANN, N_ANN, sJ, 0.6, 1.1, E, p, p), exact)
           for E, p in ((2, 6), (4, 6), (2, 8), (1, 6))}
    assert err[2, 6] < 1e-7 and err[4, 6] < 2e-10 and err[2, 8] < 3e-10 and 3e-6 < err[1, 6] < 3e-4, err
    # controls: the other relative sign of the two faces, the map eta -> alpha without 1 / n, and another outer radius
    # (measured 1.06, 3.0 and 0.16)
    other = np.stack([ref.cylinder_kinetic(m, k, 0.6, 1.2) for m, k in zip(M_ANN, N_ANN)])
    assert worst(K, exact * np.array([[1, -1], [-1, 1]])) > 0.1
    assert worst(K, exact * (N_ANN**2)[:, None, None]) > 0.5 and worst(K, other) > 1e-2


@pytest.mark.parametrize("sJ", [1.0, -1.0])
def test_zernike_element_matches_the_exact_potential_flow(sJ):
    """Axis region r < 0.9, |m| <= 40, k = 0.3, -1.5: only the outer face moves. Measured with N = 2, 3, 4 interior
    functions: 7.0e-8, 5.7e-12, 1.7e-14; N = 6, 8, 12: at most 4.6e-14."""
    exact = np.array([ref.cylinder_kinetic(m, k, 0.0, 0.9)[1, 1] for m, k in zip(M_AXIS, N_AXIS)])
    errors = {}
    for N in (2, 3, 4, 6, 8, 12):
        K = axis(M_AXIS, N_AXIS, sJ, 0.9, N)
        assert not K[0].any() and not K[1, 0].any()
        d = np.diag(K[1, 1])
        errors[N] = max(float(np.abs(d / exact - 1).max()), float(np.abs(K[1, 1] - np.diag(d)).max() / exact.max()))
    assert max(errors[N] for N in (4, 6, 8, 12)) < 1e-12 and errors[3] < 1e-10 and 1e-9 < errors[2] < 1e-6, errors


def torus_blocks(R0, mirror, free, regions=REGIONS):
    """The cylinder in a torus of major radius R0 with the default radial setting: the equilibrium, its radii, per
    harmonic (m, k = n / R0, block (N, N) of H / R0, block of M / R0) for the three k of ``AXIAL`` (one compiled
    program: the mode number is a number of it), and the eigenvalues of H on M of all of them, ascending."""
    radii = FREE_RADII if free else ref.RADII
    eq = cyl.torus_equilibrium(radii, regions, R0, NFP, mirror, free=free)
    N = len(radii) - 1
    blocks, values = [], []
    for k in AXIAL:
        op = mist2.assemble(eq, mist2.Resolution(n0=round(k * R0), **TORUS, mass_norm="kinetic"))
        L = len(op.mn)
        H, M = (np.asarray(x).reshape(N, L, N, L) / R0 for x in (op.H, op.M))
        blocks += [(int(m), n / R0, H[:, l, :, l], M[:, l, :, l]) for l, (m, n) in enumerate(op.mn)]
        values.append(ref.spectrum(op))
    return eq, radii, blocks, np.sort(np.concatenate(values))


@pytest.mark.parametrize("free", [False, True])
@pytest.mark.parametrize("mirror", [False, True])
def test_assembled_matrix_tends_to_the_exact_cylinder(mirror, free):
    """Two interfaces, mu = (0.8, -0.6, 0), m = -3 to 4, k = 0.5, -2, 1.45, in a torus of major radius R0 = 1e2, 1e3,
    1e4. Fixed boundary (wall at 1.3): fluid in the three regions, the last one moves on its inner face only. Free
    boundary (wall at 1.6): no fluid in the vacuum region, and the block of the plasma boundary is that of the outer
    face of the region inside. Every (m, k) block of M / R0 against the exact one, and the eigenvalues omega^2 of the
    block of H on that of M against those of the exact pencil (r h of tests/cylinder.py on the exact K). The
    difference is the toroidicity, proportional to R0^-2. Measured, fixed and free boundary: M 1.7e-4, 1.7e-6, 1.7e-8
    and 2.0e-4, 2.0e-6, 2.0e-8; omega^2 6.1e-4, 6.1e-6, 6.1e-8 and 2.3e-3, 2.3e-5, 2.3e-7.

    The eigenvalues of the whole H on M (one negative with the fixed boundary, two with the free one, as the exact
    ones) tend to the exact ones too: 7.7e-4, 7.7e-6, 7.7e-8 of the largest with the fixed boundary. Toroidicity
    couples m with m +- 1 at first order, so two close eigenvalues of neighbouring m converge more slowly: with the
    free boundary those of m = 3 and 4 at k = 1.45 lie 2.3e-5 of the largest apart, measured 9.9e-4, 8.0e-5, 3.2e-6
    (1.2e-3, 2.0e-5, 2.0e-7 for the mirror image, whose window does not hold that pair)."""
    sign = 1.0 if mirror else -1.0
    error, omega, spectrum = {}, {}, {}
    for R0 in (1e2, 1e3, 1e4):
        eq, radii, blocks, values = torus_blocks(R0, mirror, free)
        N = len(radii) - 1
        exact = []
        error[R0] = omega[R0] = 0.0
        for m, k, H, M in blocks:
            K = ref.cylinder_kinetic_matrix(m, k, radii, eq.plasma_regions)
            w = eigh(herm(radii[:N, None] * cyl.exact_matrix(m, sign * k, radii, REGIONS)[0]), K, eigvals_only=True)
            error[R0] = max(error[R0], float(np.abs(M - K).max() / np.abs(K).max()))
            got = eigh(herm(H), sym(M), eigvals_only=True)
            omega[R0] = max(omega[R0], float(np.abs(got - w).max() / np.abs(w).max()))
            exact.extend(w)
        exact = np.sort(exact)
        spectrum[R0] = float(np.abs(values - exact).max() / np.abs(exact).max())
        assert np.sum(values < 0) == np.sum(exact < 0) == (2 if free else 1)
    assert error[1e2] < 5e-4 and omega[1e2] < 5e-3, (error, omega)
    assert 80 < error[1e2] / error[1e3] < 125 and 80 < omega[1e2] / omega[1e3] < 125, (error, omega)
    assert error[1e4] < 5e-8 and omega[1e4] < 5e-7, (error, omega)
    assert spectrum[1e2] < 3e-3 and spectrum[1e3] < 0.2 * spectrum[1e2], spectrum
    assert spectrum[1e4] < 0.2 * spectrum[1e3], spectrum
    assert free or 80 < spectrum[1e2] / spectrum[1e3] < 125, spectrum
    # control: fluid in the vacuum region as well, or none in the last region inside a fixed boundary (measured 0.47
    # and 1.2)
    other = ref.cylinder_kinetic_matrix(blocks[0][0], blocks[0][1], radii, 3 if free else 2)
    assert np.abs(blocks[0][3] - other).max() > 0.2 * np.abs(other).max()


@pytest.mark.parametrize("mirror", [False, True])
def test_alfven_wave_of_a_uniform_field(mirror):
    """Uniform axial field B in three regions inside a fixed boundary, no current and no pressure jump. The potential
    flow xi = grad phi bends the field into b = (B.grad) xi = i k B xi, which is curl-free with the normal flux of the
    displaced interfaces: it is the field of the regions, and the energy is k^2 B^2 int |xi|^2 dV for every
    displacement. So H = k^2 B^2 M harmonic by harmonic and every eigenvalue is the Alfven frequency squared,
    omega^2 = k^2 B^2 in units mu0 = rho = 1: omega tau_A = |k| R0 = |n| with ``mist2.alfven_time``.

    On the torus of major radius R0 = 1e2, 1e4 (second order in 1 / R0), measured: the blocks of H against k^2 B^2
    times those of M 3.1e-4, 3.1e-8; (omega tau_A / n)^2 - 1 of the blocks 2.9e-4, 2.9e-8; tau_A B / R0 - 1 1.2e-5,
    1.2e-9. The harmonics of an n are degenerate in the cylinder, so the eigenvalues of the whole H on M split at
    first order, as the local frequency n^2 B^2 / R^2 with B ~ 1 / R does over the minor radius a = 1.3, by at most
    4 a / R0: measured 4.8e-2 and 4.7e-4 of 5.2e-2 and 5.2e-4. Their mean over the harmonics of an n is second order
    again: 4.3e-4, 4.3e-8."""
    B = 0.8
    error, omega, split, mean, time = {}, {}, {}, {}, {}
    for R0 in (1e2, 1e4):
        eq, radii, blocks, values = torus_blocks(R0, mirror, False, [Region(0.0, B)] * 3)
        tau = mist2.alfven_time(eq)
        error[R0] = max(float(np.abs(H - k**2 * B**2 * M).max() / np.abs(H).max()) for _, k, H, M in blocks)
        omega[R0] = max(float(np.abs(eigh(herm(H), sym(M), eigvals_only=True) * (tau / (k * R0)) ** 2 - 1).max())
                        for _, k, H, M in blocks)
        n2 = np.sort(np.repeat([(k * R0) ** 2 for k in AXIAL], len(values) // len(AXIAL)))
        x = (values * tau**2 / n2).reshape(len(AXIAL), -1) - 1  # the three n are far apart: one row each
        split[R0], mean[R0] = float(np.abs(x).max()), float(np.abs(x.mean(axis=1)).max())
        time[R0] = abs(tau * B / R0 - 1)
        assert 0.8 * 4 * radii[-1] / R0 < split[R0] < 4 * radii[-1] / R0, split
        assert np.all(values > 0)
    for R0, scale in ((1e2, 1.0), (1e4, 1e-4)):
        assert error[R0] < 1e-3 * scale and omega[R0] < 1e-3 * scale and mean[R0] < 2e-3 * scale, (error, omega, mean)
        assert time[R0] < 1e-4 * scale, time


@pytest.mark.parametrize("name", ref.params())
def test_region_blocks_match_the_collocation_solver_of_mist(name):
    """Independent of the elements: MIST integrates the radial equations of the potential flow (mu = 0) by collocation
    with 112 steps and is closed with the flux of the displacement (``ref.mist_kinetic_blocks``; conducting core of
    radius 1e-4 in the axis region). Its blocks are Hermitian and real to its own error (measured: anti-Hermitian part
    3.0e-12 to 4.6e-9, imaginary part at most 3.5e-14).

    Default setting, region by region: annular regions 9.7e-13 to 1.9e-9 (g3v08, the error of the default elements
    in its thick regions: 3.2e-10 with degree 10, the error of MIST), axis region 8.5e-9 to 1.7e-7 (the core of MIST
    and the Zernike element, as for H); the assembled M 3.7e-11 to 1.1e-8. With the core of MIST in mist2 as well
    (degree 10, 8 elements in the axis region): M 1.5e-11 to 5.9e-10. Eigenvalues of H on M against those of the two
    matrices of MIST: at most 4.1e-7 of the largest (w7x_vacuum), the lowest at most 1.0e-6 (ncsx_p1.00)."""
    eq = ref.load(name)[0]
    k = ref.kinetic_reference(name)
    P, N = eq.plasma_regions, eq.regions - 1
    assert k.skew < 5e-8 and k.imag < 1e-12
    assert np.linalg.eigvalsh(k.M).min() > 0
    op = kinetic(name)
    K2 = ref.kinetic_blocks(eq, ref.resolution(name, mass_norm="kinetic"))
    err = [rel(ref.face_major(K2, i), ref.face_major(k.Kloc, i)) for i in range(P)]
    M = np.asarray(op.M)
    assert err[0] < 1e-6 and max(err[1:]) < 1e-8, err
    assert K2.shape[0] == eq.regions and not K2[P:].any()  # no fluid in the vacuum region
    assert np.abs(M - sym(ref.kinetic_assembled(K2[:P], N))).max() <= 1e-14 * np.abs(M).max()
    assert rel(M, k.M) < 1e-7
    core = np.asarray(kinetic(name, "cut0.0001").M)
    assert rel(core, k.M) < 5e-9
    lam = eigh(ref.reference_operator(name)[0], k.M, eigvals_only=True)
    ev = ref.spectrum(op)
    assert np.abs(ev - lam).max() < 2e-6 * np.abs(lam).max() and abs(ev[0] - lam[0]) < 1e-5 * abs(lam[0])
    # controls: the other relative sign of the two faces in every annular region (measured 0.16 in the thickest
    # region of g3v08, 1.0 to 1.3 elsewhere), and the area matrix (measured 0.96 to 1.4)
    flipped = k.Kloc * np.array([[1, -1], [-1, 1]])[None, :, :, None, None]
    assert min(rel(ref.face_major(K2, i), ref.face_major(flipped, i)) for i in range(1, P)) > 0.1
    assert rel(np.asarray(ref.operator(name).M), k.M) > 0.3


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tokamak", "ncsx_p1.00"])
def test_mist_converges_to_the_kinetic_blocks_at_fourth_order(name):
    """Annular regions of MIST with 28, 56, 112 steps against mist2 (E, p, q) = (4, 8, 8): measured 3.3e-10, 2.0e-11,
    1.3e-12 (tokamak) and 2.5e-10, 1.6e-11, 1.0e-12 (ncsx_p1.00), orders 4.00."""
    eq = ref.load(name)[0]
    P = eq.plasma_regions
    K2 = ref.kinetic_blocks(eq, ref.resolution(name, "fine", mass_norm="kinetic"))
    err = []
    for steps in (28, 56, 112):
        K = ref.kinetic_reference(name, steps).Kloc
        err.append(max(rel(ref.face_major(K, i), ref.face_major(K2, i)) for i in range(1, P)))
    orders = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert np.all(np.abs(orders - 4.0) < 0.15), (err, orders)


def rigid_shift(eq, res, grid=96):
    """The shift xi = x + i y of all interfaces: eta = n.xi = exp(i zeta) (n_R + i n_phi) as coefficients (N, L) in
    the window of ``res`` (n0 = 1), and 2 V / (2 pi)^2 = |mean of R^2 Z_theta| on the plasma boundary, V its volume."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    mn = res.labels(eq.nfp)
    basis = np.exp(-1j * (np.outer(np.asarray(theta), mn[:, 0]) + np.outer(np.asarray(zeta), mn[:, 1])))
    N = eq.regions - 1
    v = []
    for a in range(N):  # interface a + 1 is the outer face of region a
        normal = np.asarray(geo.face(eq, a, 1, theta, zeta).normal)
        v.append((np.exp(1j * np.asarray(zeta)) * (normal[:, 0] + 1j * normal[:, 1])) @ basis / len(basis))
    frame = np.asarray(geo.frame(eq, geo.wave(eq, theta, zeta), eq.rz[N], 0 * eq.rz[N]))  # e_theta, e_zeta
    return np.array(v), abs(float(np.mean(frame[:, 2, 1] ** 2 * frame[:, 1, 2])))


@pytest.mark.parametrize("case", ["torus", "torus_mirror", "tokamak",
                                  pytest.param("w7x_vacuum", marks=pytest.mark.slow)])
def test_rigid_shift_of_a_free_boundary_plasma_carries_twice_its_volume(case):
    """Independent of the radial solver. The shift xi = e_x + i e_y = exp(i phi) (e_R + i e_phi) of the whole plasma
    is a potential flow of every region (the gradient of x + i y) in the sector n = 1, with |xi|^2 = 2: for
    eta = n.xi on every interface v' M v = 2 V / (2 pi)^2, up to the harmonics of eta outside the window.

    Circular torus R0 = 3 with the interfaces at 0.7 and 1 (eta has m = +-1 alone; 2 V / (2 pi)^2 = R0 a^2 = 3),
    both orientations: measured 9.1e-15. Tokamak, |m| <= 10: 8.5e-9. W7-X, |m| <= 5 and |j| <= 3: 7.1e-5, the
    harmonics of eta outside that window."""
    if case.startswith("torus"):
        eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, 3.0, 1, case == "torus_mirror", free=True)
        res = mist2.Resolution(n0=1, m_range=(-3, 3), j_range=(0, 0), grid=32, mass_norm="kinetic")
        tol = 1e-12
    elif case == "tokamak":
        eq, res, tol = ref.load(case)[0], ref.resolution(case, mass_norm="kinetic"), 1e-7
    else:
        eq = ref.load(case)[0]
        res, tol = mist2.Resolution(n0=1, m_range=(-5, 5), j_range=(-3, 3), grid=64, mass_norm="kinetic"), 5e-4
    v, expected = rigid_shift(eq, res)
    M = np.asarray(mist2.assemble(eq, res).M)
    x = v.reshape(-1)
    assert np.abs(x.imag).max() < 1e-13 * np.abs(x).max()  # stellarator symmetry: eta has real coefficients
    got = float(x.real @ M @ x.real)
    assert abs(got / expected - 1) < tol, (got, expected)
    if case.startswith("torus"):
        assert expected == pytest.approx(3.0, rel=1e-13)
    # controls: the plasma boundary shifted the other way (measured 5.7, 25 and 1.6 in place of 0), and the area
    # matrix (0.15, 1.3 and 1.5)
    flipped = v.real * np.where(np.arange(len(v)) == len(v) - 1, -1.0, 1.0)[:, None]
    area = np.asarray(mist2.assemble(eq, replace(res, mass_norm="area")).M)
    assert abs(flipped.ravel() @ M @ flipped.ravel() / expected - 1) > 0.1
    assert abs(x.real @ area @ x.real / expected - 1) > 0.1


@pytest.mark.parametrize("name", ref.params())
def test_kinetic_matrix_is_symmetric_positive_definite_and_block_tridiagonal(name):
    """Identities on every reference case. M = M' exactly, positive definite, no block beyond the neighbouring
    interfaces and a block for every pair of neighbours (smallest: 1.3e-3 of the largest entry, g3v08). H, H_bend
    and H_curv are those of the area matrix to rounding (measured: at most 2.0e-16 of the largest entry of H), fold
    and defect as well. By Sylvester's law the number of negative eigenvalues of H on M is that of H and that of H on
    the area matrix: 2 on the tokamak and on the cylinder, none elsewhere. ``mist2.generalized_eigh`` on the full
    matrix against scipy: measured 2.8e-15 of the largest eigenvalue."""
    eq = ref.load(name)[0]
    area, op = ref.operator(name), kinetic(name)
    N, L = eq.regions - 1, len(op.mn)
    M = np.asarray(op.M)
    assert op.M.dtype == jnp.float64 and M.shape == (N * L, N * L)
    assert np.array_equal(M, M.T) and np.linalg.eigvalsh(M).min() > 0
    blk = np.abs(M.reshape(N, L, N, L)).max(axis=(1, 3))  # largest entry of every block
    near = [blk[a, a + 1] for a in range(N - 1)]
    assert not np.triu(blk, 2).any() and min(near) > 1e-4 * blk.max()
    scale = np.abs(np.asarray(area.H)).max()
    for key in ("H", "H_bend", "H_curv"):
        a, b = np.asarray(getattr(area, key)), np.asarray(getattr(op, key))
        assert np.abs(a - b).max() <= 1e-14 * scale, key
    np.testing.assert_allclose(np.asarray(op.fold), np.asarray(area.fold), rtol=1e-12)
    assert float(op.defect) < 1.5e-14
    np.testing.assert_array_equal(np.asarray(op.mn), np.asarray(area.mn))
    values = ref.spectrum(op)
    negative = [int(np.sum(w < 0)) for w in (np.linalg.eigvalsh(np.asarray(op.H)), ref.spectrum(area), values)]
    assert negative == [NEGATIVE.get(name, 0)] * 3, negative
    jx = np.asarray(mist2.generalized_eigh(op.H, op.M)[0])
    np.testing.assert_allclose(jx, values, rtol=0, atol=1e-13 * np.abs(values).max())


@pytest.mark.parametrize("name", ref.params())
def test_area_matrix_is_the_default_and_unchanged(name):
    """``mass_norm = "area"`` is the default: the same compiled program and the same H, M, H_bend, H_curv (identical).
    M is the area matrix of MIST (measured: at most 1.4e-16) and block diagonal, H the Hermitian part of MIST at 112
    steps as in tests/test_mist2_operator.py (3.2e-11 to 1.8e-7). Control: the kinetic matrix is another matrix
    (measured 0.68 to 62 of the largest entry of the area matrix)."""
    eq, window = ref.load(name)
    default = ref.operator(name)
    assert ref.resolution(name).mass_norm == "area" and mist2.Resolution().mass_norm == "area"
    programs = op2._assemble_jit._cache_size()
    area = mist2.assemble(eq, mist2.Resolution(**window, mass_norm="area"))
    assert op2._assemble_jit._cache_size() == programs
    for a, b in zip(area[:4], default[:4]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    Href, Mref, _, _ = ref.reference_operator(name)
    M = np.asarray(default.M)
    N, L = eq.regions - 1, len(default.mn)
    assert rel(M, Mref) < 2e-15 and rel(np.asarray(default.H), Href) < 1e-6
    assert not np.triu(np.abs(M.reshape(N, L, N, L)).max(axis=(1, 3)), 1).any()
    assert rel(np.asarray(kinetic(name).M), M) > 0.3


@pytest.mark.parametrize("name", ref.params(("ncsx_p1.00", "tokamak"), fast=("tokamak",)))
def test_mirror_image_and_batches_of_regions_give_the_same_matrix(name):
    """Identities. Z -> -Z with mu -> -mu is the same plasma in a left-handed chart, sJ = -1 in every region: the same
    M (measured: identical). The annular regions three at a time, with an incomplete last batch: measured 2.9e-16
    (tokamak) and identical (ncsx_p1.00)."""
    eq = ref.load(name)[0]
    res = ref.resolution(name, mass_norm="kinetic")
    M = np.asarray(kinetic(name).M)
    mirror = mist2.assemble(ref.mirror_image(eq), res)
    assert np.all(np.asarray(mirror.fold) > 0)
    assert np.abs(np.asarray(mirror.M) - M).max() <= 1e-13 * np.abs(M).max()
    assert (eq.regions - 1) % 3
    batched = np.asarray(mist2.assemble(eq, replace(res, region_batch=3)).M)
    assert np.abs(batched - M).max() <= 1e-13 * np.abs(M).max()


@pytest.mark.parametrize("name", ref.params(("tokamak", "w7x_vacuum"), fast=("tokamak",)))
def test_vacuum_region_has_no_inertia_and_the_wall_enters_through_H_alone(name):
    """Free boundary. M does not depend on the wall position (measured: identical at s = 1, 0.5, 0.1) while H does
    (7.4e-2 and 0.28 at s = 0.5). The block of the plasma boundary is that of the outer face of the last plasma region
    alone, in mist2 (measured: at most 1.8e-16) and against MIST (3.7e-13 and 2.1e-10). With the plasma boundary held
    fixed (``eq.fixed_boundary()``) M is the leading part of the same matrix: the last region contributes its inner
    face only (measured: at most 4.3e-16). With one M for every wall, the wall moving in raises every ordered
    eigenvalue omega^2, and the fixed boundary bounds the lowest one from above (tokamak: -5.22147e-6, -5.22095e-6,
    -5.22013e-6 at s = 1, 0.5, 0.1 and -5.21982e-6; w7x_vacuum: 3.4231e-3, 3.4758e-3, 3.6393e-3 and 3.7390e-3)."""
    eq = ref.load(name)[0]
    res = ref.resolution(name, mass_norm="kinetic")
    N, P = eq.regions - 1, eq.plasma_regions
    ops = {wall: kinetic(name, "default", wall) for wall in (1.0, 0.5, 0.1)}
    M = np.asarray(ops[1.0].M)
    L = M.shape[0] // N
    for wall in (0.5, 0.1):
        np.testing.assert_array_equal(np.asarray(ops[wall].M), M)
    assert rel(np.asarray(ops[0.5].H), np.asarray(ops[1.0].H)) > 1e-2
    K = ref.kinetic_blocks(eq, res)
    np.testing.assert_array_equal(ref.kinetic_blocks(eq, res, wall=0.5), K)
    assert P == N and not K[P].any()
    boundary = M[-L:, -L:]
    assert np.abs(boundary - sym(K[P - 1, 1, 1])).max() <= 1e-14 * np.abs(boundary).max()
    assert rel(boundary, ref.kinetic_reference(name).Kloc[P - 1, 1, 1]) < 1e-8
    # control: the same geometry with fluid in the last region, whose inner face then adds its block (measured 0.25
    # and 0.41 of the block of the plasma boundary; the difference is that block to 4.4e-16)
    filled = eq.replace(free=False)
    fluid = np.asarray(mist2.assemble(filled, res).M)
    inner = ref.kinetic_blocks(filled, res)[P, 0, 0]
    assert rel(fluid[-L:, -L:], boundary) > 0.1 and rel(fluid[-L:, -L:] - boundary, inner) < 1e-12
    fixed = mist2.assemble(eq.fixed_boundary(), res)
    Mf = np.asarray(fixed.M)
    assert Mf.shape == ((N - 1) * L,) * 2 and np.abs(Mf - M[:-L, :-L]).max() <= 1e-13 * np.abs(M).max()
    spectra = [ref.spectrum(ops[wall]) for wall in (1.0, 0.5, 0.1)]
    tol = 1e-8 * np.abs(spectra[0]).max()
    for a, b in zip(spectra[:-1], spectra[1:]):
        assert np.all(b - a >= -tol)
    assert ref.spectrum(fixed)[0] >= spectra[-1][0] - tol
    assert np.abs(spectra[-1] - spectra[0]).max() > 1e4 * tol


def local_inertia(eq, mn, interface, grid=256):
    """Angle mean of da (c_- + c_+) / |k| on an interface for every harmonic, (L,): the mass of
    ``mist.ballooning.line_bands`` (mass = "inertia") per unit area, with |k|^2 = h^ab k_a k_b of the harmonic
    k = (m, n) in place of m |grad alpha|. c = coth(|k| d) with d = |J| / da the normal distance to the next interface
    (neighbours = "fixed"); c_- = 1 on the first interface (the axis region) and c_+ = 0 on the plasma boundary of a
    free-boundary equilibrium (no fluid outside). Also the same with c = 1 for every side with fluid (neighbours =
    "far")."""
    if eq.axisymmetric:
        theta, zeta = jnp.asarray(2 * np.pi * np.arange(grid) / grid), jnp.zeros(grid)
    else:
        theta, zeta = geo.angle_grid(eq.nfp, grid)
    fm, fp = geo.interface_faces(eq, interface, theta, zeta)
    m, n = (jnp.asarray(mn[:, i], dtype=float)[:, None] for i in (0, 1))
    k = jnp.sqrt(fm.inv[:, 0, 0] * m**2 + 2 * fm.inv[:, 0, 1] * m * n + fm.inv[:, 1, 1] * n**2)
    outside = 0.0 if eq.free and interface == eq.regions - 1 else 1.0
    gap_minus = jnp.abs(fm.J) / fm.da if interface > 1 else jnp.full_like(fm.da, np.inf)
    c = _coth_gap(k, gap_minus) + outside * _coth_gap(k, jnp.abs(fp.J) / fp.da)
    return np.asarray(jnp.mean(fm.da * c / k, axis=1)), np.asarray(jnp.mean(fm.da * (1 + outside) / k, axis=1))


def test_short_wavelength_limit_is_the_inertia_of_the_ballooning_equation():
    """The diagonal block of an interface tends to da (coth(|k| d_-) + coth(|k| d_+)) / |k|, the inertia of
    ``mist.ballooning`` and MRxBalo for a wave vector k on the interface with the neighbours at the normal distances
    d: its diagonal entry for the harmonic (m, n) against the angle mean of that expression.

    Exact cylinder (radii 0.7, 1, wall at 1.3; k = 0.5): measured 2.2e-3 at |m| = 8, 9.9e-5 at 16, 7.7e-8 at 32.
    Tokamak, n = 1, window |m| <= 24 with the elements of ``Resolution.rule``, eight interfaces: measured at
    |m| = 8, 12, 16, 20: 4.1e-3 to 2.1e-2, 8.6e-4 to 1.7e-2, 2.2e-4 to 1.1e-2, 9.5e-5 to 7.3e-3, the largest on the
    plasma boundary and at most 1.2e-2, 5.1e-3, 2.8e-3, 1.5e-3 inside. Without the factors coth (isolated interface)
    the three outer interfaces are off by 0.12, 0.23 and 0.31 at |m| = 12. The formula is a short-wavelength limit:
    at |m| = 1 the entry of the first interface is 31 times larger, the toroidal flow that incompressibility requires
    at n = 1. The harmonics at the edge of the window are not compared (5.6e-2 at |m| = 24)."""
    coth = lambda x: 1 / np.tanh(x)
    radii, k, exact = ref.RADII, 0.5, {}
    for m in (8, 16, 32):
        K = ref.cylinder_kinetic_matrix(m, k, radii, 3)
        kappa = np.sqrt(m**2 / radii[:2] ** 2 + k**2)
        local = radii[:2] * (np.array([1.0, coth(kappa[1] * 0.3)]) + coth(kappa * 0.3)) / kappa
        exact[m] = float(np.abs(np.diag(K) / local - 1).max())
    assert exact[8] < 1e-2 and exact[16] < 5e-4 and exact[32] < 5e-7, exact

    eq = ref.load("tokamak")[0]
    res = mist2.Resolution(n0=1, m_range=(-24, 24), j_range=(0, 0), grid=128, mass_norm="kinetic").rule(eq)
    op = mist2.assemble(eq, res)
    N, L = eq.regions - 1, len(op.mn)
    mn = np.asarray(op.mn)
    d = np.arange(L)
    diag = np.asarray(op.M).reshape(N, L, N, L)[:, d, :, d].transpose(1, 2, 0)[d[:N], d[:N]]  # (N, L)
    err, far = np.zeros((2, N, 25))
    for a in range(N):
        fixed, isolated = local_inertia(eq, mn, a + 1)
        for mm in range(25):
            pick = np.abs(mn[:, 0]) == mm
            err[a, mm] = np.abs(diag[a, pick] / fixed[pick] - 1).max()
            far[a, mm] = np.abs(diag[a, pick] / isolated[pick] - 1).max()
    assert np.all(err[:, 12] < err[:, 8]) and np.all(err[:, 16] < err[:, 12]) and np.all(err[:, 20] < err[:, 16])
    assert err[:, 8].max() < 5e-2 and err[:, 16].max() < 2.5e-2 and err[:-1, 16].max() < 6e-3, err[:, [8, 16]]
    assert np.all(far[-3:, 12] > 10 * err[-3:, 12])  # control: the distance to the neighbours counts
    assert err[0, 1] > 10  # and the formula does not hold at long wavelength


CONVERGENCE = {  # largest change of the four lowest eigenvalues, (order 4 with one element and axis_order 4, default)
    "tokamak": (1.55e-5, 3.8e-10), "ncsx_p1.00": (3.2e-5, 6.1e-7), "w7x_vacuum": (4.1e-5, 5.8e-9),
    "g3v08": (4.8e-5, 5.5e-11)}


@pytest.mark.parametrize("name", ref.params(tuple(CONVERGENCE), fast=("tokamak", "ncsx_p1.00")))
def test_radial_convergence_of_the_kinetic_eigenvalues(name):
    """``mist2.convergence`` with the kinetic matrix: the four lowest eigenvalues omega^2 at a setting and at the next
    finer one against scipy.linalg.eigh of ``mist2.assemble`` at the two settings (measured: at most 6.0e-12 of the
    fourth).

    Coarse setting (order 4, one element, axis_order 4): the change is 1.5e-5 to 4.8e-5 and is the error of that
    setting (within 4 % of the error against the finer setting of the default). Default: the change is 3.8e-10
    (tokamak), 6.1e-7 (ncsx_p1.00, the algebraic convergence of the axis element), 5.8e-9 (w7x_vacuum), 5.5e-11
    (g3v08); M itself changes by 4.2e-12, 4.7e-9, 3.2e-9, 3.1e-11 (coarse setting: 3.7e-7, 3.3e-8, 7.3e-7, 1.2e-5),
    and against the setting "reference" of tests/mist2_reference.py (degree 8, a Zernike disc of radius 0.03 and four
    annular elements in the axis region) by 4.2e-12, 9.8e-9, 6.5e-9, 3.1e-11."""
    eq = ref.load(name)[0]
    default = ref.resolution(name, mass_norm="kinetic")
    coarse = replace(default, order=4, elements=1, axis_order=4)
    lowest = lambda res: eigh(*(np.asarray(x) for x in mist2.assemble(eq, res)[:2]), eigvals_only=True)[:4]
    conv = {}
    for key, res in (("coarse", coarse), ("default", default)):
        c = conv[key] = mist2.convergence(eq, res, 4)
        assert c.resolution == res.finer() and c.resolution.mass_norm == "kinetic"
        for values, r in ((c.values, res), (c.finer, c.resolution)):
            np.testing.assert_allclose(values, lowest(r), rtol=0, atol=1e-9 * np.abs(values).max())
        np.testing.assert_array_equal(c.change, (c.values - c.finer) / np.abs(c.finer))
    exact = conv["default"].finer
    error = (conv["coarse"].values - exact) / np.abs(exact)
    i = int(np.abs(error).argmax())
    assert 0.2 * CONVERGENCE[name][0] < np.abs(conv["coarse"].change).max() < 5 * CONVERGENCE[name][0]
    assert abs(conv["coarse"].change[i] / error[i] - 1) < 0.1
    assert np.abs(conv["default"].change).max() < 5 * CONVERGENCE[name][1]
    M = np.asarray(kinetic(name).M)
    finer, fine = (np.asarray(mist2.assemble(eq, r).M) for r in (default.finer(), ref.resolution(name, "reference",
                                                                                                mass_norm="kinetic")))
    assert rel(M, finer) < 3e-8 and rel(M, fine) < 5e-8
    assert rel(np.asarray(mist2.assemble(eq, coarse).M), finer) > 3 * rel(M, finer)


DERIVATIVES = [("tokamak", 0.7), pytest.param("w7x_vacuum", 0.7, marks=pytest.mark.slow),
               pytest.param("ncsx_p1.00", 1.0, marks=pytest.mark.slow)]


def directions(eq):
    """Symmetric tangents of tests/test_mist2_autodiff.py: random even columns of rz (axis and outermost surface
    fixed) and of bc, and mu."""
    rng = np.random.default_rng(0)
    zero = jax.tree_util.tree_map(jnp.zeros_like, eq)
    out = {}
    for leaf, columns in (("rz", (0, 3)), ("bc", (0, 2))):
        a = np.asarray(getattr(eq, leaf))
        d = np.zeros_like(a)
        for c in columns:
            d[..., c] = rng.standard_normal(a.shape[:-1]) * (np.abs(a[..., c]) > 0)
        if leaf == "rz":
            d[0] = d[-1] = 0.0
        out[leaf] = zero.replace(**{leaf: jnp.asarray(d * 1e-3 * np.abs(a).max())})
    out["mu"] = zero.replace(mu=jnp.asarray(rng.standard_normal(eq.mu.shape) * (np.abs(np.asarray(eq.mu)) > 0)))
    return out


@lru_cache(maxsize=None)
def functions(name):
    """(f, jvp of f) for f(eq, n0, wall) = (sum of M times fixed weights, the three lowest and the largest eigenvalue
    of H on M) with the kinetic matrix; one compilation each."""
    res = ref.resolution(name, mass_norm="kinetic")

    def f(eq, n0, wall):
        op = mist2.assemble(eq, res, n0=n0, wall=wall)
        weights = jnp.cos(0.37 * jnp.arange(op.M.size)).reshape(op.M.shape)
        values = mist2.generalized_eigh(op.H, op.M)[0]
        return jnp.sum(op.M * weights), jnp.concatenate([values[:3], values[-1:]])

    return jax.jit(f), jax.jit(lambda x, dx: jax.jvp(f, x, dx)[1])


def best(jv, fd):
    """Smallest difference between the JVP and the central differences of several steps, relative to the JVP."""
    jv = np.atleast_1d(np.asarray(jv))
    return min(np.abs(np.atleast_1d(np.asarray(d)) - jv).max() for d in fd) / np.abs(jv).max()


@pytest.mark.parametrize("name, wall", DERIVATIVES)
def test_jvp_against_central_differences(name, wall):
    """Forward mode along symmetric tangents of the interfaces, the field and the multipliers, and with respect to n0
    and the wall, against central differences (best of the steps 1e-3, 1e-4, 1e-5). M depends on the interfaces and
    on n0 alone: its derivative along the field, the multipliers and the wall is exactly zero; along the interfaces
    and n0 measured 1.3e-10 to 6.1e-10. The three lowest eigenvalues omega^2 and the largest, where the derivative of
    M weighs as that of H: measured 6.0e-11 to 4.6e-8, and 1.0e-7 along the wall on the tokamak, where the derivatives
    are 4e-10 to 2e-6."""
    eq = ref.load(name)[0]
    f, jvp = functions(name)
    n0, wall = jnp.asarray(float(ref.load(name)[1]["n0"])), jnp.asarray(wall)
    zero, one = jax.tree_util.tree_map(jnp.zeros_like, eq), jnp.asarray(1.0)
    tangents = {k: (d, 0.0 * one, 0.0 * one) for k, d in directions(eq).items()}
    tangents["n0"] = (zero, one, 0.0 * one)
    if eq.free:
        tangents["wall"] = (zero, 0.0 * one, one)
    for key, (d_eq, d_n0, d_wall) in tangents.items():
        if key == "mu" and not np.any(np.asarray(d_eq.mu)):
            continue  # vacuum field: every multiplier is zero and stays zero
        jv = jvp((eq, n0, wall), (d_eq, d_n0, d_wall))
        assert all(np.all(np.isfinite(np.asarray(x))) for x in jv), key
        move = lambda s: (jax.tree_util.tree_map(lambda a, b: a + s * b, eq, d_eq), n0 + s * d_n0, wall + s * d_wall)
        fd = []
        for h in (1e-3, 1e-4, 1e-5):
            plus, minus = f(*move(h)), f(*move(-h))
            fd.append([(np.asarray(a) - np.asarray(b)) / (2 * h) for a, b in zip(plus, minus)])
        if key in ("rz", "n0"):
            assert best(jv[0], [d[0] for d in fd]) < 1e-8, key
        else:
            assert float(jv[0]) == 0.0 and all(float(d[0]) == 0.0 for d in fd), key
        assert best(jv[1], [d[1] for d in fd]) < 1e-6, key


@pytest.mark.parametrize("name, wall", DERIVATIVES)
def test_reverse_equals_forward_and_the_exact_zeros(name, wall):
    """``mist2.sensitivity.value_and_grad`` of the lowest omega^2: reverse against forward mode measured at most
    7.3e-11; the gradient with respect to the pressure is exactly zero and those with respect to the odd columns
    vanish to rounding (at most 1.6e-13 of the even ones). Another sector and another wall position are numbers of
    the same compiled function; the area matrix is another function."""
    eq, window = ref.load(name)
    res = ref.resolution(name, wall=wall, mass_norm="kinetic")
    value, grad = sensitivity.value_and_grad(eq, res)
    leaves = jax.tree_util.tree_leaves(grad)
    assert np.isfinite(float(value)) and all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    lam = ref.spectrum(mist2.assemble(eq, res))
    assert float(value) == pytest.approx(lam[0], abs=1e-12 * np.abs(lam).max())
    assert np.all(np.asarray(grad.pressure) == 0.0)
    g_rz, g_bc = np.asarray(grad.rz), np.asarray(grad.bc)
    assert np.abs(g_rz[..., 1:3]).max() <= 1e-11 * np.abs(g_rz[..., [0, 3]]).max()
    assert np.abs(g_bc[..., 1::2]).max() <= 1e-11 * np.abs(g_bc[..., 0::2]).max()
    primals = (eq, jnp.asarray(float(window["n0"])), jnp.asarray(wall))
    for key, d in directions(eq).items():
        if key == "mu" and not np.any(np.asarray(d.mu)):
            continue
        reverse = sum(float(jnp.vdot(a, b)) for a, b in zip(leaves, jax.tree_util.tree_leaves(d)))
        forward = float(functions(name)[1](primals, (d, jnp.asarray(0.0), jnp.asarray(0.0)))[1][0])
        assert abs(reverse - forward) <= 3e-9 * abs(forward), (key, reverse, forward)
    other = replace(res, n0=2 * window["n0"], wall=0.5 if eq.free else 1.0)
    lam = ref.spectrum(mist2.assemble(eq, other))
    program = sensitivity._programs(op2._program_key(res), 0)[1]
    compiled = program._cache_size()
    assert float(sensitivity.value_and_grad(eq, other)[0]) == pytest.approx(lam[0], abs=1e-12 * np.abs(lam).max())
    assert op2._program_key(other) == op2._program_key(res) != op2._program_key(replace(res, mass_norm="area"))
    assert program._cache_size() == compiled


def test_finite_difference_check_and_the_mode_number_as_a_number_of_the_program():
    """Free-boundary cylinder with nine harmonics and the kinetic matrix. The derivative of the lowest omega^2 along
    a tangent of the interfaces, 1.0707e-4: ``sensitivity.directional_derivative`` against the central differences of
    ``sensitivity.finite_difference_check`` (measured 7.9e-9), against central differences of scipy.linalg.eigh on
    ``mist2.assemble`` (measured 1.0e-6 and 2.0e-8 with the steps 1e-3 and 1e-4) and against the gradient of
    ``sensitivity.value_and_grad`` (measured 1.3e-14). n0 and the wall are numbers of the compiled program of
    ``mist2.assemble`` and of the three programs of the derivatives: other values do not recompile, and the function
    mapped over n0 by ``jax.vmap`` is compiled once and equals the single calls (measured: identical). The area
    matrix is another program (another key)."""
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, ref.R0, NFP, free=True)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32, wall=0.6, mass_norm="kinetic")
    direction = directions(eq)["rz"]
    jv, fd = sensitivity.finite_difference_check(eq, res, direction, steps=(1e-2, 1e-3, 1e-4))
    assert np.min(np.abs(fd - jv)) <= 1e-7 * abs(jv), (jv, fd)
    moved = lambda s: jax.tree_util.tree_map(lambda a, d: a + s * d, eq, direction)
    lowest = lambda s: ref.spectrum(mist2.assemble(moved(s), res))[0]
    value, derivative = (float(x) for x in sensitivity.directional_derivative(eq, res, direction))
    assert derivative == jv and value == pytest.approx(lowest(0.0), rel=1e-9)
    central = [abs((lowest(h) - lowest(-h)) / (2 * h) / derivative - 1) for h in (1e-3, 1e-4)]
    assert central[0] < 5e-6 and central[1] < 5e-7, central
    gradient = jax.tree_util.tree_leaves(sensitivity.value_and_grad(eq, res)[1])
    reverse = sum(float(jnp.vdot(a, b)) for a, b in zip(gradient, jax.tree_util.tree_leaves(direction)))
    assert abs(reverse - derivative) <= 1e-9 * abs(derivative), (reverse, derivative)
    third = float(sensitivity.eigenvalue_fn(res, index=2)(eq))
    assert third == pytest.approx(float(ref.spectrum(mist2.assemble(eq, res))[2]), rel=1e-9)
    first = mist2.assemble(eq, res)
    programs = op2._assemble_jit._cache_size()
    derivatives = sensitivity._programs(op2._program_key(res), 0)  # value, gradient and JVP: all three have run
    compiled = [program._cache_size() for program in derivatives]
    for n0, wall in ((51, 1.0), (53, 0.4), (50, 0.7)):
        other = replace(res, n0=n0, wall=wall)
        assert op2._program_key(other) == op2._program_key(res)
        a, b = mist2.assemble(eq, other), mist2.assemble(eq, res, n0=n0, wall=wall)
        for x, y in zip(a[:2], b[:2]):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        assert not np.allclose(np.asarray(a.H), np.asarray(first.H))
        assert np.array_equal(np.asarray(a.M), np.asarray(first.M)) == (n0 == res.n0)  # the wall is not in M
        assert np.allclose(np.asarray(a.M), np.asarray(first.M)) == (n0 == res.n0)
        jv_other, fd_other = sensitivity.finite_difference_check(eq, other, direction, steps=(1e-4,))
        assert jv_other != jv and abs(fd_other[0] - jv_other) <= 1e-6 * abs(jv_other), (jv_other, fd_other)
        assert float(sensitivity.value_and_grad(eq, other)[0]) == pytest.approx(float(ref.spectrum(a)[0]), rel=1e-9)
    assert op2._assemble_jit._cache_size() == programs
    assert [program._cache_size() for program in derivatives] == compiled
    assert op2._program_key(replace(res, mass_norm="area")) != op2._program_key(res)

    mapped = jax.jit(jax.vmap(lambda n: mist2.assemble(eq, res, n0=n)[:2]))
    for n0s in ([50.0, 51.0, 53.0], [150.0, 49.0, 52.0]):
        H, M = mapped(jnp.asarray(n0s))
        for k, n0 in enumerate(n0s):
            one = mist2.assemble(eq, replace(res, n0=int(n0)))
            np.testing.assert_allclose(np.asarray(M[k]), np.asarray(one.M), rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(np.asarray(H[k]), np.asarray(one.H), rtol=1e-10, atol=1e-12)
    assert mapped._cache_size() == 1


def test_mass_norm_is_an_option_of_the_resolution_and_of_the_command_line(capsys):
    """Identity. ``mass_norm`` is "area" by default and part of the key of the compiled programs; ``finer`` and
    ``rule`` keep it. Another value is refused with a message that names the two, by ``Resolution.check`` and by
    every entry point, and by the parser of the three commands."""
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, ref.R0, NFP, free=True)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32)
    kin = replace(res, mass_norm="kinetic")
    assert res.mass_norm == "area" and replace(res, mass_norm="area") == res and hash(kin) != hash(res)
    res.check(eq), kin.check(eq)
    assert op2._program_key(kin) != op2._program_key(res) and op2._program_key(kin).mass_norm == "kinetic"
    assert op2._program_key(replace(kin, n0=7, wall=0.5)) == op2._program_key(kin)
    assert kin.finer().mass_norm == "kinetic" and kin.rule(eq).mass_norm == "kinetic"
    for refused in ("mass", "Kinetic", "inertia", "", None):
        bad = replace(res, mass_norm=refused)
        for call in (bad.check, lambda e: mist2.assemble(e, bad), lambda e: mist2.convergence(e, bad),
                     lambda e: sensitivity.value_and_grad(e, bad), lambda e: mist2.resistive_wall(e, bad)):
            with pytest.raises(ValueError, match='mass_norm must be "area" or "kinetic"'):
                call(eq)
    parse = lambda *args: cli._resolution(cli._parser().parse_args([*args]))
    for command in (["spectrum", "eq.h5", "out.npz"], ["rwm", "eq.h5"], ["grad", "eq.h5", "out.npz"]):
        assert parse(*command) == parse(*command, "--mass-norm", "area") == mist2.Resolution()
        assert parse(*command, "--mass-norm", "kinetic") == mist2.Resolution(mass_norm="kinetic")
        with pytest.raises(SystemExit):
            parse(*command, "--mass-norm", "mass")
        assert "invalid choice: 'mass'" in capsys.readouterr().err


@pytest.mark.parametrize("name", ref.params(("cylinder", "tokamak", "ncsx_p1.00", "w7x_vacuum"),
                                            fast=("cylinder", "tokamak")))
def test_alfven_time_is_the_normalisation_of_mrxbalo(name):
    """Identity: tau_A = R0 / B0 with (R0, B0) of ``mist.mrxbalo.normalization``. On the cylinder in the torus of
    major radius 100 that is R0 over |B| at the first interface, r = 0.7, up to the toroidicity (measured 1.1e-5;
    tau_A = 103.996)."""
    eq = ref.load(name)[0]
    R0, B0 = mrxbalo.normalization(eq)
    tau = mist2.alfven_time(eq)
    assert isinstance(tau, float) and tau == R0 / B0 and tau > 0
    if name == "cylinder":
        g = REGIONS[0]
        assert tau == pytest.approx(ref.R0 / np.hypot(g.Bth(0.7), g.Bz(0.7)), rel=1e-4)


WINDOW = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7"]
RES = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7, mass_norm="kinetic")
AREA_KEYS = {"H", "M", "H_bend", "H_curv", "mn", "ritz", "vectors", "skew", "raw_residual", "weights", "pressure",
             "fold", "defect"}  # of ``mist2 spectrum`` with the area matrix (tests/test_mist2_cli.py)


@pytest.fixture(scope="module")
def tokamak():
    """(path, equilibrium, mist2.assemble with the kinetic matrix, eigenvalues and modes by scipy.linalg.eigh) of the
    window of tests/test_mist2_cli.py: nine harmonics, wall at 0.7."""
    eq = ref.load("tokamak")[0]
    op = mist2.assemble(eq, RES)
    return str(ref.ROOT / ref.CASES["tokamak"]["path"]), eq, op, eigh(np.asarray(op.H), np.asarray(op.M))


def fields(line):
    """The key=value fields of a printed line."""
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def growth_lines(printed, tau):
    """The lines that the kinetic matrix adds to the output of a command, as (label, lambda, gamma tau_A): the
    printed tau_A is ``tau`` to its eight digits."""
    lines = printed.splitlines()
    start = lines.index(f"kinetic matrix: tau_A={tau:.8g}") + 1
    out = []
    for line in lines[start:]:
        f = fields(line)
        if not line.startswith("  lambda_") or list(f)[1:] != ["gamma_tau_A"]:
            break
        out.append((list(f)[0], float(f[list(f)[0]]), float(f["gamma_tau_A"])))
    return out


def test_spectrum_with_the_kinetic_matrix(tokamak, tmp_path, capsys):
    """``mist2 spectrum --mass-norm kinetic`` against mist2.assemble (the matrices, equal) and scipy.linalg.eigh of
    its H on M (measured: 1.8e-15 of the largest eigenvalue). The file has the keys of the area matrix and
    ``mass_norm``, ``tau_A``; the weights of the lowest mode are v_a' (M v)_a and sum to 1. After the lines of the
    area matrix the command prints tau_A and, for the --modes lowest eigenvalues, lambda and gamma tau_A =
    sqrt(-lambda) tau_A to eight digits, 0 for a stable one (measured: lambda_0 = -3.2864341e-06,
    gamma tau_A = 0.039275077). Without the option the file and the lines are those of the area matrix."""
    path, eq, op, (w, _) = tokamak
    out = tmp_path / "spectrum.npz"
    cli.main(["spectrum", path, str(out), *WINDOW, "--mass-norm", "kinetic", "--modes", "4"])
    data = np.load(out)
    assert set(data.files) == AREA_KEYS | {"mass_norm", "tau_A"}
    tau = mist2.alfven_time(eq)
    assert str(data["mass_norm"]) == "kinetic" and float(data["tau_A"]) == tau
    H, M = np.asarray(op.H), np.asarray(op.M)
    for key, a in (("H", H), ("M", M), ("H_bend", op.H_bend), ("H_curv", op.H_curv), ("mn", op.mn), ("fold", op.fold)):
        np.testing.assert_array_equal(data[key], np.asarray(a))
    np.testing.assert_allclose(data["ritz"], w, rtol=0, atol=1e-13 * np.abs(w).max())
    V = data["vectors"]
    np.testing.assert_allclose(V.T @ M @ V, np.eye(len(w)), rtol=0, atol=1e-12)
    weights = (V[:, 0] * (M @ V[:, 0])).reshape(eq.regions - 1, -1).sum(1)
    np.testing.assert_allclose(data["weights"], weights, rtol=0, atol=1e-13)
    assert abs(data["weights"].sum() - 1) < 1e-14
    printed = capsys.readouterr().out
    first = printed.splitlines()[0]
    assert fields(first)["minimum_Ritz"] == f"{w[0]:.8g}"
    lines = growth_lines(printed, tau)
    assert [label for label, _, _ in lines] == [f"lambda_{i}" for i in range(4)]
    np.testing.assert_allclose([value for _, value, _ in lines], w[:4], rtol=1e-7)
    np.testing.assert_allclose([gamma for _, _, gamma in lines], np.sqrt(np.maximum(-w[:4], 0)) * tau, rtol=1e-7)
    assert w[0] < 0 < w[3] and lines[0][2] > 0 and lines[3][2] == 0
    cli.main(["spectrum", path, str(out), *WINDOW, "--mass-norm", "kinetic"])
    assert len(growth_lines(capsys.readouterr().out, tau)) == 6  # the default of --modes

    cli.main(["spectrum", path, str(out), *WINDOW])
    area = np.load(out)
    assert set(area.files) == AREA_KEYS and "kinetic matrix" not in capsys.readouterr().out
    np.testing.assert_allclose(area["H"], H, rtol=0, atol=1e-14 * np.abs(H).max())
    assert rel(area["M"], M) > 0.3 and abs(area["ritz"][0] / w[0] - 1) > 0.1


@pytest.mark.slow
def test_rwm_and_grad_with_the_kinetic_matrix(tokamak, tmp_path, capsys):
    """``mist2 rwm`` and ``mist2 grad`` with ``--mass-norm kinetic``: their files gain ``mass_norm`` and ``tau_A``
    and the commands print lambda and gamma tau_A of the eigenvalues they report. The wall modes have no inertia:
    the rates are those of the area matrix (measured 6.5e-16), and only the two reference spectra are on the kinetic
    matrix. The gradient is that of ``mist2.sensitivity.value_and_grad`` (measured: at most 5.4e-15)."""
    path, eq, _, (w, _) = tokamak
    tau = mist2.alfven_time(eq)
    out = tmp_path / "rwm.npz"
    cli.main(["rwm", path, *WINDOW, "--outer", "0.9", "--out", str(out), "--mass-norm", "kinetic"])
    data = np.load(out)
    assert set(data.files) == {"rates", "flux", "eta", "ideal_wall", "no_wall", "skew", "mn", "wall", "outer",
                               "mass_norm", "tau_A"}
    assert str(data["mass_norm"]) == "kinetic" and float(data["tau_A"]) == tau
    rw, rw_area = resistive_wall(eq, RES, 0.9), resistive_wall(eq, replace(RES, mass_norm="area"), 0.9)
    np.testing.assert_allclose(data["rates"], rw_area.rates, rtol=0, atol=1e-12 * np.abs(rw_area.rates).max())
    np.testing.assert_allclose(data["ideal_wall"], w, rtol=0, atol=1e-13 * np.abs(w).max())
    np.testing.assert_allclose(data["no_wall"], rw.no_wall, rtol=0, atol=1e-13 * np.abs(w).max())
    assert rw.unstable == rw_area.unstable and abs(rw_area.ideal_wall[0] / w[0] - 1) > 0.1
    lines = growth_lines(capsys.readouterr().out, tau)
    assert [label for label, _, _ in lines] == ["lambda_ideal_wall", "lambda_no_wall"]
    np.testing.assert_allclose([value for _, value, _ in lines], [rw.ideal_wall[0], rw.no_wall[0]], rtol=1e-7)
    np.testing.assert_allclose([gamma for _, _, gamma in lines],
                               np.sqrt(np.maximum([-rw.ideal_wall[0], -rw.no_wall[0]], 0)) * tau, rtol=1e-7)

    out = tmp_path / "grad.npz"
    cli.main(["grad", path, str(out), *WINDOW, "--index", "1", "--mass-norm", "kinetic"])
    data = np.load(out)
    assert set(data.files) == {"value", "d_rz", "d_bc", "d_mu", "m", "n", "mass_norm", "tau_A"}
    assert str(data["mass_norm"]) == "kinetic" and float(data["tau_A"]) == tau
    value, g = sensitivity.value_and_grad(eq, RES, 1)
    np.testing.assert_allclose([data["value"], float(value)], w[1], rtol=0, atol=1e-13 * np.abs(w).max())
    for key, a in (("d_rz", g.rz), ("d_bc", g.bc), ("d_mu", g.mu)):
        np.testing.assert_allclose(data[key], np.asarray(a), rtol=0, atol=1e-12 * np.abs(np.asarray(a)).max())
    lines = growth_lines(capsys.readouterr().out, tau)
    assert [label for label, _, _ in lines] == ["lambda_1"]
    np.testing.assert_allclose(lines[0][1:], [w[1], np.sqrt(max(-w[1], 0)) * tau], rtol=1e-7)
