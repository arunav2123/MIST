"""E x B mass matrix of mist2 (``Resolution.mass_norm = "exb"``, ``mist2.exb``).

v' M v is the sum over the plasma regions of the least int |(a + grad psi)_perp|^2 / B^2 dV over the gauge function
psi, a the static response of the region to the displacements of its faces and the integrals over the angles as means.
References that share no response solver, gauge, basis or quadrature with mist2 (tests/mist2_exb_reference.py):

  exact cylinder     uniform axial field: int |grad_perp phi|^2 of the potential flow in closed form (Bessel
                     functions), on a torus of major radius 1e2 to 1e4;
  1D solver          Beltrami regions with shear: other unknowns, another gauge, another discretisation;
  another gauge      the gradient of a function added to the response and taken from the data of psi;
  other coordinates  the axis region with its coordinate axis displaced, surfaces that the field crosses;
  rigid shift        of a free-boundary plasma: v' M v is bounded by int |xi_perp|^2 dV and close to it.
  ideal MHD          of a smooth zero-pressure cylinder (radial equation, checked against two closed forms):
                     the growth rate of mist2 on the cylinder stepped into N regions tends to it; the 1D static
                     problem of the same stepped cylinder; a mode of a resonant region, which has no rate of its own;
  uniform field      M_exb is M_kinetic without the flow along the field.

Then the interior field of the files (against the face field of the equilibrium; divergence free inside), the guard
that tests it, the identities of the matrix, the stored values, the convergence in the window and in the radial
functions of psi, the option, its refusals and the command line.
"""
import copy
import warnings
from dataclasses import replace
from functools import lru_cache

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, special
from scipy.linalg import eigh

import mist2
from mist2 import cli, exb, sensitivity
from mist2.fourier import angles
from mist2 import operator as op2
from mist2.wall import resistive_wall
from tests import cylinder as cyl
from tests import mist2_exb_reference as xr
from tests import mist2_reference as ref

rel = ref.rel
Region = cyl.Region
REGIONS = [Region(*g) for g in ref.REGIONS]  # mu = 0.8, -0.6, 0
UNIFORM = [Region(0.0, 1.0)] * 3  # B = e_z
FREE_RADII = np.array([0.7, 1.0, 1.6])  # two interfaces (the second is the plasma boundary), then the wall
# the cylinder on a torus: harmonics m = -3 to 4 at |k| = 0.5, 0.5, 1.5; grid 32 holds this window of psi
TORUS = dict(m_range=(-3, 4), j_range=(-1, 1), grid=32, order=8, elements=3, axis_order=12, exb_pad=(2, 1),
             mass_norm="exb")
# what the reference windows of tests/mist2_reference.py need for the window of psi: grid > 2 (width + 2 pad)
SETTING = {"cylinder": dict(exb_pad=(2, 1)), "cylinder_mirror": dict(exb_pad=(2, 1)), "tokamak": dict(grid=72)}
FILES = ("g3v08", "tokamak", "w7x_vacuum", "ncsx_vac", "ncsx_p1.00")
# the file of NCSX at full pressure is 3.6e-6 from eq.bc on one face, above ``exb.FACE_NOTICE``: every matrix of it
# warns, which ``test_guard_of_the_interior_field`` asserts on a field of its own
pytestmark = pytest.mark.filterwarnings("ignore:the interior field of:UserWarning")


@lru_cache(maxsize=None)
def torus(R0, mirror=False, uniform=False, free=False):
    """The cylinder on a torus of major radius R0 = Nfp: equilibrium, interior field, resolution (|k| = 0.5 at j = 0)
    and the radii of its interfaces and wall."""
    regions, radii = UNIFORM if uniform else REGIONS, FREE_RADII if free else ref.RADII
    eq = cyl.torus_equilibrium(radii, regions, R0, int(R0), mirror, free=free)
    return eq, xr.CylinderField(radii, regions, R0, mirror), mist2.Resolution(n0=int(R0) // 2, **TORUS), radii


@lru_cache(maxsize=None)
def case(name):
    """(equilibrium, resolution with the E x B matrix, interior field) of a case of tests/mist2_reference.py."""
    eq, window = ref.load(name)
    res = mist2.Resolution(**{**window, **SETTING.get(name, {})}, mass_norm="exb")
    if name.startswith("cylinder"):
        return eq, res, xr.CylinderField(ref.RADII, REGIONS, ref.R0, name == "cylinder_mirror")
    return eq, res, exb.SpectreField(eq.meta["path"])


@lru_cache(maxsize=None)
def matrices(name):
    """(operator with the area matrix, ``exb.Mass``) of a case, at the resolution of ``case``."""
    eq, res, field = case(name)
    return mist2.assemble(eq, replace(res, mass_norm="area")), exb.mass_matrix(eq, res, field)


def lowest(name, k=6):
    area, mass = matrices(name)
    return eigh(np.asarray(area.H), mass.M, eigvals_only=True)[:k]


def exact_blocks(exact, i, m, k, rr):
    """(2, 2) [face, eta] per unit length of region i from ``exact(i, m, k)``, which gives (2, 2) or, in the axis
    region, the entry of the outer face alone."""
    E = np.asarray(exact(i, m, k, rr[i], rr[i + 1]))
    return E if E.shape == (2, 2) else np.pad(E, ((1, 0), (1, 0)))


def cylinder_errors(eq, res, blocks, exact, radii, R0, mirror):
    """Largest error over the harmonics of the diagonal 2 x 2 blocks of the region matrices ``blocks`` against
    R0 exact(i, m, k, r_in, r_out), relative to the norm of the exact block, per region; and the largest part of a
    region matrix that couples harmonics. The faces that do not move (the axis, the wall) have no columns or zero
    ones."""
    mn = res.labels(eq.nfp)
    rr = np.concatenate([[0.0], radii])
    errors, coupling = [], 0.0
    for i, block in enumerate(blocks):
        diag, rest = xr.by_harmonic(block, len(mn))
        coupling = max(coupling, rest)
        moving = [f for f, j in enumerate((i - 1, i)) if 0 <= j < eq.regions - 1]
        worst = 0.0
        for l, (m, n) in enumerate(mn):
            E = R0 * exact_blocks(exact, i, *xr.physical_harmonic(m, n, R0, mirror), rr)[np.ix_(moving, moving)]
            got = diag[l] if i == 0 else diag[l][np.ix_(moving, moving)]
            worst = max(worst, rel(got, E))
            if i > 0 and len(moving) == 1:  # the wall: its columns are zero
                assert np.abs(diag[l][1]).max() == 0 and np.abs(diag[l][:, 1]).max() == 0
        errors.append(worst)
    return np.array(errors), coupling


def solver_1d(i, m, k, r_in, r_out):
    return xr.Radial1D(m, k, REGIONS[i], r_in, r_out).mass()


def test_closed_form_and_the_1d_solver():
    """References against each other, NumPy alone. ``xr.cylinder_exb`` against int (f'^2 + m^2 f^2 / r^2) r dr of
    the potential flow by adaptive quadrature: 8e-14, the conditioning of the Bessel functions. The 1D solver (24
    elements of degree 4) in the uniform field against that closed form, 1.5e-13; in the Beltrami regions against
    the exact energy of tests/cylinder.py (the response), 2.5e-11; and in another gauge (the mass), 1.2e-11, which
    is its discretisation error, more than two orders below the least toroidicity that the tests below resolve."""
    error = 0.0
    for m, k, a, b in [(0, 0.5, 0.7, 1.0), (1, -1.5, 0.7, 1.0), (3, 0.5, 1.0, 1.3), (-4, 1.5, 0.6, 1.1)]:
        K = xr.cylinder_exb(m, k, a, b)
        _, A, f, df = ref.cylinder_potential(m, k, a, b)
        C = np.linalg.inv(A)
        for e in range(2):
            for g in range(e, 2):
                density = lambda r: ((df(r) @ C[:, e]) * (df(r) @ C[:, g])
                                     + m * m / r**2 * (f(r) @ C[:, e]) * (f(r) @ C[:, g])) * r
                value = integrate.quad(density, a, b, epsabs=0, epsrel=1e-13, limit=400)[0]
                error = max(error, abs(K[e, g] - value) / np.abs(K).max())
        assert np.linalg.eigvalsh(K).min() > 0 and abs(K[0, 1] - K[1, 0]) < 1e-12 * np.abs(K).max()
    for m, k in [(0, 0.5), (1, -1.5), (4, 0.5)]:
        q, norm = abs(k), abs(k) * special.ivp(m, abs(k) * 0.7)
        density = lambda r: ((q * special.ivp(m, q * r)) ** 2 + m * m / r**2 * special.iv(m, q * r) ** 2) * r
        value = integrate.quad(density, 0, 0.7, epsabs=0, epsrel=1e-13, limit=400)[0] / norm**2
        error = max(error, abs(xr.cylinder_exb(m, k, 0.0, 0.7)[1, 1] / value - 1))
    assert error < 1e-12
    uniform, solver, gauge, energy = Region(0.0, 1.0), 0.0, 0.0, 0.0
    rr = np.concatenate([[0.0], ref.RADII])
    for i in range(3):
        for m in (-3, 0, 1, 4):
            for k in (0.5, -1.5):
                s = xr.Radial1D(m, k, uniform, rr[i], rr[i + 1])
                E = xr.cylinder_exb(m, k, rr[i], rr[i + 1])[np.ix_(s.cols, s.cols)]
                solver = max(solver, rel(s.mass(), E))
                s = xr.Radial1D(m, k, REGIONS[i], rr[i], rr[i + 1])
                T = cyl.region_response(m, k, REGIONS[i], rr[i], rr[i + 1], axis=(i == 0))
                W = np.array([[rr[i] * T[0, 0], rr[i] * T[0, 1]], [-rr[i + 1] * T[1, 0], -rr[i + 1] * T[1, 1]]])
                energy = max(energy, rel(s.energy(), W[np.ix_(s.cols, s.cols)]))
                other = xr.Radial1D(m, k, REGIONS[i], rr[i], rr[i + 1], gauge=0.7)
                gauge = max(gauge, rel(other.mass(), s.mass()))
    assert solver < 1e-8 and energy < 1e-8 and gauge < 1e-8


@pytest.mark.parametrize("mirror", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_uniform_axial_field_tends_to_the_closed_form(mirror):
    """Three regions of uniform axial field in a torus of major radius R0 = 1e2, 1e3, 1e4, m = -3 to 4 at |k| = 0.5
    and 1.5. The response is grad phi x B of the potential flow, the data of psi vanish (B^theta = 0) and psi = 0
    minimises: every (m, k) block of a region matrix over R0 against ``xr.cylinder_exb``. The difference is the
    toroidicity, proportional to R0^-2: 4.8e-5, 2.0e-4, 3.4e-4 of the block in the three regions at R0 = 1e2 and
    4.8e-9, 2.0e-8, 3.4e-8 at 1e4, a ratio of 100.0 per decade in both orientations. The blocks that couple two
    harmonics are of first order, 8.5e-3 and 8.5e-5 of the matrix.

    Control: the kinetic block of the same flow, int |grad phi|^2, which is another matrix (0.99 away)."""
    error = {}
    for R0 in (1e2, 1e3, 1e4):
        eq, field, res, radii = torus(R0, mirror, uniform=True)
        exact = lambda i, m, k, a, b: xr.cylinder_exb(m, k, a, b)
        blocks = xr.regions_of(eq, res, field)
        error[R0], coupling = cylinder_errors(eq, res, blocks, exact, radii, R0, mirror)
    assert error[1e2].max() < 1e-3 and error[1e4].max() < 1e-7 and coupling < 1e-3, (error, coupling)
    assert np.all((80 < error[1e2] / error[1e3]) & (error[1e2] / error[1e3] < 125)), error
    kinetic = lambda i, m, k, a, b: ref.cylinder_kinetic(m, k, a, b)
    other = cylinder_errors(eq, res, blocks, kinetic, radii, 1e4, mirror)[0]
    assert other.min() > 0.5


@pytest.mark.parametrize("mirror", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_beltrami_regions_match_the_1d_solver(mirror):
    """Regions with shear, mu = 0.8, -0.6, 0 between the radii 0, 0.7, 1, 1.3, in a torus of major radius 1e2 and
    1e4: the response has all its components, psi does not vanish and its data on the faces are -N^-1 C_t eta.
    Every (m, k) block of a region matrix over R0 against the 1D solver; the difference is the toroidicity,
    4.1e-5, 2.2e-4, 2.9e-4 of the block at R0 = 1e2 and 4.1e-9, 2.2e-8, 2.9e-8 at 1e4 in both orientations. The
    assembled matrix is the sum of the regions on their faces (4e-16), and the weights of the form lose nothing in
    their projection on the harmonics (defect 1e-16).

    Controls: the data of psi with the other sign (the blocks are 8.6 to 88 times their size away), and no data
    (2.9 to 26)."""
    error = {}
    for R0 in (1e2, 1e4):
        eq, field, res, radii = torus(R0, mirror)
        blocks = xr.regions_of(eq, res, field)
        error[R0], coupling = cylinder_errors(eq, res, blocks, solver_1d, radii, R0, mirror)
    assert error[1e2].max() < 1e-3 and error[1e4].max() < 1e-7 and coupling < 1e-3, (error, coupling)
    L = len(res.labels(eq.nfp))
    M = np.zeros((2, L, 2, L))
    M[0, :, 0] += blocks[0]
    for a in range(2):
        for b in range(2):
            M[a, :, b] += blocks[1][a * L:(a + 1) * L, b * L:(b + 1) * L]
    M[1, :, 1] += blocks[2][:L, :L]
    mass = exb.mass_matrix(eq, res, field)
    assert rel(mass.M, M.reshape(2 * L, 2 * L)) < 1e-13 and mass.defect < 1e-12 and mass.faces < 1e-12
    for sign in (-1.0, 0.0):
        changed = xr.regions_of(eq, res, field, lambda i, region, psi: region._replace(data=sign * region.data))
        wrong = cylinder_errors(eq, res, changed, solver_1d, radii, R0, mirror)[0]
        assert wrong.min() > 1, wrong


def test_vacuum_region_carries_no_mass():
    """Free boundary: the cylinder with the plasma boundary at r = 1 and the wall at 1.6, R0 = 1e4. The matrix on the
    two interfaces is the sum of the two plasma regions of the 1D solver (2.1e-8, the toroidicity); the vacuum
    region adds nothing to the block of the plasma boundary, and the position of the wall does not enter (no
    difference at all).

    Control: the block that plasma in the vacuum region would add, up to 17 times that of the plasma boundary."""
    R0 = 1e4
    eq, field, res, radii = torus(R0, free=True)
    mn = res.labels(eq.nfp)
    L, rr = len(mn), np.concatenate([[0.0], radii])
    M = exb.mass_matrix(eq, res, field).M.reshape(2, L, 2, L)
    worst = control = 0.0
    for l, (m, n) in enumerate(mn):
        m, k = xr.physical_harmonic(m, n, R0, False)
        E = np.zeros((2, 2))
        E[0, 0] = solver_1d(0, m, k, 0.0, rr[1])[0, 0]
        E += solver_1d(1, m, k, rr[1], rr[2])
        worst = max(worst, rel(M[:, l, :, l], R0 * E))
        vacuum = xr.Radial1D(m, k, REGIONS[2], rr[2], rr[3]).mass()[0, 0]
        control = max(control, vacuum / E[1, 1])
    assert worst < 1e-7 and control > 1
    moved = exb.mass_matrix(eq, res, field, wall=0.5).M.reshape(2, L, 2, L)
    assert np.array_equal(moved, M)


@pytest.mark.parametrize("name", ref.params(("cylinder", "tokamak", "ncsx_p1.00", "w7x_vacuum"),
                                            fast=("cylinder", "tokamak")))
def test_gradient_added_to_the_response_changes_nothing(name):
    """Identity. a -> a + grad(i G) with s -> s - G on the faces is the same displacement in another gauge: the
    matrix of every region is the same. With G in the span of the functions of psi (r^|m| (c_0 + c_1 r^2) in the
    axis region, c r^3 elsewhere) the minimisation absorbs it to rounding; with G = c cos(2 r) in the annular
    regions, to the error of the radial functions of psi. G has random coefficients in every harmonic of psi and
    for every column, of the size of the response. Measured, in the span and outside it: cylinder 3e-13 and 8e-13,
    tokamak 4e-12 and 6e-12, NCSX 1e-11 and 1e-11, W7-X 4e-12 and 8e-12 (the conditioning of the solve for psi).

    Control: the gradient added without the change of the data of psi (the matrices are 1e3 times their size
    away)."""
    eq, res, field = case(name)
    base = xr.regions_of(eq, res, field)
    change = lambda **kw: xr.regions_of(eq, res, field, xr.gradient_added(eq, res, np.random.default_rng(3), **kw))
    worst = lambda blocks: max(rel(b, a) for a, b in zip(base, blocks))
    spanned, general, unmoved = worst(change(spanned=True)), worst(change()), worst(change(move=False))
    assert spanned < 1e-9 and general < 1e-8 and unmoved > 1, (spanned, general, unmoved)


def test_coordinate_axis_displaced_from_the_magnetic_axis():
    """Other coordinates. The axis region of the cylinder (mu = 0.8, radius a = 0.7, R0 = 1e2) with its coordinate
    axis displaced by d = 0.2 along R: the coordinate surfaces are circles around (d (1 - r^2), 0), which the field
    crosses (J B^r is 0.16 of J B^theta at r = 0.3), so that B^r and the weights r theta and r zeta of the form do
    not vanish, and the response and psi of one harmonic of eta hold many harmonics. The interface and its angle are
    the same, and so is the matrix of the region on its displacements. The fields of the harmonics |m| <= 2 are
    entire functions of the position whose Taylor series falls fast (|k| a = 0.35, mu a = 0.56): polynomials of low
    degree to rounding, which the functions of the displaced coordinates hold up to the degree of the window,
    |m| <= 8. The block of |m| <= 2 is therefore that of the centred axis to rounding: 7e-16 measured.

    Controls: B^r left out of the weights (2.7e-3 away), and the field of the centred coordinates used in the
    displaced ones (0.46 away)."""
    R0, d = 1e2, 0.2
    centred = cyl.torus_equilibrium(ref.RADII, REGIONS, R0, 100)
    displaced = centred.replace(rz=centred.rz.at[0, 0, 0].add(d))
    res = mist2.Resolution(n0=50, m_range=(-8, 8), j_range=(0, 0), grid=64, axis_order=14, exb_pad=(6, 0),
                           mass_norm="exb")
    closed = xr.CylinderField(ref.RADII, REGIONS, R0)
    at = lambda eq: xr.PositionField(eq, xr.cylinder_components(REGIONS, R0))
    theta, r = np.linspace(0.1, 6.0, 7), np.array([0.3, 1.0])
    reference = closed.JB(1, r, theta, 0 * theta)
    assert np.abs(at(centred).JB(1, r, theta, 0 * theta) - reference).max() < 1e-12 * np.abs(reference).max()
    crossing = at(displaced).JB(0, r, theta, 0 * theta)
    assert np.abs(crossing[0, 0]).max() > 0.1 * np.abs(crossing[0, 1]).max()  # at r = 0.3; none on the interface
    assert np.abs(crossing[1, 0]).max() < 1e-12 * np.abs(crossing[1, 1]).max()
    keep = np.abs(res.labels(100)[:, 0]) <= 2
    block = lambda eq, field: xr.regions_of(eq, res, field)[0][np.ix_(keep, keep)]
    exact = block(centred, closed)
    got = block(displaced, at(displaced))
    assert rel(got, exact) < 1e-10
    without = block(displaced, xr.scaled(at(displaced), 0, 1, 1))
    stale = block(displaced, closed)
    assert rel(without, exact) > 1e-3 and rel(stale, exact) > 0.1


@pytest.mark.parametrize("name", ["tokamak", pytest.param("w7x_vacuum", marks=pytest.mark.slow)])
def test_rigid_shift_carries_its_perpendicular_part(name):
    """Independent of the response and of psi. The shift xi = e_x + i e_y of a free-boundary plasma (sector n = 1)
    displaces every relaxed region rigidly: its potential is xi x B + gradient, so psi can only lower
    int |xi_perp|^2 dV, and for eta = n.xi on every interface v' M v <= int (2 - |xi.B|^2 / B^2) dV. The integral
    is taken over the plasma regions with the interior field of the file at Gauss points of its own: radial
    functions of the vector potential that were right on the faces and wrong inside would show here.

    Tokamak, |m| <= 10: v' M v is below the integral by 4.9e-5 of it, the part that psi removes, whatever the pad
    (3, 6, 10). W7-X, |m| <= 7 and |j| <= 4: 2.0e-4 below; in |m| <= 5, |j| <= 3 it is 8.6e-4 above, whatever the
    pad: eta = n.xi is cut to the window, and the cut changes v' M v by that much with either sign. The bound also
    supposes that the field of the file is a Beltrami field; where it is not, v' M v exceeds the integral by a
    term of second order in the residual of curl B = mu B (``mist2.exb``, module docstring). It is therefore
    asserted on the tokamak and the closeness on W7-X.

    Controls: the kinetic matrix carries int |xi|^2 dV = 2 V (8e-9 on the tokamak, 3e-5 on W7-X), of which the
    integral is 0.50 and 0.52; the area matrix gives 4.6 and 4.7 times the integral."""
    eq, res, field = case(name)
    if name == "w7x_vacuum":
        res = replace(res, m_range=(-7, 7), j_range=(-4, 4), exb_pad=(4, 2))
    v = xr.rigid_shift(eq, res).reshape(-1)
    assert np.abs(v.imag).max() < 1e-13 * np.abs(v).max()  # stellarator symmetry: eta has real coefficients
    v = v.real
    perp, total = xr.perpendicular_shift(eq, field)
    excess = float(v @ exb.mass_matrix(eq, res, field).M @ v / perp) - 1
    kinetic = np.asarray(mist2.assemble(eq, replace(res, mass_norm="kinetic")).M)
    area = np.asarray(mist2.assemble(eq, replace(res, mass_norm="area")).M)
    assert (-1e-4 < excess < 0) if name == "tokamak" else abs(excess) < 5e-4, excess
    assert abs(v @ kinetic @ v / total - 1) < 5e-4 and 0.45 < perp / total < 0.55
    assert abs(v @ area @ v / perp - 1) > 0.5


@pytest.mark.slow
def test_rigid_shift_of_a_vacuum_torus_is_carried_exactly():
    """An exact case in a torus, at an aspect ratio where the toroidicity is not small against the tolerance. The
    uniform axial field of the cylinder is B_phi = R0 / R on the torus, a vacuum field exactly, and the plasma
    with a free boundary in it (two regions, the vacuum region and the wall behind) is shifted rigidly by
    xi = e_x + i e_y (sector n0 = 1). The potential of the shift, xi x B = (R0 / R) exp(i phi) e_Z, is
    perpendicular to B and satisfies the stationarity of psi, so that the bound of
    ``test_rigid_shift_carries_its_perpendicular_part`` is an equality: v' M v = int |xi_perp|^2 dV = V, half of
    what the kinetic matrix carries. Measured at R0 = 1e2, 1e3 and 1e4: 6e-15 (asserted at 1e2, below 1e-11).
    The response, the data of psi and the weights enter; the projection does not (xi x B has no part along B).

    With shear (the regions mu = 0.8, -0.6 of the tests above) the same number is +4.13e-3 at every R0, not
    asserted: -3.8 % in the axis region and +4.6 % in the annular one. That field is a Beltrami field of the
    torus to order 1 / R0 only, the wavenumber of the shift along the axis is 1 / R0 too, and in that sector the
    blocks of the annular region are 2.6 % from those of the straight cylinder at every R0 (``mist2.exb``, what
    the file field limits). No sheared field that is exactly a Beltrami field of such a torus was built."""
    R0 = 1e2
    eq, field, _, _ = torus(R0, uniform=True, free=True)
    res = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, order=8, elements=3, axis_order=12,
                           exb_pad=(4, 0), mass_norm="exb")
    v = xr.rigid_shift(eq, res).reshape(-1)
    assert np.abs(v.imag).max() < 1e-13 * np.abs(v).max()
    v = v.real
    perp, total = xr.perpendicular_shift(eq, field)
    assert abs(perp / total - 0.5) < 1e-12
    assert abs(v @ exb.mass_matrix(eq, res, field).M @ v / perp - 1) < 1e-11
    kinetic = np.asarray(mist2.assemble(eq, replace(res, mass_norm="kinetic")).M)
    assert abs(v @ kinetic @ v / total - 1) < 1e-11


# ---------------------------------------------------------------------------------------------------------------
# Physics: the stepped zero-pressure cylinder against ideal MHD of the smooth one, and what the matrix weighs
# ---------------------------------------------------------------------------------------------------------------

LADDER = dict(grid=32, order=8, elements=2, axis_order=12, exb_pad=(3, 0))  # one harmonic; the radial setting is
# converged to rounding there (the finer setting changes H and M by 1e-14)


def smooth(name):
    """(lam(r), m, k) of a case of ``xr.IDEAL``."""
    c = xr.IDEAL[name]
    return xr.force_free(c["lam0"], c["alpha"]), c["m"], c["k"]


@lru_cache(maxsize=None)
def stepped_cylinder(name, N, R0=1e3, centred=False):
    """A smooth cylinder of ``xr.IDEAL`` stepped into N regions (of equal width, or with the resonant surface at
    the middle of its region) on the torus of major radius R0, harmonic (m, n = -k R0): the lowest eigenvalue of
    H of mist2 on its area, kinetic and E x B matrix, that of the 1D static problem (``xr.stepped_pencil``), and
    the number of negative eigenvalues of H."""
    lam, m, k = smooth(name)
    edges = xr.centred_edges(N, xr.resonant_radius(lam, m, k)) if centred else np.linspace(0.0, 1.0, N + 1)
    regions, _ = xr.stepped(lam, edges)
    eq = cyl.torus_equilibrium(edges[1:], regions, R0, int(R0))
    res = mist2.Resolution(n0=int(round(-k * R0)), m_range=(m, m), j_range=(0, 0), **LADDER)
    area = mist2.assemble(eq, res)
    H = np.asarray(area.H)
    lowest = lambda M: float(eigh(H, np.asarray(M), eigvals_only=True)[0])
    out = dict(area=lowest(area.M), kinetic=lowest(mist2.assemble(eq, replace(res, mass_norm="kinetic")).M),
               exb=lowest(exb.mass_matrix(eq, res, xr.CylinderField(edges[1:], regions, R0)).M),
               negative=int(np.sum(np.linalg.eigvalsh(H) < 0)))
    out["oned"] = float(eigh(*xr.stepped_pencil(m, k, edges, regions), eigvals_only=True)[0])
    return out


def rate(eigenvalue):
    return float(np.sqrt(max(-eigenvalue, 0.0)))


def test_ideal_radial_equation_against_closed_forms():
    """The ideal reference of the physics tests, NumPy alone (``xr.ideal_shoot``, ``xr.ideal_growth_rate``). Two
    closed forms. Uniform axial field at a finite growth rate: the regular solution is X = I_m'(kappa r),
    kappa^2 = k^2 + gamma^2, the inertial terms of the equation (7e-12 at four radii, three harmonics). Field of
    uniform lam = mu (Bz = J_0, Bth = J_1) at gamma = 0: X = (mu m f / r + k f') / F with f = I_m or J_m of
    sqrt|k^2 - mu^2| r, the Beltrami perturbation of tests/cylinder.py, the terms of the current and the shear
    (1.3e-11; the equilibrium of ``xr.smooth_field`` against the Bessel functions, 4e-13). Then the growth rates of
    the two unstable cases of ``xr.IDEAL``, which a finite-element solution of the same problem gave before
    (0.159710226 and 0.083542284; the shooting agrees to 3e-12 and 9e-11).

    The limits of the two static matrices for infinitely many regions, ``static`` and ``potential`` of ``xr.IDEAL``:
    ``xr.ideal_limits`` computes them here from Newcomb's form on the two kinetic energies (150 elements of degree
    4, 0.2 s a case) and gives the stored digits (2e-9; the same with 300 and 600 elements). They lie on the two
    sides of the ideal rate: the static one 0.58 % and 0.17 % below, the potential-flow one 11.7 % and 5.6 %
    above.

    The stable case: the solution has no zero on the wall at 13 growth rates from 1e-3 to 1, where it stays above
    1.19 (a zero between two of them, or below 1e-3, is not excluded by this alone), and the lowest eigenvalue of
    Newcomb's form on the static kinetic energy is positive: 2e-7 with 150 elements. It tends to zero as the mesh
    resolves the resonant surface (8e-8 with 300 elements), where a displacement localised at the surface costs
    no energy: marginal there, no unstable mode."""
    r = np.array([0.2, 0.5, 0.8, 1.0])
    shape = lambda X: X / X[0]
    uniform = lambda x: 0.0 * np.asarray(x, dtype=float)
    for m, k, g2 in [(1, 0.7, 0.3), (2, -1.2, 0.05), (3, 0.4, 1.0)]:
        exact = special.ivp(m, np.sqrt(k * k + g2) * r)
        assert np.abs(shape(xr.ideal_shoot(uniform, m, k, g2, r)) / shape(exact) - 1).max() < 1e-9
    for m, k, mu in [(1, 1.4, 1.2), (2, 0.9, 1.5), (1, 0.6, 2.0), (2, 2.5, -1.0)]:
        lam = lambda x, mu=mu: mu + 0.0 * np.asarray(x, dtype=float)
        q = np.sqrt(abs(k * k - mu * mu))
        f, df = ((special.iv(m, q * r), q * special.ivp(m, q * r)) if abs(k) > abs(mu)
                 else (special.jv(m, q * r), q * special.jvp(m, q * r)))
        bth, bz = np.sign(mu) * special.jv(1, abs(mu) * r), special.jv(0, abs(mu) * r)
        field = xr.smooth_field(lam, r)
        assert np.abs(field[0] - bth).max() < 1e-11 and np.abs(field[1] - bz).max() < 1e-11
        exact = (mu * m * f / r + k * df) / (m * bth / r + k * bz)
        assert np.abs(shape(xr.ideal_shoot(lam, m, k, 0.0, r)) / shape(exact) - 1).max() < 1e-9
    for name in ("kink", "internal"):
        lam, m, k = smooth(name)
        c = xr.IDEAL[name]
        assert abs(xr.ideal_growth_rate(lam, m, k, c["bracket"]) / c["gamma"] - 1) < 1e-8
        static, potential = (np.sqrt(-x) for x in xr.ideal_limits(lam, m, k))
        assert abs(static / c["static"] - 1) < 2e-8 and abs(potential / c["potential"] - 1) < 2e-8
        assert -7e-3 < static / c["gamma"] - 1 < -1e-3 and 0.05 < potential / c["gamma"] - 1 < 0.13
    lam, m, k = smooth("stable")
    wall = np.array([xr.ideal_shoot(lam, m, k, g * g, [1.0])[0] for g in np.geomspace(1e-3, 1.0, 13)])
    assert wall.min() > 1.0
    assert 0 < xr.ideal_limits(lam, m, k)[0] < 1e-6


# gamma / gamma_ideal - 1 of mist2 at R0 = 1e3 on the E x B and on the kinetic matrix, by the number of regions
# (measured 2026-12-07 on one A100; the same at R0 = 1e4 to 1e-6)
EXCESS = {"kink": {4: (0.121482, 0.247031), 8: (0.028236, 0.151422), 16: (0.002857, 0.125523),
                   32: (-0.003643, 0.118910), 64: (-0.005277, 0.117249)},
          "internal": {8: (0.083706, 0.144847), 16: (0.020243, 0.078535), 32: (0.003842, 0.061414),
                       64: (-0.000282, 0.057109)}}


@pytest.mark.parametrize("name, Ns", [("kink", (4,)), pytest.param("kink", (8, 16, 32, 64), marks=pytest.mark.slow),
                                      pytest.param("internal", (8, 16, 32, 64), marks=pytest.mark.slow)])
def test_growth_rate_tends_to_ideal_mhd_as_the_regions_multiply(name, Ns):
    """What the E x B matrix represents. A smooth force-free cylinder at zero pressure is stepped into N Beltrami
    regions of equal width (continuous field, mu the mean of lam) and set up as a torus of major radius 1e3; one
    harmonic. The growth rate sqrt(-lambda) of mist2 on the E x B matrix against the ideal growth rate of the
    smooth cylinder, which ``xr.ideal_growth_rate`` computes here and which shares nothing with a relaxed model:

        kink (m = 1, no resonant surface)        N = 4      8       16       32       64       limit
            E x B                                +12.15 %  +2.82 %  +0.29 %  -0.36 %  -0.53 %  -0.58 %
            kinetic                              +24.70 %  +15.14 % +12.55 % +11.89 % +11.72 % +11.67 %
        internal (m = 1, resonant at r = 0.847)  N = 8      16       32       64               limit
            E x B                                +8.37 %   +2.02 %  +0.38 %  -0.03 %           -0.17 %
            kinetic                              +14.48 %  +7.85 %  +6.14 %  +5.71 %           +5.57 %

    The E x B rate falls as the regions multiply, from above the ideal rate (the excess at few regions is
    relaxation, the same under every matrix) to below it, and tends to ``IDEAL[name]["static"]``, not to the
    ideal rate: the ideal form with the displacement in the surface at its static value. The distance from that
    limit falls by 3.90 to 4.00 per doubling of N over the whole ladder (asserted between 3.8 and 4.2), and at 64
    regions it is 5.5e-4 (kink) and 1.38e-3 (internal) of the rate; that the rate passes the ideal one near 16
    regions (kink) and 64 (internal) is where the two meet, not a place of best agreement. The kinetic rate is
    above the E x B rate at every N and ends above the ideal one, at ``IDEAL[name]["potential"]`` (1.36e-3 from it
    at 64 regions of the internal kink). The area matrix gives the same sign and no rate. H has one negative
    eigenvalue, and a second one at 32 and 64 regions of the internal kink: a mode of the region that holds the
    resonant surface, which ideal MHD does not have (``test_mode_of_a_resonant_region_has_no_rate_of_its_own``);
    the numbers above are those of the lowest mode.

    The fast case is the kink at 4 regions: 12 % above the ideal rate. The same eigenvalue from the 1D static
    problem of the stepped cylinder (``xr.stepped_pencil``): 8e-8 (kink) and 2.2e-6 (internal) at R0 = 1e3, the
    toroidicity.

    What this does not test: that the part of a + grad psi along B carries no inertia. On these cylinders the
    minimisation over psi leaves almost nothing along B: with the inertia of the whole of a + grad psi in place of
    its perpendicular part the rate of the kink changes by 6.7e-4 at 2 regions, 7e-5 at 4, 5e-6 at 8, 3e-7 at 16
    and 2e-8 at 64 (measured with a copy of ``mist2.exb`` without the projection), so that the ladder and its limit
    are the same to the digits above. They test the static response and the data of psi on the faces: a matrix
    with the response at mu = 0, with no data of psi, with psi not minimised, with another density or with the
    potential flow fails the assertions against the ideal rate (each was tried). The projection is held by
    ``test_beltrami_regions_match_the_1d_solver``, whose 1D solver has it written separately and where it changes
    the region matrices by 2e-5 to 4e-4."""
    lam, m, k = smooth(name)
    c = xr.IDEAL[name]
    ideal = xr.ideal_growth_rate(lam, m, k, c["bracket"])
    assert abs(ideal / c["gamma"] - 1) < 1e-8
    got = {N: stepped_cylinder(name, N) for N in Ns}
    exb_rate = np.array([rate(got[N]["exb"]) for N in Ns])
    kinetic_rate = np.array([rate(got[N]["kinetic"]) for N in Ns])
    excess = exb_rate / ideal - 1
    for i, N in enumerate(Ns):
        g = got[N]
        assert g["negative"] in ((1, 2) if name == "internal" and N >= 32 else (1,)), (N, g)
        assert g["area"] < 0 and g["kinetic"] < 0 and g["exb"] < 0, (N, g)
        assert abs(g["exb"] / g["oned"] - 1) < 1e-5, (N, g)
        stored = EXCESS[name][N]
        assert abs(excess[i] - stored[0]) < 2e-5 and abs(kinetic_rate[i] / ideal - 1 - stored[1]) < 2e-5, (N, excess)
    assert np.all(exb_rate > c["static"]) and np.all(kinetic_rate > c["potential"])
    assert np.all(kinetic_rate > 1.04 * exb_rate)
    if len(Ns) == 1:  # few regions: far above the ideal rate
        assert excess[0] > 0.1
        return
    assert np.all(np.diff(exb_rate) < 0) and np.all(np.diff(kinetic_rate) < 0)
    assert excess[0] > 0.02 and -6e-3 < excess[-1] < 0  # from above the ideal rate to below it
    distance = exb_rate - c["static"]  # second order towards the static limit, over the whole ladder
    assert np.all((3.8 < distance[:-1] / distance[1:]) & (distance[:-1] / distance[1:] < 4.2)), distance
    assert distance[-1] < 2e-3 * c["static"]
    assert kinetic_rate[-1] / ideal - 1 > 0.05 and abs(kinetic_rate[-1] / c["potential"] - 1) < 2e-3


@pytest.mark.parametrize("name, N", [("kink", 4), pytest.param("internal", 8, marks=pytest.mark.slow)])
def test_stepped_cylinder_is_the_1d_static_problem_to_the_toroidicity(name, N):
    """mist2 against one dimension on the same stepped equilibrium: H from Bessel functions and the E x B matrix
    from ``xr.Radial1D`` (``xr.stepped_pencil``; neither holds anything of mist2). The lowest eigenvalue of H on
    the E x B matrix differs by the toroidicity of the torus that stands for the cylinder, proportional to R0^-2:
    kink, 4 regions: 8.1e-6 at R0 = 1e2, 8.1e-8 at 1e3; internal kink, 8 regions: 1.9e-4, 1.9e-6, 1.9e-8 at 1e2,
    1e3, 1e4.

    Control: the kinetic matrix of mist2 on the same H is another problem (the eigenvalue is 0.24 and 0.12 of
    itself away)."""
    radii = (1e2, 1e3) if name == "kink" else (1e2, 1e3, 1e4)
    error = np.array([abs(stepped_cylinder(name, N, R0)["exb"] / stepped_cylinder(name, N, R0)["oned"] - 1)
                      for R0 in radii])
    assert error[0] < 5e-4 and error[1] < 5e-6, error
    assert np.all((80 < error[:-1] / error[1:]) & (error[:-1] / error[1:] < 125)), error
    g = stepped_cylinder(name, N, 1e3)
    assert abs(g["kinetic"] / g["oned"] - 1) > 0.05


@pytest.mark.slow
def test_mode_of_a_resonant_region_has_no_rate_of_its_own():
    """When a growth rate is not physical. The case ``stable`` of ``xr.IDEAL`` (m = 2, resonant surface at
    r = 0.680) has no ideal instability: the regular solution of the ideal equation has no zero on the wall at 13
    growth rates from 1e-3 to 1 (it stays above 1.19) and Newcomb's form is positive on the mesh of
    ``xr.ideal_limits`` (both asserted). Stepped into N regions with the resonant surface at the middle of its
    region, H of mist2 has one negative eigenvalue at every N: the region that holds the surface is relaxed and
    lets the field reconnect there. With the surface at the middle, its growth rate follows the width d of that
    region, which the equilibrium does not fix:

        N                      4         8         16        32
        d                      0.243     0.126     0.0615    0.0311
        E x B                  0.04456   0.02373   0.00916   0.00363
        kinetic over E x B     1.0041    1.0019    1.0005    1.0001

    It falls with d (by 1.9, 2.6 and 2.5 per halving; nothing was measured below d = 0.00625, where it still
    falls as d^1.4), under the E x B and the kinetic matrix alike: the two agree better the narrower the region.
    Where the surface lies in its region matters as much as the width: with equal widths H is negative at 2, 4, 8,
    32 and 64 regions (surface at 0.18 to 0.74 of the region) and positive at 16, 128 and 256 (at 0.87 to 0.99),
    and the rate is the same at 32 and at 64 regions (``mist2.exb``).

    This is a test of H and of the width, not of the mass model: a mode of a narrow region hardly depends on the
    inertia. With the static response taken at mu = 0 only the rate at 4 regions leaves the tolerance, and with
    the inertia of the part along B nothing fails (both were tried). The eigenvalue of the 1D static problem is
    the same (3e-6, 3e-6, 1.0e-5 and 1.9e-5 at R0 = 1e3, asserted below 5e-5)."""
    lam, m, k = smooth("stable")
    wall = np.array([xr.ideal_shoot(lam, m, k, g * g, [1.0])[0] for g in np.geomspace(1e-3, 1.0, 13)])
    assert wall.min() > 1.0 and xr.ideal_limits(lam, m, k)[0] > 0
    Ns = (4, 8, 16, 32)
    got = [stepped_cylinder("stable", N, centred=True) for N in Ns]
    assert all(g["negative"] == 1 and g["area"] < 0 for g in got)
    exb_rate, kinetic_rate = (np.array([rate(g[key]) for g in got]) for key in ("exb", "kinetic"))
    np.testing.assert_allclose(exb_rate, [0.0445649, 0.0237296, 0.0091552, 0.0036255], rtol=2e-4)
    assert np.all(exb_rate[:-1] / exb_rate[1:] > 1.8) and exb_rate[-1] < 0.1 * exb_rate[0]
    apart = kinetic_rate / exb_rate - 1
    assert np.all(apart > 0) and np.all(np.diff(apart) < 0) and apart[-1] < 2e-4 < 2e-3 < apart[0], apart
    assert max(abs(g["exb"] / g["oned"] - 1) for g in got) < 5e-5


def cylinder_matrix(block, m, k, radii):
    """(N, N) per unit length on the interfaces from the region blocks ``block(m, k, r_in, r_out)`` (2, 2)
    [face, eta] of a cylinder whose regions all carry mass; ``radii``: the interfaces, then the wall."""
    N, rr = len(radii) - 1, np.concatenate([[0.0], radii])
    out = np.zeros((N, N))
    for i in range(N + 1):
        faces = [(a, j) for a, j in enumerate((i - 1, i)) if 0 <= j < N]
        B = block(m, k, rr[i], rr[i + 1])
        for a, ja in faces:
            for b, jb in faces:
                out[ja, jb] += B[a, b]
    return out


def test_uniform_field_exb_mass_is_the_kinetic_mass_without_the_flow_along_the_field():
    """What the two matrices weigh. In a uniform axial field the response is grad phi x B of the potential flow
    phi of the kinetic matrix and psi = 0 minimises: the E x B matrix is the kinetic energy of that flow without
    its part along the field, M_exb = M_kinetic - k^2 int phi^2 dV. Every eigenvalue nu of M_exb u = nu M_kinetic u
    is therefore below 1, by the share of the flow along the field in the kinetic energy. mist2 on the three
    uniform regions (R0 = 1e4; m = -3 to 4 at k = 0.5, -0.5, -1.5), the 2 x 2 pencil of each of the 24 harmonics
    against the closed forms ``xr.cylinder_exb`` and ``ref.cylinder_kinetic``: 9e-9, the toroidicity (the
    coupled pencil of all harmonics, which is not formed here, is 5e-7 away). Measured nu: 0.379 to
    0.996 for m != 0, lower at k = -1.5 than at 0.5 and at -0.5 for every m, and the same at 0.5 and -0.5
    (3e-16); 0.0046 to 0.177 for m = 0, whose flow at these k
    runs along the field but for a small part: the family that the kinetic matrix weighs most and the E x B matrix
    least (on the files, ``mist2.exb``). Equality needs k = 0, no flow along the field: in the closed form 1 - nu
    of m != 0 is proportional to k^2 as k tends to 0 (1.1e-4 at most at |k| = 0.01 and 3.998 times that at 0.02),
    and nu of m = 0 tends to 0 as k^2.

    The ordering holds in a uniform field only: with shear the same pencil reaches 8 on the files, and on this
    torus at |k| = 0.01 the 1e-4 by which its field is not uniform lifts nu to 1 + 1e-5 (measured; not asserted).

    The uniform field has no mu, no part of the response along B and no data of psi: this test does not see a
    change of any of the three."""
    R0 = 1e4
    eq, field, res, _ = torus(R0, uniform=True)
    mn = res.labels(eq.nfp)
    L = len(mn)
    M = exb.mass_matrix(eq, res, field).M.reshape(2, L, 2, L)
    K = np.asarray(mist2.assemble(eq, replace(res, mass_norm="kinetic")).M).reshape(2, L, 2, L)
    exact = lambda m, k: eigh(cylinder_matrix(xr.cylinder_exb, m, k, ref.RADII),
                              cylinder_matrix(ref.cylinder_kinetic, m, k, ref.RADII), eigvals_only=True)
    nu, error = {}, 0.0
    for l, (m, n) in enumerate(mn):
        m, k = xr.physical_harmonic(m, n, R0, False)
        nu[m, round(k, 6)] = got = eigh(M[:, l, :, l], K[:, l, :, l], eigvals_only=True)
        error = max(error, np.abs(got - exact(m, k)).max())
    assert error < 1e-7, error
    assert len(nu) == L == 24 and all(0 < v.min() and v.max() < 1 - 1e-3 for v in nu.values())
    rest = np.array([v for (m, k), v in nu.items() if m != 0])
    axisymmetric = np.array([v for (m, k), v in nu.items() if m == 0])
    assert axisymmetric.max() < 0.2 < 0.35 < rest.min() and axisymmetric.min() < 5e-3
    assert all(np.all(nu[m, -1.5] < nu[m, k]) for m in range(-3, 5) if m != 0 for k in (0.5, -0.5))
    assert max(np.abs(nu[m, 0.5] - nu[m, -0.5]).max() for m in range(-3, 5)) < 1e-7
    for m in (1, 2, 4):  # the closed form towards k = 0
        deficit = np.array([1 - exact(m, k) for k in (0.01, 0.02)])
        assert np.all(deficit > 0) and deficit[0].max() < 1.2e-4 and np.abs(deficit[1] / deficit[0] - 4).max() < 5e-3
    low = np.array([exact(0, k) for k in (0.01, 0.02)])
    assert low[0].max() < 2e-5 and np.abs(low[1] / low[0] - 4).max() < 5e-3


@pytest.mark.parametrize("name", ref.params(FILES))
def test_interior_field_of_the_files_is_the_face_field_of_the_equilibrium(name):
    """``exb.SpectreField`` on the two faces of every region against ``eq.bc`` (``exb.face_errors``): the vector
    potential of the file with the radial functions of SPEC and SPECTRE, their recombination and the radial
    coordinate of mist.geometry reproduces the tangential field that the file stores, for SPECTRE files and for
    the SPEC file G3V08L3Fi alike. Rounding, except on the outer face of the axis region of NCSX at finite beta,
    where the stored harmonics of the face field are not those of the vector potential beyond 3.6e-6 of rms |B|
    (below 6e-14 on the tokamak and W7-X; below 5e-11 on the NCSX files and 9e-12 on G3V08L3Fi, the angular
    quadrature of the projection at these grids; the normal component is below 2e-16 of the tangential one).
    The coordinate axis and the computational boundary of a free-boundary equilibrium have no stored field. The
    normal component of the field vanishes on the faces."""
    eq, res, field = case(name)
    errors = exb.face_errors(eq, res, field)
    assert np.isnan(errors[0, 0]) and np.isnan(errors[-1, 1]) == eq.free
    assert np.sum(np.isnan(errors)) == 1 + eq.free
    finite_beta = np.zeros_like(errors, dtype=bool)
    finite_beta[0, 1] = name == "ncsx_p1.00"
    assert np.nanmax(np.where(finite_beta, 0.0, errors)) < 1e-9, errors
    if name == "ncsx_p1.00":
        assert 1e-6 < errors[0, 1] < 1e-5
    assert exb.check_field(eq, res, field) == np.nanmax(errors) < exb.FACE_TOLERANCE
    assert (np.nanmax(errors) > exb.FACE_NOTICE) == (name == "ncsx_p1.00")
    theta, zeta = (np.asarray(x) for x in angles(eq, res)[:2])
    for i in range(eq.regions):
        JB = field.JB(i, np.array([0.0, 1.0]), theta, zeta)
        sides = [1] if i == 0 else [0] if eq.free and i == eq.regions - 1 else [0, 1]
        normal = max(np.abs(JB[s, 0]).max() / np.abs(JB[s, 1:]).max() for s in sides)
        assert normal < 1e-9


@pytest.mark.parametrize("name", FILES)
def test_interior_field_of_the_files_is_divergence_free(name):
    """Inside the regions, NumPy alone. ``exb.SpectreField`` gives J B^i as the curl of the vector potential, so
    d_r (J B^r) + d_theta (J B^theta) + d_zeta (J B^zeta) = 0 at every point: by central differences of step 1e-5
    at four radii of every volume and 40 random angles, 1.7e-9 of the largest of the three terms at most (the
    error of the differences). The face test does not see J B^r, which vanishes there, and the radial term is that
    of J B^r alone: 0.65 to 1 of the largest term in some volume of every file, so that J B^r with the other sign
    or left out is seen. The files are stellarator symmetric (Ato = Azo = 0); the same holds, to 1.5e-8, with
    random sine coefficients of the size of the cosine ones, the part of the reader that no file of the repository
    uses."""
    eq, _, field = case(name)
    rng = np.random.default_rng(5)
    theta, zeta = rng.uniform(0, 2 * np.pi, (2, 40))
    odd = copy.copy(field)
    odd.A = [A + A.std() * rng.standard_normal(A.shape) * np.array([0, 1, 0, 1])[:, None, None] for A in field.A]
    worst, radial = [], []
    for f in (field, odd):
        terms = [xr.divergence(f, i, np.array([0.15, 0.4, 0.65, 0.9]), theta, zeta) for i in range(eq.regions)]
        worst.append(max(np.abs(div).max() / np.abs(t).max() for div, t in terms))
        radial.append(max(np.abs(t[0]).max() / np.abs(t).max() for _, t in terms))
    assert max(worst) < 1e-6 and min(radial) > 0.5, (worst, radial)


def test_guard_of_the_interior_field():
    """The two levels of ``exb.check_field`` and what passes between them, on the tokamak (|m| <= 4). The file is
    at rounding from ``eq.bc`` and its matrix comes without a warning. The field of the file times 1 + 2e-3 is
    refused (2.5e-3 on a face, the largest difference over the rms field) and times 1 + 5e-4 passes (6.2e-4), with
    a warning of ``exb.mass_matrix`` and a matrix 1.0e-3 away, 1.6 times the number of the guard (the weights are
    1 / B^2). An equilibrium changed after loading: ``eq.bc`` times 1 + 5e-4 is 6.2e-4 from the file on a face
    and passes with the warning, and its matrix is 1.0e-3 from that of the file: the response follows eq.bc and the
    weights the file, so the right matrix is the unchanged one, and what passes the guard is wrong by up to about
    twice the number it returns. Refused with the file
    and the region named: ``eq.bc`` times 1 + 2e-3, ``eq.bc`` set to zero in one region (a difference of 1.1: only
    the coordinate axis and the computational boundary go untested), mu times 1.2, which the faces do not see,
    and the file of W7-X, which has fewer volumes."""
    eq = ref.load("tokamak")[0]
    field = exb.SpectreField(eq.meta["path"])
    assert exb.FACE_TOLERANCE == 1e-3 and exb.FACE_NOTICE == 1e-8
    assert exb.check_field(eq, RES, field) < 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        M = exb.mass_matrix(eq, RES).M
    with pytest.raises(ValueError, match=r"the field given is not the interior field .* \(tolerance 1e-03\)"):
        exb.check_field(eq, RES, xr.scaled(field, *3 * [1 + 2e-3]))
    near = xr.scaled(field, *3 * [1 + 5e-4])
    faces = exb.check_field(eq, RES, near)
    with pytest.warns(UserWarning, match="the interior field of the field given differs from eq.bc by .* twice"):
        mass = exb.mass_matrix(eq, RES, near)
    assert 4e-4 < faces == mass.faces < 1e-3 and 1.2 < rel(mass.M, M) / faces < 2.2, (faces, rel(mass.M, M))
    with pytest.warns(UserWarning, match=r"tokamak_opt\.h5 differs from eq.bc by"):
        mass = exb.mass_matrix(eq.replace(bc=eq.bc * (1 + 5e-4)), RES)
    assert 4e-4 < mass.faces < 1e-3 and 1.2 < rel(mass.M, M) / mass.faces < 2.2, (mass.faces, rel(mass.M, M))
    name = r"tokamak_opt\.h5 is not the interior field of this equilibrium: "
    for changed, message in ((eq.replace(bc=eq.bc * (1 + 2e-3)), name + "on the"),
                             (eq.replace(bc=eq.bc.at[1].set(0.0)), name + r"on the .* region [012] .* by 1\.\de\+00"),
                             (eq.replace(mu=eq.mu * 1.2), name + "mu of region")):
        with pytest.raises(ValueError, match=message):
            mist2.assemble(changed, RES)
    other = exb.SpectreField(ref.load("w7x_vacuum")[0].meta["path"])
    with pytest.raises(ValueError, match=r"w7x_vacuum_opt\.h5 is not the file of this equilibrium: 3 volumes"):
        exb.mass_matrix(eq, RES, other)


def write_file(path, columns=10, group=True):
    """A file with the entries that ``exb.SpectreField`` reads: two volumes of Lrad = 4, two harmonics."""
    with h5py.File(path, "w") as h:
        for key, value in (("Nvol", 2), ("Lfreebound", 0), ("Mpol", 1), ("Lrad", [4, 4])):
            h[f"input/physics/{key}"] = np.atleast_1d(value)
        h["output/im"], h["output/in"], h["output/mu"] = [0, 1], [0, 0], [0.1, 0.2]
        if group:
            for key in ("Ate", "Ato", "Aze", "Azo"):
                h[f"vector_potential/{key}"] = np.ones((2, columns))
    return str(path)


def test_fields_that_cannot_be_used(tmp_path):
    """The other refusals of a field, with their messages. A file without the group vector_potential; a file whose
    vector potential has not sum of Lrad + 1 radial coefficients (another layout); the file of an equilibrium that
    is not found; a field that is not finite (refused by the guard, a difference of inf); a field that is that of
    the equilibrium on the faces and zero inside, which the guard passes and the minimisation refuses, its
    quadratic form being NaN. Last, a field that is not stellarator symmetric, J B^i times 1 + 1e-4 sin(theta):
    the part of the weights that the real form discards is returned (1.0e-4; 1e-16 for the symmetric field)."""
    assert exb.SpectreField(write_file(tmp_path / "good.h5")).lrad.tolist() == [4, 4]
    with pytest.raises(ValueError, match=r"none\.h5 has no group vector_potential"):
        exb.SpectreField(write_file(tmp_path / "none.h5", group=False))
    with pytest.raises(ValueError, match=r"short\.h5: vector potential of shape \(2, 9\), not .* \(2, 10\)"):
        exb.SpectreField(write_file(tmp_path / "short.h5", columns=9))
    eq, field, res, _ = torus(1e2)
    absent = eq.replace(info=type(eq.info)({**eq.meta, "path": str(tmp_path / "absent.h5")}))
    with pytest.raises(ValueError, match=r"absent\.h5, is not found .* give field="):
        mist2.assemble(absent, res)
    with pytest.raises(ValueError, match="differs from eq.bc by inf of rms"):
        exb.mass_matrix(eq, res, xr.Changed(field, lambda JB, r: JB * np.nan))
    inside = xr.Changed(field, lambda JB, r: JB * np.isin(r, (0.0, 1.0))[:, None, None])
    with pytest.raises(ValueError, match="E x B matrix of region 0: the quadratic form in psi is not positive"):
        exb.mass_matrix(eq, res, inside)
    theta = np.asarray(angles(eq, res)[0])
    with pytest.warns(UserWarning, match="differs from eq.bc by"):
        mass = exb.mass_matrix(eq, res, xr.Changed(field, lambda JB, r: JB * (1 + 1e-4 * np.sin(theta))))
    assert 1e-5 < mass.defect < 1e-3 and exb.mass_matrix(eq, res, field).defect < 1e-12, mass.defect


def test_mode_number_and_wall_given_in_the_call():
    """Identity. n0 and wall given to ``exb.mass_matrix`` and to ``mist2.assemble`` in place of those of the
    resolution are numbers of the programs: the matrix is that of the resolution which holds them, bit for bit, and
    H that of the area matrix at the same numbers. Tokamak, |m| <= 4, n0 = 2 in place of 1 and the wall at 0.6 in
    place of 0.7 (the wall does not enter M).

    Control: the matrix of n0 = 1 is 0.51 away."""
    eq = ref.load("tokamak")[0]
    other = replace(RES, n0=2, wall=0.6)
    M = exb.mass_matrix(eq, other).M
    assert np.array_equal(exb.mass_matrix(eq, RES, n0=2).M, M)
    assert np.array_equal(exb.mass_matrix(eq, RES, n0=2, wall=0.6).M, M)
    op, area = mist2.assemble(eq, RES, n0=2, wall=0.6), mist2.assemble(eq, replace(other, mass_norm="area"))
    assert np.array_equal(np.asarray(op.M), M) and np.array_equal(op.mn, area.mn)
    assert np.array_equal(np.asarray(op.H), np.asarray(area.H))
    assert rel(exb.mass_matrix(eq, RES).M, M) > 1e-2


@pytest.mark.parametrize("name", ref.params())
def test_matrix_is_symmetric_positive_definite_and_block_tridiagonal(name):
    """Identities on every reference case. M = M' exactly, positive definite, no block beyond the neighbouring
    interfaces, no discarded part of the weights beyond rounding. H has as many negative eigenvalues on M as on the
    area matrix (Sylvester). With a file, ``mist2.assemble`` gives this matrix and H, H_bend, H_curv, fold and defect
    of the area matrix bit for bit: the program of H is shared."""
    eq, res, _ = case(name)
    area, mass = matrices(name)
    M, H = mass.M, np.asarray(area.H)
    N, L = eq.regions - 1, len(res.labels(eq.nfp))
    assert M.shape == H.shape == (N * L, N * L) and np.array_equal(M, M.T)
    values = np.linalg.eigvalsh(M)
    blocks = M.reshape(N, L, N, L)
    far = max((np.abs(blocks[a, :, b]).max() for a in range(N) for b in range(N) if abs(a - b) > 1), default=0.0)
    assert values[0] > 0 and far == 0 and mass.defect < 1e-12
    assert all(np.abs(blocks[a, :, a + 1]).max() > 0 for a in range(eq.plasma_regions - 1 - (not eq.free)))
    w = eigh(H, M, eigvals_only=True)
    assert np.sum(w < 0) == np.sum(np.linalg.eigvalsh(H) < 0) == np.sum(ref.spectrum(area) < 0)
    if name.startswith("cylinder"):
        return
    op = mist2.assemble(eq, res)
    assert np.array_equal(np.asarray(op.M), M) and np.array_equal(op.mn, area.mn)
    for a, b in zip(op, area):
        if a is not op.M and a is not op.mn:
            assert np.array_equal(np.asarray(a), np.asarray(b))
    assert rel(M, np.asarray(area.M)) > 0.3


STORED = {  # six lowest eigenvalues of H on the E x B matrix in the windows of ``case`` (default radial setting)
    "tokamak": [-5.250294302e-06, -1.771304871e-06, 1.57580504e-06, 2.967706633e-06, 8.868202684e-06, 1.58713592e-05],
    "w7x_vacuum": [0.003861823898, 0.01476697227, 0.105720778, 0.1586587943, 0.467876349, 0.5081581145],
    "ncsx_p1.00": [9.128421234e-05, 0.00149909043, 0.007410909076, 0.01202943812, 0.01767738877, 0.0188635406],
}
# an earlier, independent implementation in complex arithmetic, its values as printed to six significant digits:
# W7-X with the pad (6, 4); tokamak with grid 96, order 8, three elements, axis_order 12
EARLIER = {
    "w7x_vacuum": (dict(exb_pad=(6, 4)), [0.00386183, 0.014767, 0.105721, 0.158659, 0.467879, 0.508163]),
    "tokamak": (dict(grid=96, order=8, elements=3, axis_order=12),
                [-5.25029e-06, -1.7713e-06, 1.57581e-06, 2.96771e-06]),
}


@pytest.mark.parametrize("name", ref.params(tuple(STORED), fast=("tokamak", "ncsx_p1.00")))
def test_stored_eigenvalues(name):
    """Regression. The six lowest eigenvalues of H on the E x B matrix against the values stored with this file,
    and, at the settings of an earlier independent implementation, against its values: they were printed to six
    significant digits, and the tolerance is 0.6 of a unit of the sixth digit of each (the rounding is half a
    unit; the matrices of the two implementations agree to 1e-15)."""
    w = lowest(name)
    np.testing.assert_allclose(w, STORED[name], rtol=1e-7, atol=1e-9 * np.abs(w).max())
    if name in EARLIER:
        eq, res, _ = case(name)
        setting, values = EARLIER[name]
        res = replace(res, **setting)
        H = np.asarray(mist2.assemble(eq, replace(res, mass_norm="area")).H)
        got = eigh(H, exb.mass_matrix(eq, res).M, eigvals_only=True)[: len(values)]
        unit = 10.0 ** (np.floor(np.log10(np.abs(values))) - 5)
        assert np.all(np.abs(got - values) < 0.6 * unit), (got - values) / unit


@pytest.mark.parametrize("name", ref.params(("tokamak", "ncsx_p1.00", "w7x_vacuum"), fast=("tokamak",)))
def test_convergence_in_the_window_and_in_the_radial_functions_of_psi(name):
    """The defaults. Six lowest eigenvalues, relative to the largest of them: at the default pad against three more
    harmonics of psi in m and two more in j, on the angular grid that the wider window needs (tokamak 2.7e-9, NCSX
    and W7-X 6.7e-4: the window of psi is what limits the stellarators); at the default radial functions of psi
    against two degrees more (1.1e-11, 1.2e-10, 1.8e-6); and ``mist2.convergence`` on the E x B matrix, the next
    finer radial setting of the response with psi following (3.7e-10, 6.1e-7, 5.5e-7 at most). Its values at ``res``
    are those of scipy on the same matrices to the rounding of two eigensolvers: 3e-10 to 1.4e-9 of the lowest
    eigenvalue of NCSX from run to run on the A100, the size that its conditioning gives (9e-5 in a spectrum that
    reaches 3.6e3, times the rounding unit: 4e-9). The tolerance is that of the stored values, 1e-7."""
    eq, res, _ = case(name)
    area, _ = matrices(name)
    H, w = np.asarray(area.H), lowest(name)
    change = lambda H, M, w: float(np.abs(eigh(H, M, eigvals_only=True)[:6] - w).max() / np.abs(w).max())
    psi = exb.discretisation(res, eq)
    richer = psi._replace(order=psi.order + 2, quad=psi.quad + 2, axis_order=psi.axis_order + 2,
                          axis_quad=psi.axis_quad + 2)
    radial = change(H, exb.mass_matrix(eq, res, psi=richer).M, w)
    pad = (res.exb_pad[0] + 3, res.exb_pad[1] + 2)
    wide = replace(res, exb_pad=pad, grid=max(res.grid, 2 * int(np.ptp(res.m_range) + 2 * pad[0]) + 2))
    Hw = np.asarray(mist2.assemble(eq, replace(wide, mass_norm="area")).H)
    ww = eigh(Hw, exb.mass_matrix(eq, wide).M, eigvals_only=True)[:6]
    window = change(Hw, exb.mass_matrix(eq, replace(wide, exb_pad=res.exb_pad)).M, ww)
    conv = mist2.convergence(eq, res, k=4)
    np.testing.assert_allclose(conv.values, w[:4], rtol=1e-7)
    assert conv.resolution.mass_norm == "exb" and conv.resolution == res.finer()
    assert window < 2e-3 and radial < 1e-5 and np.abs(conv.change).max() < 1e-5


def test_exb_is_an_option_of_the_resolution_and_of_the_command_line(capsys):
    """Identity. ``mass_norm = "exb"`` with ``exb_pad``: part of the resolution, kept by ``finer`` and ``rule``,
    and no part of the key of the program of H beyond the name of the matrix. The window of psi is the window of
    eta and the pad on each side, in m only for an axisymmetric equilibrium; its radial functions follow the
    resolution and ``finer``. ``check`` asks for a pad of two non-negative whole numbers (2.5 is refused, not
    truncated) and for an angular grid above
    twice the largest difference of two harmonics of psi, and says which: the reference window of the tokamak,
    |m| <= 10, needs more than 64 points with the default pad."""
    eq = torus(1e2)[0]
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32)
    e = replace(res, mass_norm="exb", exb_pad=[2, 1])
    assert res.exb_pad == mist2.Resolution().exb_pad == (6, 3) and e.exb_pad == (2, 1) and hash(e) != hash(res)
    e.check(eq)
    assert op2._program_key(e).mass_norm == "exb" != op2._program_key(res).mass_norm
    assert op2._program_key(replace(e, exb_pad=(1, 0), n0=7, wall=0.5)) == op2._program_key(e)
    for other in (e.finer(), e.rule(eq)):
        assert other.mass_norm == "exb" and other.exb_pad == (2, 1)
    win = e.exb_window(False)
    assert (win.m_range, win.j_range) == ((0, 6), (-2, 2)) and replace(win, m_range=e.m_range, j_range=e.j_range) == e
    assert (e.exb_window(True).m_range, e.exb_window(True).j_range) == ((0, 6), (-1, 1))
    psi, fine = exb.discretisation(e, eq), exb.discretisation(e.finer(), eq)
    assert len(psi.window.labels(eq.nfp)) == 7 * 3 and psi.window.grid == 32  # the torus is axisymmetric
    assert (psi.order, psi.quad, psi.axis_order) == (e.order + 2, e.order + 6, e.zernike_order + 2)
    assert psi.axis_quad == psi.axis_order + 8 + 3  # M = 6: ceil(M / 2) = 3
    assert (fine.order, fine.axis_order, fine.window) == (psi.order, psi.axis_order + 4, psi.window)
    tokamak, ncsx = ref.load("tokamak")[0], ref.load("ncsx_p1.00")[0]
    assert len(exb.discretisation(replace(e, n0=-1), ncsx).window.labels(ncsx.nfp)) == 7 * 5
    for pad in ((-1, 0), (2, -1), (2,), (1, 2, 3), (2.5, 1), 6, None):
        with pytest.raises(ValueError, match="exb_pad must be two non-negative whole numbers"):
            replace(e, exb_pad=pad).check(eq)
    assert replace(e, exb_pad=(2.0, np.int64(1))) == e
    with pytest.raises(ValueError, match=r'mass_norm = "exb" with exb_pad = \(6, 3\) needs grid > 28'):
        replace(e, exb_pad=(6, 3), grid=28).check(eq)
    replace(e, exb_pad=(6, 3), grid=29).check(eq)
    window = ref.load("tokamak")[1]
    with pytest.raises(ValueError, match=r"exb_pad = \(6, 3\) needs grid > 64"):
        mist2.Resolution(**window, mass_norm="exb").check(tokamak)
    mist2.Resolution(**{**window, "grid": 65}, mass_norm="exb").check(tokamak)
    mist2.Resolution(**window, mass_norm="exb", exb_pad=(5, 9)).check(tokamak)  # axisymmetric: no pad in j
    replace(res, exb_pad=(40, 40)).check(eq)  # the pad of another matrix is not tested
    with pytest.raises(ValueError, match='mass_norm must be "area" or "kinetic" or "exb"'):
        replace(res, mass_norm="ExB").check(eq)
    parse = lambda *args: cli._resolution(cli._parser().parse_args([*args]))
    for command in (["spectrum", "eq.h5", "out.npz"], ["rwm", "eq.h5"], ["grad", "eq.h5", "out.npz"]):
        assert parse(*command, "--mass-norm", "exb") == mist2.Resolution(mass_norm="exb")
        assert parse(*command, "--mass-norm", "exb", "--exb-pad", "4", "2") == mist2.Resolution(mass_norm="exb",
                                                                                                 exb_pad=(4, 2))
        with pytest.raises(SystemExit):
            parse(*command, "--exb-pad", "4")
        assert "expected 2 arguments" in capsys.readouterr().err


def test_what_the_exb_matrix_refuses():
    """Every refusal, with its message: a conducting core (axis = "cut"); an equilibrium without a file and without
    a field; the block route; derivatives; a mode number, a wall or a leaf of the equilibrium (rz, bc, mu) traced by
    jit, vmap, grad or jacfwd; and a field that is not the
    field of the equilibrium on the faces of its regions, named with the face and the region (the field of another
    equilibrium given by hand; the file of an equilibrium whose interface was moved after loading)."""
    eq, field, res, _ = torus(1e2)
    with pytest.raises(ValueError, match="this equilibrium has no file .* give field="):
        mist2.assemble(eq, res)
    with pytest.raises(ValueError, match="this equilibrium has no file"):
        exb.mass_matrix(eq, res)
    with pytest.raises(ValueError, match="this equilibrium has no file"):
        mist2.convergence(eq, res)
    cut = replace(res, axis="cut", axis_radius=1e-2, axis_elements=2, axis_order=None)
    for call in (cut.check, lambda e: mist2.assemble(e, cut), lambda e: exb.mass_matrix(e, cut, field)):
        with pytest.raises(ValueError, match='mass_norm = "exb" needs axis = "zernike"'):
            call(eq)
    with pytest.raises(NotImplementedError, match='mass_norm = "exb" needs the dense route, mist2.assemble'):
        mist2.blocks.assemble(eq, res)
    for call in (lambda: sensitivity.value_and_grad(eq, res),
                 lambda: sensitivity.directional_derivative(eq, res, eq)):
        with pytest.raises(NotImplementedError, match="is not traced and has no derivatives"):
            call()
    with pytest.raises(TypeError, match='the E x B matrix \\(mass_norm = "exb"\\) is not traced'):
        jax.jit(lambda n0: exb.mass_matrix(eq, res, field, n0=n0).M)(50.0)
    with pytest.raises(TypeError, match="is not traced"):
        jax.jit(lambda wall: exb.mass_matrix(eq, res, field, wall=wall).M)(0.5)
    with pytest.raises(TypeError, match="is not traced"):
        jax.vmap(lambda n0: mist2.assemble(eq, res, n0=n0).M)(jnp.array([50.0, 150.0]))
    for leaf in ("rz", "bc", "mu"):
        with pytest.raises(TypeError, match="is not traced"):
            jax.grad(lambda x: jnp.sum(mist2.assemble(eq.replace(**{leaf: x}), res).M))(getattr(eq, leaf))
        with pytest.raises(TypeError, match="is not traced"):
            jax.jacfwd(lambda x: exb.mass_matrix(eq.replace(**{leaf: x}), res, field).M)(getattr(eq, leaf))
    other = xr.CylinderField(ref.RADII, [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), Region(0.0, 0.95, 0.52)], 1e2)
    with pytest.raises(ValueError, match="the field given is not the interior field of this equilibrium: on the "
                                         "inner face of region 2 its tangential field differs from eq.bc by"):
        exb.mass_matrix(eq, res, other)
    name = "tokamak"
    eq, res, field = case(name)
    moved = eq.replace(rz=eq.rz.at[3].mul(1.01))
    with pytest.raises(ValueError, match=r"tokamak_opt\.h5 is not the interior field of this equilibrium: on the "
                                         r"(inner|outer) face of region [23]"):
        mist2.assemble(moved, res)
    assert exb.face_errors(moved, res, field)[2, 1] > 10 * exb.FACE_TOLERANCE


WINDOW = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7"]
RES = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7, mass_norm="exb")
AREA_KEYS = {"H", "M", "H_bend", "H_curv", "mn", "ritz", "vectors", "skew", "raw_residual", "weights", "pressure",
             "fold", "defect"}  # of ``mist2 spectrum`` with the area matrix (tests/test_mist2_cli.py)


def fields(line):
    """The key=value fields of a printed line."""
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def growth_lines(printed, tau):
    """The lines that the E x B matrix adds to the output of a command, as (label, lambda, gamma tau_A)."""
    lines = printed.splitlines()
    start = lines.index(f"E x B matrix: tau_A={tau:.8g}") + 1
    out = []
    for line in lines[start:]:
        f = fields(line)
        if not line.startswith("  lambda_") or list(f)[1:] != ["gamma_tau_A"]:
            break
        out.append((list(f)[0], float(f[list(f)[0]]), float(f["gamma_tau_A"])))
    return out


def test_spectrum_with_the_exb_matrix(tmp_path, capsys):
    """``mist2 spectrum --mass-norm exb`` on the tokamak (nine harmonics, wall at 0.7) against ``mist2.assemble``
    (the matrices, equal) and scipy.linalg.eigh of its H on M. The file has the keys of the area matrix and
    ``mass_norm``, ``tau_A``; after the lines of the area matrix the command prints "E x B matrix", tau_A and, for
    the --modes lowest eigenvalues, lambda and gamma tau_A = sqrt(-lambda) tau_A, then the difference of the field
    of the file from eq.bc on the faces, which the file holds as ``exb_faces``. ``--exb-pad`` is the pad of the
    resolution. ``mist2 grad`` has no derivatives of this matrix and says so."""
    eq = ref.load("tokamak")[0]
    path = str(ref.ROOT / ref.CASES["tokamak"]["path"])
    op = mist2.assemble(eq, RES)
    H, M = np.asarray(op.H), np.asarray(op.M)
    w = eigh(H, M, eigvals_only=True)
    out = tmp_path / "spectrum.npz"
    cli.main(["spectrum", path, str(out), *WINDOW, "--mass-norm", "exb", "--modes", "4"])
    data = np.load(out)
    assert set(data.files) == AREA_KEYS | {"mass_norm", "tau_A", "exb_faces"}
    tau = mist2.alfven_time(eq)
    assert str(data["mass_norm"]) == "exb" and float(data["tau_A"]) == tau
    assert float(data["exb_faces"]) == exb.mass_matrix(eq, RES).faces < 1e-9
    saved = (("H", H), ("M", M), ("H_bend", op.H_bend), ("H_curv", op.H_curv), ("mn", op.mn), ("fold", op.fold))
    for key, a in saved:
        np.testing.assert_array_equal(data[key], np.asarray(a))
    np.testing.assert_allclose(data["ritz"], w, rtol=0, atol=1e-12 * np.abs(w).max())
    V = data["vectors"]
    np.testing.assert_allclose(V.T @ M @ V, np.eye(len(w)), rtol=0, atol=1e-11)
    printed = capsys.readouterr().out
    assert f"field of the file against eq.bc on the faces of the regions: {float(data['exb_faces']):.3g}" in printed
    lines = growth_lines(printed, tau)
    assert [label for label, _, _ in lines] == [f"lambda_{i}" for i in range(4)]
    np.testing.assert_allclose([value for _, value, _ in lines], w[:4], rtol=1e-7)
    np.testing.assert_allclose([gamma for _, _, gamma in lines], np.sqrt(np.maximum(-w[:4], 0)) * tau, rtol=1e-7)
    assert w[0] < 0 < w[3] and lines[0][2] > 0 and lines[3][2] == 0
    cli.main(["spectrum", path, str(out), *WINDOW, "--mass-norm", "exb", "--exb-pad", "2", "5"])
    padded = np.load(out)["M"]
    np.testing.assert_array_equal(padded, exb.mass_matrix(eq, replace(RES, exb_pad=(2, 5))).M)
    assert 0 < rel(padded, M) < 1e-3 and "kinetic matrix" not in capsys.readouterr().out
    with pytest.raises(NotImplementedError, match="is not traced and has no derivatives"):
        cli.main(["grad", path, str(tmp_path / "grad.npz"), *WINDOW, "--mass-norm", "exb"])


@pytest.mark.slow
def test_rwm_with_the_exb_matrix(tmp_path, capsys):
    """``mist2 rwm --mass-norm exb``: the wall modes have no inertia, so the rates are those of the area matrix, and
    the two reference spectra (ideal wall, no wall) are on the E x B matrix; the file gains ``mass_norm`` and
    ``tau_A`` and ``exb_faces`` and the command prints lambda and gamma tau_A of the two lowest."""
    eq = ref.load("tokamak")[0]
    path = str(ref.ROOT / ref.CASES["tokamak"]["path"])
    tau = mist2.alfven_time(eq)
    out = tmp_path / "rwm.npz"
    cli.main(["rwm", path, *WINDOW, "--outer", "0.9", "--out", str(out), "--mass-norm", "exb"])
    data = np.load(out)
    assert str(data["mass_norm"]) == "exb" and float(data["tau_A"]) == tau and float(data["exb_faces"]) < 1e-9
    rw, rw_area = resistive_wall(eq, RES, 0.9), resistive_wall(eq, replace(RES, mass_norm="area"), 0.9)
    np.testing.assert_allclose(data["rates"], rw_area.rates, rtol=0, atol=1e-12 * np.abs(rw_area.rates).max())
    op = mist2.assemble(eq, RES)
    w = eigh(np.asarray(op.H), np.asarray(op.M), eigvals_only=True)
    np.testing.assert_allclose(data["ideal_wall"], w, rtol=0, atol=1e-12 * np.abs(w).max())
    np.testing.assert_allclose(data["no_wall"], rw.no_wall, rtol=0, atol=1e-12 * np.abs(w).max())
    assert rw.unstable == rw_area.unstable and abs(rw_area.ideal_wall[0] / w[0] - 1) > 0.1
    lines = growth_lines(capsys.readouterr().out, tau)
    assert [label for label, _, _ in lines] == ["lambda_ideal_wall", "lambda_no_wall"]
    np.testing.assert_allclose([value for _, value, _ in lines], [rw.ideal_wall[0], rw.no_wall[0]], rtol=1e-7)
