"""Assembled operator of mist2: against MIST, against the exact cylinder, and its own guarantees.

MIST reference: Hermitian part of H with 112 radial steps and the axis cut at 1e-4 (tests/mist2_reference.py);
its own error is about 1e-8 of the axis block. The exact reference is the multi-region cylinder of
tests/cylinder.py embedded in a torus of aspect ratio 100, as in tests/test_cylinder.py. Then exact symmetry and
the diagnostics (fold indicator, symmetry defect), the guards of ``Resolution.check``, the mirror image with a
negative Jacobian, the ordering of the spectrum in the wall position, wide windows, the Gauss rules, and the mode
number, the wall and the batches of regions in one compiled program.
"""
import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
import mist2
from mist import geometry as geo
from mist import pressure
from mist.io import from_arrays
from mist2 import blocks, fourier, node, radial, region, sensitivity
from mist2 import fields as fld
from mist2 import operator as op2
from tests import cylinder as cyl
from tests import mist2_reference as ref

herm, rel = ref.herm, ref.rel
Region = cyl.Region
R0, NFP = ref.R0, ref.NFP
WINDOW = dict(n0=50, m_range=(1, 4), j_range=(-1, 1), grid=32)  # of tests/test_cylinder.py
FREE_RADII = np.array([0.7, 1.0, 1.6])  # two interfaces (the second is the plasma boundary), then the wall
REGIONS = [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), Region(0, 0.95, 0.5)]  # the last one is vacuum
DEFECT = 1.5e-14  # symmetry defect of the reference equilibria: measured <= 1.5e-15 in every radial setting


def _compare(name, setting, wall, tol_H, tol_eig, tol_min):
    Href, Mref, Cref, lam = ref.reference_operator(name, wall)
    op = ref.operator(name, setting, wall)
    H, ev = np.asarray(op.H), ref.spectrum(op)
    assert rel(H, Href) < tol_H, (wall, rel(H, Href))
    assert np.abs(ev - lam).max() < tol_eig * np.abs(lam).max(), (wall, np.abs(ev - lam).max() / np.abs(lam).max())
    assert abs(ev[0] - lam[0]) < tol_min * abs(lam[0]) and ev[0] * lam[0] > 0, (wall, ev[0], lam[0])
    assert rel(np.asarray(op.M), Mref) < 2e-15  # measured <= 1.9e-16
    # H_curv is the difference of the two sides of every interface: 1.4e-4 of one side in the vacuum fields of NCSX
    # and W7-X, where rounding (2e-16 of one side) may therefore reach 1.6e-12. Measured: at most 1.1e-13, and
    # 4.3e-14 to 1.5e-12 from run to run on ncsx_vac
    assert rel(np.asarray(op.H_curv), herm(Cref).real) < 1e-11
    np.testing.assert_allclose(np.asarray(op.H_bend) + np.asarray(op.H_curv), H, rtol=0, atol=1e-14 * np.abs(H).max())
    np.testing.assert_array_equal(np.asarray(op.mn), ref.reference(name).mn)


@pytest.mark.parametrize("name", ref.params())
def test_default_operator_matches_mist(name):
    """(E, p, q) = (2, 6, 6), the Zernike order of the window (8; 9 on the tokamak with |m| <= 10). Measured: H
    3.2e-11 to 1.8e-7 (W7-X: floor of the Zernike element), eigenvalues 1.4e-7 of the largest, lambda_min 1.4e-6
    (ncsx_p1.00, lambda_min / lambda_max = 1.7e-7)."""
    eq = ref.load(name)[0]
    for wall in ref.walls(eq):
        _compare(name, "default", wall, 1e-6, 1e-6, 1e-5)
    if eq.free:  # control: the wall at 0.5 against the reference with the wall at 1 (measured 7.4e-2 and 0.28)
        assert rel(np.asarray(ref.operator(name, "default", 0.5).H), ref.reference_operator(name, 1.0)[0]) > 1e-2


@pytest.mark.parametrize("name", ref.params())
def test_accurate_operator_matches_mist(name):
    """Zernike disc of radius 0.1 (order 6) and 3 uniform annular elements in the axis region. Measured: H <= 6.4e-9,
    eigenvalues <= 4.7e-9 of the largest, lambda_min <= 1.6e-7: the level of the reference itself."""
    for wall in ref.walls(ref.load(name)[0]):
        _compare(name, "accurate", wall, 4e-8, 3e-8, 1e-6)


@pytest.mark.parametrize("name", ref.params())
def test_operator_with_the_closure_of_mist_matches_mist(name):
    """Conducting core of radius 1e-4 as in the reference, degree 10. Measured: H <= 6.3e-10, eigenvalues <= 1.2e-9
    of the largest, lambda_min <= 1.8e-7 (ncsx_p1.00): the error of the reference."""
    for wall in ref.walls(ref.load(name)[0]):
        _compare(name, "cut0.0001", wall, 3e-9, 6e-9, 1e-6)


@pytest.mark.parametrize("name", ref.params())
def test_operator_is_real_and_symmetric_with_clean_diagnostics(name):
    eq = ref.load(name)[0]
    op = ref.operator(name, "default", ref.walls(eq)[-1])
    N, L = eq.regions - 1, len(op.mn)
    for a in (op.H, op.M, op.H_bend, op.H_curv):
        assert a.dtype == jnp.float64 and a.shape == (N * L, N * L)
    H, M = np.asarray(op.H), np.asarray(op.M)
    assert np.array_equal(H, H.T) and np.array_equal(M, M.T)
    assert np.linalg.eigvalsh(M).min() > 0
    fold = np.asarray(op.fold)
    assert fold.shape == (eq.regions,) and np.all(fold > 0)
    assert float(op.defect) < DEFECT  # discarded parity part of the convolutions
    # radial nodes down to r = 1e-7 in the axis region, where v^a and its rounding error grow as 1 / r: the defect
    # is relative to the size of v^a there (measured <= 1.5e-15; 2.1e-9 for the absolute part on ncsx_p1.00)
    assert float(ref.operator(name, "limit").defect) < DEFECT
    values = np.asarray(mist2.generalized_eigh(op.H, op.M)[0])
    np.testing.assert_allclose(values, ref.spectrum(op), rtol=0, atol=1e-13 * np.abs(values).max())  # 2.4e-15


def _jacobian_range(eq, res, i, r_end=1.0):
    """min(J) max(J) of region i with the default radial setting: over the radial Gauss nodes alone, and over the
    nodes and the two ends of the elements."""
    theta, zeta, _ = fourier.angles(eq, res)
    w = geo.wave(eq, theta, zeta)
    if i == 0:
        nodes, ends = radial.axis_rule(res.zernike_order, int(np.abs(res.labels(eq.nfp)[:, 0]).max()))[0], [1.0]
    else:
        edges = np.linspace(0, r_end, res.elements + 1)
        nodes = (edges[:-1, None] + np.diff(edges)[:, None] * (radial.gauss(res.order)[0] + 1) / 2).ravel()
        ends = [0.0, r_end]
    at = lambda r: float(node.jacobian_range(eq, w, eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), r))
    inside = min(at(r) for r in nodes)
    return inside, min([inside] + [at(r) for r in ends])


def test_fold_is_the_jacobian_range_on_the_nodes_and_the_ends_of_a_region():
    """Tokamak with the wall halfway in the vacuum region. Axis region: the nodes of the Gauss rule that follows the
    largest |m| of the window, and r = 1. Annular regions: the Gauss nodes and both ends (the wall in the vacuum
    region); the smallest value is on the inner end there, 0.954 and 0.992 of the smallest value on the nodes."""
    eq = ref.load("tokamak")[0]
    res = ref.resolution("tokamak")
    fold = np.asarray(ref.operator("tokamak", "default", 0.5).fold)
    for i, r_end in ((0, 1.0), (1, 1.0), (eq.regions - 1, 0.5)):
        inside, everywhere = _jacobian_range(eq, res, i, r_end)
        assert fold[i] == pytest.approx(everywhere, rel=1e-10), i
        if i:
            assert everywhere < 0.995 * inside, (i, everywhere, inside)


def _harmonic(eq, m, n=0):
    return int(np.where((eq.m_np == m) & (eq.n_np == n))[0][0])


def test_fold_reports_crossing_interfaces_and_inverted_regions():
    """Tokamak. Interface 2 moved outwards by a fraction of half the distance between interfaces 1 and 3: beyond 1
    it crosses interface 3 and the regions on its two sides fold (measured at 1.1: fold -1.3e-2 and -3.9e-2; at
    0.9: +2.6e-3 and +2.8e-3). Interfaces 2 and 3 exchanged: region 2 has the other orientation as a whole; its
    Jacobian keeps one sign and H is finite (fold -4.5e-2)."""
    eq = ref.load("tokamak")[0]
    res = ref.resolution("tokamak")
    rz = np.asarray(eq.rz)
    gap = abs(rz[3, _harmonic(eq, 1), 0] - rz[1, _harmonic(eq, 1), 0]) / 2

    def moved(fraction):
        d = np.zeros_like(rz)
        d[2, _harmonic(eq, 0), 0] = fraction * gap
        return mist2.assemble(eq.replace(rz=jnp.asarray(rz + d)), res)

    near = moved(0.9)
    assert np.all(np.asarray(near.fold) > 0) and np.all(np.isfinite(np.asarray(near.H)))
    fold = np.asarray(moved(1.1).fold)
    assert np.all(fold[1:3] < 0) and np.all(np.delete(fold, [1, 2]) > 0), fold
    swapped = rz.copy()
    swapped[[2, 3]] = swapped[[3, 2]]
    swapped = eq.replace(rz=jnp.asarray(swapped))
    op = mist2.assemble(swapped, res)
    fold = np.asarray(op.fold)
    assert fold[2] < 0 and np.all(np.delete(fold, 2) > 0) and np.all(np.isfinite(np.asarray(op.H))), fold
    assert np.isnan(float(sensitivity.eigenvalue_fn(res)(swapped)))
    lam = ref.spectrum(ref.operator("tokamak"))
    assert float(sensitivity.eigenvalue_fn(res)(eq)) == pytest.approx(lam[0], abs=1e-12 * np.abs(lam).max())


def test_folded_region_with_a_finite_operator():
    """ncsx_p1.00 with interface 3 bent by its harmonic (m, n) = (3, 0), 0.6 times the distance to interface 4:
    region 3 folds (measured fold -1.9e-4) while H stays finite, with lambda_min = -0.65 in place of +7.2e-5.
    fold is the only report; the eigenvalue of ``mist2.sensitivity`` is NaN."""
    eq = ref.load("ncsx_p1.00")[0]
    res = ref.resolution("ncsx_p1.00")
    rz = np.asarray(eq.rz)
    d = np.zeros_like(rz)
    d[3, _harmonic(eq, 3), [0, 3]] = 0.6 * abs(rz[4, _harmonic(eq, 1), 0] - rz[3, _harmonic(eq, 1), 0])
    bent = eq.replace(rz=jnp.asarray(rz + d))
    op = mist2.assemble(bent, res)
    fold = np.asarray(op.fold)
    assert fold[3] < 0 and np.all(np.delete(fold, 3) > 0), fold
    assert np.all(np.isfinite(np.asarray(op.H))) and ref.spectrum(op)[0] < -0.1
    assert np.isnan(float(sensitivity.eigenvalue_fn(res)(bent)))


def test_fold_confined_to_a_layer_next_to_an_interface():
    """Torus cylinder with one interface given in the poloidal angle theta + delta sin(2 theta), which runs backwards
    over a short arc for delta > 1 / 2: the Jacobian is negative on the two faces of that interface and in a layer
    that the radial Gauss nodes do not reach. H is finite; the ends of the regions report the fold. Measured:
    interface at r = 1 with delta = 0.504: fold (16.5, -14.6, -14.6); interface at r = 0.7, the outer face of the
    axis region, with delta = 0.501: (-11.3, -1.8, 900), where the nodes of the axis region alone give +11.1 (the
    outermost one lies at 0.9966 of its radius and sees the fold from delta = 0.503 on)."""
    radii, harmonics = ref.RADII, 13
    regions = [Region(*g) for g in ref.REGIONS]
    base = cyl.torus_equilibrium(radii, regions, R0, NFP)
    theta = 2 * np.pi * np.arange(256) / 256
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32)

    def assembled(delta, interface):
        rz = np.zeros((4, harmonics + 1, 4))
        rz[:, 0, 0] = R0
        for i, a in enumerate(np.concatenate([[0.0], radii])):
            angle = theta + (delta * np.sin(2 * theta) if i == interface else 0.0)
            rz[i, 1:, 0] = (np.fft.rfft(a * np.cos(angle)) / 128).real[1:harmonics + 1]
            rz[i, 1:, 3] = -(np.fft.rfft(a * np.sin(angle)) / 128).imag[1:harmonics + 1]
        bc = np.zeros((3, 2, harmonics + 1, 4))
        bc[:, :, :2] = np.asarray(base.bc)
        eq = from_arrays(rz, bc, np.asarray(base.mu), np.asarray(base.pressure), NFP, tuple(range(harmonics + 1)),
                         (0,) * (harmonics + 1))
        return mist2.assemble(eq, res)

    for interface, delta, folded in ((2, 0.504, [1, 2]), (1, 0.501, [0, 1])):
        assert np.all(np.asarray(assembled(0.4, interface).fold) > 0)
        op = assembled(delta, interface)
        fold = np.asarray(op.fold)
        assert np.all(fold[folded] < 0) and np.all(np.delete(fold, folded) > 0), fold
        assert np.all(np.isfinite(np.asarray(op.H)))


def test_check_guards():
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, R0, NFP, free=True)
    fixed = cyl.torus_equilibrium(FREE_RADII, REGIONS, R0, NFP)
    res = mist2.Resolution(**WINDOW)
    res.check(eq)
    mist2.Resolution(**WINDOW, wall=0.5, axis_order=6, axis_radius=0.1, axis_elements=3).check(eq)
    mist2.Resolution(**WINDOW, order=10, axis="cut", axis_radius=1e-4, axis_elements=8).check(fixed)
    mist2.Resolution(**WINDOW, quad=8, axis_quad=14).check(eq)  # 14 = axis_order + 4 + ceil(4 / 2): the default rule

    def rejected(equilibrium, given=(None, None), **kw):
        """Refused by check and by assemble; ``given``: n0 and wall as arguments in place of those of the resolution."""
        res = mist2.Resolution(**{**WINDOW, **kw})
        with pytest.raises(ValueError):
            res.check(equilibrium, *given)
        with pytest.raises(ValueError):
            mist2.assemble(equilibrium, res, *given)

    # stellarator symmetry: one odd harmonic of the geometry (Rbs) or of the field (Btomn) at 1e-6 of the largest
    rz, bc = np.array(eq.rz), np.array(eq.bc)
    rz[1, 1, 1] = 1e-6 * np.abs(rz).max()
    bc[1, 0, 1, 1] = 1e-6 * np.abs(bc).max()
    odd_rz, odd_bc = eq.replace(rz=jnp.asarray(rz)), eq.replace(bc=jnp.asarray(bc))
    rejected(odd_rz)
    rejected(odd_bc)
    # a traced leaf cannot be tested; the other one still is
    with pytest.raises(ValueError):
        jax.grad(lambda b: (res.check(odd_rz.replace(bc=b)), jnp.sum(b))[1])(eq.bc)
    with pytest.raises(ValueError):
        jax.grad(lambda r: (res.check(odd_bc.replace(rz=r)), jnp.sum(r))[1])(eq.rz)
    jax.grad(lambda b: (res.check(eq.replace(bc=b)), jnp.sum(b))[1])(odd_bc.bc)
    # with every leaf traced nothing is tested and the discarded parts are reported: measured 2.4e-4 and 1.0e-4
    for asymmetric in (odd_rz, odd_bc):
        assert float(jax.jit(lambda e: mist2.assemble(e, res).defect)(asymmetric)) > 1e-5
    # mist2.sensitivity tests the equilibrium and the resolution before it traces them
    for equilibrium, refused in ((odd_rz, res), (eq, replace(res, n0=100)), (eq, replace(res, wall=1.5))):
        with pytest.raises(ValueError):
            sensitivity.value_and_grad(equilibrium, refused)
    with warnings.catch_warnings():  # a field that vanishes is symmetric
        warnings.simplefilter("error")
        res.check(eq.replace(bc=0 * eq.bc))
    # the guards of mist.Resolution, for the values of the resolution and for those given as arguments
    rejected(eq, n0=100)  # trivial Floquet sector
    rejected(eq, given=(100, None))
    rejected(eq, given=(jnp.asarray(0.0), None))
    rejected(eq, wall=1.5)
    rejected(eq, given=(None, 1.5))
    rejected(eq, given=(None, 0.0))
    rejected(fixed, wall=0.5)  # the fixed boundary is the wall
    rejected(fixed, given=(None, 0.5))
    rejected(eq, m_range=(1, 20))  # 32 angular points alias the differences of the mode numbers
    # radial resolution
    rejected(eq, order=0)
    rejected(eq, elements=0)
    rejected(eq, quad=5)  # fewer Gauss points than the degree 6
    rejected(eq, region_batch=0)
    rejected(eq, axis="disc")
    rejected(eq, axis_order=0)
    rejected(eq, axis_quad=13)  # fewer points than the default rule: 12 leave 2.5e-3 of the axis block at |m| <= 30
    rejected(eq, axis_radius=0.0)
    rejected(eq, axis_radius=1.5, axis_elements=1)
    rejected(eq, axis_radius=0.5)  # annular elements are needed outside the disc
    rejected(eq, axis_elements=2)  # and only there
    rejected(eq, axis="cut")  # a conducting core needs a radius below 1
    rejected(eq, axis="cut", axis_radius=0.01)  # and elements


def test_default_axis_order_follows_the_window():
    """Identity. ``axis_order=None``, the default: the Zernike element has min(16, max(8, ceil(M / 2) + 4)) interior
    functions per harmonic, M the largest |m| of the window; a number is used as given. The tables of the element,
    its Gauss rule, ``finer``, ``check``, the key of the compiled programs and ``fields.field_resolution`` read the
    order of the window. NCSX at finite pressure with |m| <= 12, n = -1: the default is the program and the matrix
    of axis_order=10 in ``assemble``, ``blocks.assemble`` (measured: 2.6e-16 of H) and ``mode_fields``;
    axis_order=8 differs by 2.4e-8 of H."""
    order = lambda **kw: mist2.Resolution(**kw).zernike_order
    assert mist2.Resolution().axis_order is None and order() == 9  # m0 +- band: |m| <= 9
    assert [order(m_range=(-M, M)) for M in (0, 3, 8, 9, 10, 14, 20, 22, 24, 40)] == [8, 8, 8, 9, 9, 11, 14, 15, 16, 16]
    assert order(m_range=(-20, 3)) == order(m_range=(3, 20)) == 14 and order(m0=20, band=4) == 16
    assert order(m_range=(-20, 20), axis_order=8) == 8 and order(m_range=(-2, 2), axis_order=20) == 20

    eq = ref.load("ncsx_p1.00")[0]
    res = mist2.Resolution(n0=-1, m_range=(-12, 12), j_range=(0, 0), grid=64)
    given = replace(res, axis_order=10)
    assert res.zernike_order == 10 and op2._program_key(res) == op2._program_key(given)
    for r in (res, given, replace(res, axis_order=8), replace(res, axis_order=13)):
        N = r.zernike_order
        rho, _, A, _ = region.tables(r, eq.nfp)[0]
        assert A.shape[-1] == N + 1 and len(rho) == radial.axis_points(N, 12) == N + 4 + 6
        assert r.finer().axis_order == N + 4 and fld.field_resolution(r).axis_order == max(N, 16)
        replace(r, axis_quad=N + 10).check(eq)
        with pytest.raises(ValueError, match="axis_quad"):
            replace(r, axis_quad=N + 9).check(eq)

    H = np.asarray(mist2.assemble(eq, given).H)
    programs = op2._assemble_jit._cache_size()
    np.testing.assert_array_equal(np.asarray(mist2.assemble(eq, res).H), H)
    assert op2._assemble_jit._cache_size() == programs
    assert rel(np.asarray(mist2.assemble(eq, replace(res, axis_order=8)).H), H) > 1e-8
    assert rel(np.asarray(blocks.dense(blocks.assemble(eq, res)).H), H) < 2e-15
    eta = np.random.default_rng(0).standard_normal(H.shape[0])
    for f, g in zip(fld.mode_fields(eq, res, eta, refine=False), fld.mode_fields(eq, given, eta, refine=False)):
        for x, y in zip(f[1:], g[1:]):
            np.testing.assert_array_equal(x, y)


def test_rule_of_the_radial_setting():
    """Identity. ``minor_radii``: the radii of the torus cylinder (measured: 1.1e-16). ``Resolution.rule``: the axis
    order of the window and M ln(a_out / a_in) / 4 elements, at least 2, for the largest ratio of the radii of an
    annular region, here ln(1 / 0.7) = 0.357: 2 elements up to M = 22, 3 at 23 and 30, 4 at 40. On NCSX at finite
    pressure with M = 32 the rule gives 3 elements, on W7-X 8 (ln = 0.346 and 0.917)."""
    eq = cyl.torus_equilibrium(ref.RADII, [Region(*g) for g in ref.REGIONS], R0, NFP)
    np.testing.assert_allclose(op2.minor_radii(eq), [0.0, *ref.RADII], rtol=0, atol=1e-15)
    for M, elements in ((4, 2), (22, 2), (23, 3), (30, 3), (40, 4)):
        res = mist2.Resolution(n0=50, m_range=(-M, 3), order=8, elements=7, axis_order=5)
        assert res.rule(eq) == replace(res, elements=elements, axis_order=None)
    for name, elements in (("ncsx_p1.00", 3), ("w7x_vacuum", 8)):
        assert mist2.Resolution(m_range=(-32, 32)).rule(ref.load(name)[0]).elements == elements


def test_wall_close_to_the_plasma_boundary():
    """Tokamak, conducting wall at s = 1e-2, 1e-3, 1e-4 of the vacuum region: the lowest eigenvalue tends to that
    of ``eq.fixed_boundary()`` linearly in s (measured: 2.1e-6, 2.1e-7, 1.8e-8 of it), while the block of the
    plasma boundary grows as 1 / s (0.37 / s) and the rounding error with it: at s = 1e-9 the eigenvalue is off by
    7.5e-4, 1e5 times more than at s = 1e-5 (the note on ``wall`` in ``Resolution``)."""
    eq, res = ref.load("tokamak")[0], ref.resolution("tokamak")
    L = len(res.labels(eq.nfp))
    limit = ref.spectrum(mist2.assemble(eq.fixed_boundary(), res))[0]
    error, block = {}, {}
    for s in (1e-2, 1e-3, 1e-4, 1e-5, 1e-9):
        op = mist2.assemble(eq, res, wall=s)
        error[s], block[s] = abs(ref.spectrum(op)[0] / limit - 1), s * np.abs(np.asarray(op.H)[-L:, -L:]).max()
    assert error[1e-2] < 2e-5 and error[1e-3] < 2e-6 and error[1e-4] < 1.8e-7, error
    assert 8 < error[1e-2] / error[1e-3] < 12, error
    assert error[1e-9] > 100 * error[1e-5], error
    np.testing.assert_allclose([block[s] for s in (1e-4, 1e-5, 1e-9)], 0.3715, rtol=2e-3)


def test_arguments_are_refused_with_a_clear_message():
    """An empty window, an equilibrium without an interface, a resolution of MIST, an eigenvalue index outside the
    spectrum and a number of eigenvalues below one: ValueError or TypeError that names the argument, from every
    entry point. A window given as lists is the window given as tuples."""
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, R0, NFP, free=True)
    res = mist2.Resolution(**WINDOW)
    L = len(res.labels(NFP))
    listed = mist2.Resolution(n0=50, m_range=[1, 4], j_range=[-1, 1], grid=32)
    assert listed == res and hash(listed) == hash(res)
    entries = (mist2.assemble, blocks.assemble, mist2.convergence, sensitivity.value_and_grad, mist2.wall_blocks,
               mist2.resistive_wall, lambda e, r: fld.mode_fields(e, r, np.zeros(2 * L)))
    for call in entries:
        for empty in (replace(res, m_range=(4, 1)), replace(res, j_range=(1, -1)), mist2.Resolution(n0=50, band=-1)):
            with pytest.raises(ValueError, match="empty window"):
                call(eq, replace(empty, wall=0.5))
        with pytest.raises(TypeError, match="mist2.Resolution"):
            call(eq, mx.Resolution(**WINDOW, wall=0.5))
    one = cyl.torus_equilibrium(FREE_RADII[-1:], REGIONS[:1], R0, NFP)
    for call in entries[:4] + entries[-1:]:
        with pytest.raises(ValueError, match="no interface"):
            call(one, res)
    for index in (2 * L, -2 * L - 1):
        with pytest.raises(ValueError, match="outside the spectrum of 24 eigenvalues"):
            sensitivity.value_and_grad(eq, res, index)
    with pytest.raises(ValueError, match="positive number of eigenvalues"):
        mist2.convergence(eq, res, k=0)
    with pytest.raises(ValueError, match="values holds 3 eigenvalues"):
        mist2.convergence(eq, res, values=np.zeros(3))


@pytest.mark.parametrize("name", ref.params(("ncsx_p1.00", "tokamak"), fast=("ncsx_p1.00",)))
def test_mirror_image_with_a_negative_jacobian(name):
    """Z -> -Z with mu -> -mu is the same plasma in a left-handed chart: sJ = -1 in every region, with the full
    metric of a shaped equilibrium (v^a vanishes on the cylinder). H is the same matrix (measured: identical).
    Against MIST for the mirrored equilibrium: 3.9e-8 (ncsx_p1.00), 5.6e-10 (tokamak), as for the original."""
    eq, window = ref.load(name)
    flip = jnp.asarray([1.0, 1.0, -1.0, -1.0])  # Rbc, Rbs, Zbc, Zbs
    mirror = eq.replace(rz=eq.rz * flip, mu=-eq.mu)
    H = np.asarray(ref.operator(name).H)
    Hm = np.asarray(mist2.assemble(mirror, ref.resolution(name)).H)
    assert np.abs(Hm - H).max() <= 1e-13 * np.abs(H).max()
    b = ref.mist_blocks(mirror, window, ref.STEPS, 1.0, ref.CUTS[-1])
    assert np.all(b.sJ == -1) and np.all(ref.reference(name).blocks[1.0, ref.CUTS[-1]].sJ == 1)
    assert rel(Hm, herm(ref.assembled(b.Hloc, b.Cloc, b.Mloc)[0])) < 3e-7  # 3.9e-8
    # control: without mu -> -mu the terms odd in mu sJ change sign (measured 4.9e-3 and 3.3e-3)
    wrong = np.asarray(mist2.assemble(eq.replace(rz=eq.rz * flip), ref.resolution(name)).H)
    assert rel(wrong, H) > 1e-3


def _blocks(op, N):
    """Per harmonic: the N x N matrix of H divided by the area, as in tests/test_cylinder.py."""
    L = len(op.mn)
    H, M = (np.asarray(x).reshape(N, L, N, L) for x in (op.H, op.M))
    out = []
    for l in range(L):
        area = np.array([M[i, l, i, l] for i in range(N)])
        out.append(H[:, l, :, l] / area[:, None])
    return out


def _worst(op, radii, regions, sign):
    """Largest error of a harmonic against the exact cylinder with k = sign n / R0, relative to its largest entry."""
    worst = 0.0
    for (m, n), code in zip(np.asarray(op.mn), _blocks(op, len(radii) - 1)):
        exact = cyl.exact_matrix(int(m), sign * n / R0, radii, regions)[0]
        worst = max(worst, np.abs(code - exact).max() / np.abs(exact).max())
    return worst


@pytest.mark.parametrize("mirror", [False, True])
def test_global_operator_matches_exact_cylinder(mirror):
    """Two interfaces, mu = (0.8, -0.6, 0), both orientations of theta: every (m, n) block of H.
    The converged operator differs from the cylinder by 9.7e-4, as MIST with 112 steps does: toroidicity (9.7e-6 at
    an aspect ratio of 1000)."""
    radii = ref.RADII
    eq = cyl.torus_equilibrium(radii, REGIONS, R0, NFP, mirror)
    op = mist2.assemble(eq, mist2.Resolution(**WINDOW))
    N, L = len(radii) - 1, len(op.mn)
    M, Hc = (np.asarray(x).reshape(N, L, N, L) for x in (op.M, op.H_curv))
    sign = 1.0 if mirror else -1.0
    for l, ((m, n), code) in enumerate(zip(op.mn, _blocks(op, N))):
        exact, drive = cyl.exact_matrix(int(m), sign * n / R0, radii, REGIONS)
        area = np.array([M[i, l, i, l] for i in range(N)])
        np.testing.assert_allclose(area, radii[:N] * R0, rtol=1e-12)
        np.testing.assert_allclose(np.array([Hc[i, l, i, l] for i in range(N)]) / area, drive, rtol=1e-3)  # 1.3e-4
        assert np.all(np.sign(np.diag(code)) == np.sign(np.diag(exact)))
    assert _worst(op, radii, REGIONS, sign) < 5e-3
    assert _worst(op, radii, REGIONS, -sign) > 1.0  # control: the other orientation (measured 22 to 38)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("wall", [1.0, 0.5, 0.15])
def test_free_boundary_vacuum_region_and_wall(mirror, wall):
    """The wall at radial coordinate ``wall`` of the vacuum region is the exact cylinder with the wall radius
    a + wall (b - a). Converged operator: 6.9e-4 to 2.0e-3, as MIST with 112 steps (toroidicity)."""
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, R0, NFP, mirror, free=True)
    op = mist2.assemble(eq, mist2.Resolution(**WINDOW, wall=wall))
    radii = FREE_RADII.copy()
    radii[-1] = radii[1] + wall * (FREE_RADII[2] - radii[1])
    sign = 1.0 if mirror else -1.0
    assert _worst(op, radii, REGIONS, sign) < 5e-3
    if wall < 1:  # control: the exact cylinder with the wall on the computational boundary (measured 2.7 and 17)
        assert _worst(op, FREE_RADII, REGIONS, sign) > 1.0


@pytest.mark.parametrize("regions", [
    [Region(9.0, 1.0), Region(-0.6, 1.0, 0.2), Region(0, 0.95, 0.5)],
    [Region(0.8, 1.0), Region(30.0, 1.0, 0.2), Region(0, 0.95, 0.5)],
], ids=["axis region", "annular region"])
def test_exact_cylinder_beyond_a_dirichlet_resonance(regions):
    """mu = 9 in r < 0.7 and mu = 30 in 0.7 < r < 1: the interior block of the elements is indefinite (19 and 48
    negative eigenvalues), the condensation is still exact. Converged operator: 5.0e-4 and 1.1e-3, as MIST with 112
    steps (toroidicity: 5.0e-6 and 1.1e-5 at an aspect ratio of 1000)."""
    eq = cyl.torus_equilibrium(ref.RADII, regions, R0, NFP)
    op = mist2.assemble(eq, mist2.Resolution(**WINDOW, order=10))
    assert np.all(np.isfinite(np.asarray(op.H)))
    assert _worst(op, ref.RADII, regions, -1.0) < 5e-3
    weak = [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), Region(0, 0.95, 0.5)]
    assert _worst(op, ref.RADII, weak, -1.0) > 1.0  # control: the currents of the other tests (measured 8.3, 8.8)


WALLS = (1.0, 0.5, 0.1)


def _wall_scan(eq, **kw):
    spectra = []
    for wall in WALLS:
        op = mist2.assemble(eq, mist2.Resolution(wall=wall, **kw))
        spectra.append(ref.spectrum(op))
    return spectra, ref.spectrum(mist2.assemble(eq.fixed_boundary(), mist2.Resolution(**kw)))


def _check_ordering(spectra, fixed):
    tol = 1e-8 * np.abs(spectra[0]).max()
    for a, b in zip(spectra[:-1], spectra[1:]):
        assert np.all(b - a >= -tol)  # the wall moving in raises every ordered eigenvalue
    assert fixed[0] >= spectra[-1][0] - tol  # the plasma boundary held fixed is an upper bound
    assert np.abs(spectra[-1] - spectra[0]).max() > 1e4 * tol  # and the wall position counts


def test_free_boundary_tokamak_wall_ordering():
    """Axisymmetric tokamak with pressure, current and a vacuum region: n = 1 is a closed family."""
    eq, window = ref.load("tokamak")
    with pytest.raises(ValueError):
        mist2.Resolution(n0=0, m_range=(-4, 4), j_range=(0, 0), grid=32).check(eq)
    _check_ordering(*_wall_scan(eq, **window))


@pytest.mark.slow
def test_vacuum_field_with_free_plasma_boundary_is_a_minimum():
    """W7-X-like vacuum field (p = 0, mu = 0), Nfp = 5: no eigenvalue may be negative beyond the accuracy of the
    equilibrium, which is the force-balance residual on the interfaces."""
    eq = ref.load("w7x_vacuum")[0]
    noise = float(pressure.force_balance(eq).residual_rms.max())
    kw = dict(m_range=(-6, 6), j_range=(-2, 2), grid=64)
    spectra, fixed = _wall_scan(eq, n0=1, **kw)
    _check_ordering(spectra, fixed)
    assert spectra[0][0] > -noise, (spectra[0][:3], noise)
    assert fixed[0] > 0
    assert ref.spectrum(mist2.assemble(eq, mist2.Resolution(n0=2, **kw)))[0] > 0


@pytest.mark.slow
def test_wide_window_converges_with_the_degree():
    """Tokamak, |m| <= 20 (41 harmonics), region 1, against (E, p) = (4, 12). Measured with 2 elements: degree 6:
    2.1e-7, degree 8: 6.8e-9, degree 10: 1.3e-10; with 4 elements of degree 6: 2.3e-9."""
    eq = ref.load("tokamak")[0]
    window = dict(n0=1, m_range=(-20, 20), j_range=(0, 0), grid=96)

    def block(**kw):
        res = mist2.Resolution(**window, **kw)
        return ref.local(ref.region_blocks(lambda e: mist2.assemble(e, res), eq)[0], 1)

    exact = block(order=12, elements=4)
    err = {p: rel(block(order=p), exact) for p in (6, 8, 10)}
    assert err[6] < 2e-6 and err[8] < 7e-8 and err[10] < 1.5e-9, err
    assert rel(block(elements=4), exact) < 2e-8


@pytest.mark.slow
def test_axis_rule_follows_the_largest_poloidal_mode_number():
    """Tokamak, |m| <= 30 (61 harmonics), axis element of order 8: its default rule, 8 + 4 + 15 = 27 points, against
    twice as many. Measured 1.3e-15 of the axis block; the 12 points of a window with m = 0 alone would leave
    2.5e-3 of it."""
    eq = ref.load("tokamak")[0]
    res = mist2.Resolution(n0=1, m_range=(-30, 30), j_range=(0, 0), grid=128, axis_order=8)
    points = radial.axis_points(res.zernike_order, 30)
    assert points == 27
    H = np.asarray(mist2.assemble(eq, res).H)
    assert rel(np.asarray(mist2.assemble(eq, replace(res, axis_quad=2 * points)).H), H) < 1e-12


def test_gauss_points_of_the_resolution_are_used():
    """ncsx_p1.00 with two more Gauss points than the degree in the annular elements and eight more than the
    default rule in the axis element. H moves by 1.5e-11, the quadrature error of the annular elements (the axis
    rule alone: 1.3e-17), and the innermost node of the axis region, where its fold indicator is taken, lies
    closer to the axis (measured ratio of the indicators 0.43)."""
    eq = ref.load("ncsx_p1.00")[0]
    base = ref.operator("ncsx_p1.00")
    points = radial.axis_points(8, 5)
    more = mist2.assemble(eq, ref.resolution("ncsx_p1.00", quad=8, axis_quad=points + 8))
    assert 1.5e-12 < rel(np.asarray(more.H), np.asarray(base.H)) < 1.5e-10
    assert float(more.fold[0]) < 0.6 * float(base.fold[0])


def test_regions_in_batches():
    """The annular regions two at a time: ncsx_p1.00 has five, so the last batch is incomplete. Measured against
    all at once: H 1.7e-16, fold 1.1e-15."""
    fn = lambda a: (2 * a[0] + a[1], jnp.sum(a[0]))
    x = (jnp.arange(30.0).reshape(5, 3, 2), jnp.arange(10.0).reshape(5, 2))
    for batch in (None, 1, 2, 3, 4, 5, 7):
        out = op2._map_regions(fn, x, batch)
        np.testing.assert_array_equal(np.asarray(out[0]), 2 * np.asarray(x[0]) + np.asarray(x[1])[:, None, :])
        np.testing.assert_array_equal(np.asarray(out[1]), np.asarray(x[0]).sum(axis=(1, 2)))
    eq = ref.load("ncsx_p1.00")[0]
    assert eq.regions - 1 == 5
    one, two = ref.operator("ncsx_p1.00"), mist2.assemble(eq, ref.resolution("ncsx_p1.00", region_batch=2))
    for a, b in zip(two[:4], one[:4]):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-12 * np.abs(np.asarray(b)).max())
    np.testing.assert_allclose(np.asarray(two.fold), np.asarray(one.fold), rtol=1e-10)
    assert float(two.defect) < DEFECT


def test_mode_number_and_wall_do_not_recompile_and_can_be_mapped():
    eq = cyl.torus_equilibrium(FREE_RADII, REGIONS, R0, NFP, free=True)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32)
    first = mist2.assemble(eq, res)
    programs = op2._assemble_jit._cache_size()
    for n0, wall in ((51, 1.0), (53, 0.4), (50, 0.7)):
        other = replace(res, n0=n0, wall=wall)
        assert op2._program_key(other) == op2._program_key(res)
        a = mist2.assemble(eq, other)
        b = mist2.assemble(eq, res, n0=n0, wall=wall)  # the same values given as numbers
        np.testing.assert_array_equal(np.asarray(a.H), np.asarray(b.H))
        np.testing.assert_array_equal(np.asarray(b.mn), other.labels(eq.nfp))
    assert op2._assemble_jit._cache_size() == programs
    assert not np.allclose(np.asarray(a.H), np.asarray(first.H))

    # mapped over both: every case equals its own calculation (measured: identical)
    n0s, walls = jnp.asarray([50.0, 51.0, 53.0]), jnp.asarray([1.0, 0.4, 0.7])
    batch = jax.vmap(lambda n, w: mist2.assemble(eq, res, n0=n, wall=w)[:2])(n0s, walls)
    for k in range(3):
        one = mist2.assemble(eq, replace(res, n0=int(n0s[k]), wall=float(walls[k])))
        np.testing.assert_allclose(np.asarray(batch[0][k]), np.asarray(one.H), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.asarray(batch[1][k]), np.asarray(one.M), rtol=1e-10, atol=1e-12)
