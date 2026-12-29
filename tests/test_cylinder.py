"""Global operator and interface ballooning equation against the exact multi-region cylinder.

The reference (tests/cylinder.py) is the closed-form Bessel solution of the linearized Beltrami problem;
the cylinder is handed to MIST as a torus of aspect ratio 100, so agreement is limited to about 1e-2.
"""
import numpy as np
import pytest

import mist as mx
from mist import ballooning
from tests import cylinder as cyl

R0, NFP = 100.0, 100
Region = cyl.Region


@pytest.mark.parametrize("mirror", [False, True])
def test_global_operator_matches_exact_cylinder(mirror):
    """Two interfaces, mu = (0.8, -0.6, 0), both orientations of theta: every (m, n) block of H."""
    radii = np.array([0.7, 1.0, 1.3])
    regions = [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), Region(0, 0.95, 0.5)]
    eq = cyl.torus_equilibrium(radii, regions, R0, NFP, mirror)
    op = mx.assemble(eq, mx.Resolution(n0=50, m_range=(1, 4), j_range=(-1, 1), steps=16, grid=32))
    N, L = len(radii) - 1, len(op.mn)
    H, M, Hc = (np.asarray(x).reshape(N, L, N, L) for x in (op.H, op.M, op.H_curv))
    worst = 0.0
    for l, (m, n) in enumerate(op.mn):
        k = (1.0 if mirror else -1.0) * n / R0
        exact, drive = cyl.exact_matrix(int(m), k, radii, regions)
        area = np.real(np.array([M[i, l, i, l] for i in range(N)]))
        np.testing.assert_allclose(area, radii[:N] * R0, rtol=1e-12)
        code = np.real(H[:, l, :, l]) / area[:, None]
        np.testing.assert_allclose(np.real(np.array([Hc[i, l, i, l] for i in range(N)])) / area, drive, rtol=1e-3)
        assert np.all(np.sign(np.diag(code)) == np.sign(np.diag(exact)))
        worst = max(worst, np.abs(code - exact).max() / np.abs(exact).max())
    assert worst < 5e-3, worst


CASES = {
    "current inside, vacuum outside": ([1.0, 1.4], [Region(0.8, 1.0), Region(0, 0.9, 0.45)], 1),
    "current on both sides": ([1.0, 3.0], [Region(-0.7, 1.0), Region(-0.7, 0.95, 0.25)], 1),
    "close neighbours, current inside": ([0.88, 1.0, 1.12], [Region(0.8, 1.0), Region(0, 0.88, 0.40), Region(0, 0.90, 0.47)], 1),
    "close neighbours, vacuum": ([0.88, 1.0, 1.12], [Region(0.8, 1.0), Region(0, 0.88, 0.40), Region(0, 0.90, 0.47)], 2),
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("mirror", [False, True])
def test_ballooning_matches_exact_cylinder(name, mirror):
    """One interface free, the others and the wall fixed: exact minimum over k at fixed m.

    The potential-field model of version 0.2.0 (no Beltrami term, isolated interface) misses it by up to
    0.15; with the Beltrami term and the fixed-neighbour factor the error is below 1e-2.
    """
    radii, regions, j = CASES[name]
    radii = np.array(radii)
    ms = [4, 8, 16]
    eq = cyl.torus_equilibrium(radii, regions, R0, NFP, mirror)
    exact = np.array([cyl.minimum_over_k(m, radii, regions, j - 1, samples=1500) for m in ms])
    new = ballooning.m_scan(eq, j, ms, 0.3, 0.0, 16.0, 128)[0]  # defaults: Beltrami term, fixed neighbours
    old = ballooning.m_scan(eq, j, ms, 0.3, 0.0, 16.0, 128, beltrami=False, divergence=False, neighbours="far")[0]
    assert np.abs(new - exact).max() < 1e-2, (new, exact)
    assert np.abs(new - exact).max() < 0.5 * np.abs(old - exact).max(), (new, old, exact)


FREE_RADII = np.array([0.7, 1.0, 1.6])  # two interfaces (the second is the plasma boundary), then the wall
FREE_REGIONS = [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), Region(0, 0.95, 0.5)]  # the last one is vacuum


def _blocks(op, N):
    L = len(op.mn)
    H, M = (np.asarray(x).reshape(N, L, N, L) for x in (op.H, op.M))
    out = []
    for l in range(L):
        area = np.real(np.array([M[i, l, i, l] for i in range(N)]))
        out.append(np.real(H[:, l, :, l]) / area[:, None])
    return out


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("wall", [1.0, 0.5, 0.15])
def test_free_boundary_vacuum_region_and_wall(mirror, wall):
    """Free boundary: vacuum region outside the plasma boundary and a conducting wall inside it.

    The wall at radial coordinate ``wall`` of the vacuum region is the exact cylinder with the wall radius
    a + wall (b - a); every (m, n) block of H must agree, including the plasma-boundary row.
    """
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, mirror, free=True)
    assert eq.free and eq.plasma_regions == 2 and eq.interfaces == 2
    op = mx.assemble(eq, mx.Resolution(n0=50, m_range=(1, 4), j_range=(-1, 1), steps=16, grid=32, wall=wall))
    radii = FREE_RADII.copy()
    radii[-1] = radii[1] + wall * (FREE_RADII[2] - radii[1])
    worst = 0.0
    for (m, n), code in zip(op.mn, _blocks(op, 2)):
        k = (1.0 if mirror else -1.0) * n / R0
        exact = cyl.exact_matrix(int(m), k, radii, FREE_REGIONS)[0]
        worst = max(worst, np.abs(code - exact).max() / np.abs(exact).max())
    assert worst < 5e-3, worst


def test_wall_position_is_stabilizing_and_bounded_by_the_fixed_boundary():
    """Moving the wall towards the plasma can only raise the energy, and never above the fixed-boundary
    value of the plasma regions alone (the wall on the plasma boundary).

    The approach to that limit is not uniform: a harmonic that is resonant at the plasma boundary
    (m B_theta / r + k B_z = 0 there) feels no vacuum stiffness however close the wall is.
    """
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)
    kw = dict(n0=50, m_range=(1, 4), j_range=(-1, 1), steps=16, grid=32)
    lam = []
    for wall in (1.0, 0.6, 0.3, 0.1, 0.01):
        op = mx.assemble(eq, mx.Resolution(wall=wall, **kw))
        lam.append(float(mx.spectrum(op.H, op.M).values[0]))
    assert np.all(np.diff(lam) > 0), lam
    fixed = cyl.torus_equilibrium(FREE_RADII[:2], FREE_REGIONS[:2], R0, NFP)  # wall on the plasma boundary
    op = mx.assemble(fixed, mx.Resolution(**kw))
    lam_fixed = float(mx.spectrum(op.H, op.M).values[0])
    assert lam[0] < 0 < lam_fixed, (lam, lam_fixed)  # unstable with the wall far away, stable with it on the plasma
    assert lam[-1] < lam_fixed, (lam, lam_fixed)


def test_boundary_condition_guards():
    fixed = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP)
    with pytest.raises(ValueError, match="wall applies to free-boundary"):
        mx.Resolution(n0=50, m_range=(1, 2), j_range=(0, 0), grid=32, wall=0.5).check(fixed)
    free = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)
    with pytest.raises(ValueError, match="wall must lie"):
        mx.Resolution(n0=50, m_range=(1, 2), j_range=(0, 0), grid=32, wall=1.5).check(free)
    with pytest.raises(ValueError, match="vacuum region"):
        cyl.torus_equilibrium(FREE_RADII[:2], FREE_REGIONS[:2], R0, NFP, free=True)  # last region has mu != 0


def test_axisymmetric_equilibrium_allows_any_nonzero_n():
    """Nfp = 1 and no toroidal harmonics: toroidal mode numbers decouple, so one n != 0 is a closed sector."""
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, 1, free=True)
    assert eq.axisymmetric
    op = mx.assemble(eq, mx.Resolution(n0=50, m_range=(1, 4), j_range=(0, 0), steps=16, grid=32))
    worst = 0.0
    for (m, n), code in zip(op.mn, _blocks(op, 2)):
        exact = cyl.exact_matrix(int(m), -n / R0, FREE_RADII, FREE_REGIONS)[0]
        worst = max(worst, np.abs(code - exact).max() / np.abs(exact).max())
    assert worst < 5e-3, worst
    with pytest.raises(ValueError, match="nontrivial Floquet sector"):
        mx.Resolution(n0=0, m_range=(1, 4), j_range=(0, 0), grid=32).check(eq)


def _exact_rates(op_mn, mirror, wall):
    r_w = FREE_RADII[1] + wall * (FREE_RADII[2] - FREE_RADII[1])
    sgn = 1.0 if mirror else -1.0
    return np.array([cyl.resistive_wall_rate(int(m), sgn * n / R0, FREE_RADII, FREE_REGIONS, r_w) for m, n in op_mn])


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("wall", [0.5, 0.2])
def test_resistive_wall_matches_exact_cylinder(mirror, wall):
    """Thin resistive wall inside the vacuum region, perfectly conducting wall behind it.

    The harmonic m = 2, k = -0.5 is unstable with the wall removed and stable with it perfectly
    conducting: a resistive wall mode, the only growing one in the window. Every rate gamma mu0 sigma d
    must agree with the closed-form cylinder, which uses Ohm's and Faraday's law on the wall directly
    and not the energy pairing of the code.
    """
    from mist.wall import conducting_wall_spectrum, resistive_wall

    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, mirror, free=True)
    res = mx.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), steps=16, grid=32, wall=wall)
    rw = resistive_wall(eq, res)
    exact = np.sort(_exact_rates(rw.mn, mirror, wall))[::-1]
    assert rw.valid and rw.unstable == 1 and exact[0] > 0 > exact[1], (rw.rates, exact)
    assert np.abs(rw.rates - exact).max() < 1e-2 * np.abs(exact).max(), (rw.rates, exact)
    assert abs(rw.rates[0] - exact[0]) < 2e-2 * exact[0], (rw.rates[0], exact[0])
    # The extended matrix on (eta, P_w) is Hermitian; eliminating the wall flux gives back the Hessian
    # with the conducting wall on the computational boundary, and P_w = 0 the one with it at ``wall``.
    assert rw.skew < 1e-3, rw.skew
    np.testing.assert_allclose(rw.no_wall, conducting_wall_spectrum(eq, res, 1.0), rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(rw.ideal_wall, conducting_wall_spectrum(eq, res, wall), rtol=1e-10, atol=1e-12)
    # Inertia: growing wall modes = instabilities without the wall - instabilities with it conducting.
    assert int(np.sum(rw.no_wall < 0)) - int(np.sum(rw.ideal_wall < 0)) == rw.unstable
    # The growing mode is the m = 2, k = -0.5 harmonic on the wall (n = 50, or -50 in the mirrored torus).
    l = int(np.argmax(np.abs(rw.flux[:, 0])))
    assert tuple(int(v) for v in rw.mn[l]) == (2, -50 if mirror else 50), rw.mn[l]


def test_resistive_wall_guards_and_validity():
    from mist.wall import resistive_wall

    kw = dict(n0=50, j_range=(0, 0), steps=16, grid=32)
    free = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)
    with pytest.raises(ValueError, match="vacuum behind it"):
        resistive_wall(free, mx.Resolution(m_range=(2, 3), wall=1.0, **kw))
    with pytest.raises(ValueError, match="vacuum behind it"):
        resistive_wall(free, mx.Resolution(m_range=(2, 3), wall=0.5, **kw), outer=0.4)
    fixed = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP)
    with pytest.raises(ValueError, match="free-boundary"):
        resistive_wall(fixed, mx.Resolution(m_range=(2, 3), **kw))
    # m = 1 is unstable even with the wall perfectly conducting: the wall-time ordering does not apply.
    rw = resistive_wall(free, mx.Resolution(m_range=(1, 3), wall=0.5, **kw))
    assert not rw.valid and rw.ideal_wall[0] < 0
    assert int(np.sum(rw.no_wall < 0)) - int(np.sum(rw.ideal_wall < 0)) == rw.unstable == 1
    # A window that is stable without the wall: every wall mode decays.
    rw = resistive_wall(free, mx.Resolution(m_range=(3, 4), wall=0.5, **kw))
    assert rw.valid and rw.unstable == 0 and np.all(rw.no_wall > 0)
    # Moving the outer conductor changes the rates but cannot make a stable window grow.
    rw2 = resistive_wall(free, mx.Resolution(m_range=(3, 4), wall=0.5, **kw), outer=0.8)
    assert rw2.unstable == 0 and not np.allclose(rw2.rates, rw.rates)
