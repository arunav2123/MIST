"""Perturbed field inside the regions (mist2.fields): against MIST, the exact cylinder, and its own identities.

MIST. ``mist.fields.mode_fields`` with the axis cut at 1e-4, for the same interface displacement and on the radial
nodes of MIST. A difference is the largest over the nodes of a region, relative to the largest value of the
component in that region. The collocation of MIST is of fourth order in 1 / steps. It is compared with elements
that carry no visible error of their own: (E, p) = (4, 12) with MIST's conducting core of radius 1e-4 on 20
elements (``CORE``), or (4, 10) with the Zernike element (``FINE``), which is regular on the axis where MIST has
its core and is compared at r > 0.1. With 224 steps the field of MIST fits in the memory of the A100 for the 21
harmonics of the tokamak, not for the 33 and 35 of NCSX and W7-X.

Exact. The free-boundary cylinder of tests/test_cylinder.py in a torus of aspect ratio 1e4; the toroidal
correction to the field is proportional to R0^-2.

Identities that do not use the radial solve of MIST: div b = 0 by a quadrature of its own, P on the faces from
the equilibrium field there and zero on the conductor, the radial component of curl b = mu b with the metric
projected by MIST, and the energy of the field in every region against eta' Hloc eta of ``mist2.assemble``.
"""
from dataclasses import replace
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
import mist2
from mist import geometry as geo
from mist import operator as mop
from mist.fields import mode_fields as mist_fields
from mist2 import fields as fld
from mist2 import radial
from mist2.fields import mode_fields
from mist2.region import axis_edges
from tests import cylinder as cyl
from tests import mist2_reference as ref
from tests.test_cylinder import FREE_RADII, FREE_REGIONS

FINE = dict(order=10, elements=4)  # the field converges one order below H and takes a finer radial setting
AXIS = dict(axis_order=6, axis_radius=0.1, axis_elements=3)  # small Zernike element, as ref.SETTINGS["accurate"]
CORE = dict(order=12, elements=4, axis="cut", axis_radius=1e-4, axis_elements=20)  # MIST's closure at the axis
on_elements = partial(mode_fields, refine=False)  # the region problems on the elements of the resolution itself
CASES = [("tokamak", False), ("w7x_vacuum", False), ("w7x_vacuum", True), ("ncsx_p1.00", False)]  # (name, fixed)
STEPS = (28, 56, 112)


@lru_cache(maxsize=None)
def case(name, fixed=False):
    """(equilibrium, window) of a case of tests/mist2_reference.py; fixed: the plasma boundary is the wall."""
    eq, window = ref.load(name)
    return (eq.fixed_boundary() if fixed else eq), window


def lowest(eq, res):
    """Eigenvector of the lowest eigenvalue of mist2."""
    op = mist2.assemble(eq, res)
    return np.asarray(mist2.generalized_eigh(op.H, op.M)[1][:, 0])


@lru_cache(maxsize=None)
def mist_field(name, fixed, wall, steps):
    """Lowest mode of a case (``FINE``) and its field by MIST with ``steps`` radial steps and the cut at 1e-4."""
    eq, window = case(name, fixed)
    v = lowest(eq, mist2.Resolution(**window, **FINE, wall=wall))
    return v, mist_fields(eq, mx.Resolution(**window, steps=steps, cut=1e-4, wall=wall), v)


def difference(a, b, rmin=0.0):
    """Largest |a - b| over the nodes r >= rmin of every entry, relative to the largest |b| of the entry, for P,
    J b^theta and J b^zeta: (entries, 3). a on the nodes of b or on some of them."""
    out = []
    for fa, fb in zip(a, b, strict=True):
        assert fa.region == fb.region
        idx = np.abs(fb.r[None] - fa.r[:, None]).argmin(axis=1)
        np.testing.assert_allclose(fa.r, fb.r[idx], rtol=0, atol=1e-12)
        keep = fa.r >= rmin
        out.append([np.abs(x[keep] - y[idx][keep]).max() / np.abs(y).max() for x, y in zip(fa[2:], fb[2:])])
    return np.array(out)


def against_mist(name, fixed, wall, steps, setting, rmin=0.0, solve=on_elements):
    """Difference of mist2 with the radial ``setting`` from MIST: (2, 3), the axis region at r >= rmin and the
    worst of the other regions. solve = mode_fields: the default field solve, on the elements of
    ``fields.field_resolution``."""
    eq, window = case(name, fixed)
    v, fm = mist_field(name, fixed, wall, steps)
    f2 = solve(eq, mist2.Resolution(**window, **setting, wall=wall), v, radii=[f.r for f in fm])
    return np.array([difference(f2[:1], fm[:1], rmin)[0], difference(f2[1:], fm[1:]).max(axis=0)])


def mist_default(name, fixed, wall, steps, rmin=0.1):
    """The same for MIST at its default (14 steps, cut 1e-2), on its own nodes."""
    eq, window = case(name, fixed)
    v, fm = mist_field(name, fixed, wall, steps)
    f = mist_fields(eq, mx.Resolution(**window, wall=wall), v)
    return np.array([difference(f[:1], fm[:1], rmin)[0], difference(f[1:], fm[1:]).max(axis=0)])


def test_field_matches_mist_on_the_tokamak():
    """Lowest mode with the wall at 0.5, ``FINE`` against MIST with 56 steps. Measured in the eight annular
    regions: P 3.3e-8, J b^theta 6.3e-8, J b^zeta 4.5e-10; in the axis region at r > 0.1: 5.0e-6, 3.2e-6, 5.1e-7.
    Both are the error of MIST (16 times less with 112 steps)."""
    axis, rest = against_mist("tokamak", False, 0.5, 56, FINE, rmin=0.1)
    assert (rest < [3e-7, 6e-7, 4.5e-9]).all(), rest
    assert (axis < [5e-5, 3e-5, 5e-6]).all(), axis
    # control: with the wall at 0.6 the field of the same displacement differs by 0.13 in the vacuum region
    eq, window = case("tokamak")
    v, fm = mist_field("tokamak", False, 0.5, 56)
    other = on_elements(eq, mist2.Resolution(**window, **FINE, wall=0.6), v, radii=[f.r for f in fm])
    assert difference(other[-1:], fm[-1:]).min() > 1e-2


def test_default_field_solve_is_closer_to_mist_than_mist_at_its_default():
    """``mode_fields`` with the default radial setting of H, which it refines to (4, 10) and a Zernike element of
    order 16 inside r = 0.1: the same differences from MIST with 56 steps as ``FINE`` in the test above, and in every
    component more than 30 times less than MIST at its default of 14 steps (measured there, annular regions:
    8.6e-6, 1.6e-5, 1.1e-7; axis region at r >= 0.1: 1.1e-3, 5.1e-3, 9.8e-5; the ratio is 190 at least and is
    that of the two step sizes of MIST, 4^4)."""
    axis, rest = against_mist("tokamak", False, 0.5, 56, {}, rmin=0.1, solve=mode_fields)
    assert (rest < [3e-7, 6e-7, 4.5e-9]).all(), rest
    assert (axis < [5e-5, 3e-5, 5e-6]).all(), axis
    coarse = mist_default("tokamak", False, 0.5, 56)
    assert (30 * np.array([axis, rest]) < coarse).all(), (axis, rest, coarse)
    assert (coarse[1] > [1e-6, 2e-6, 2e-8]).all(), coarse  # control: the error of 14 steps is seen


def test_field_resolution_is_nowhere_coarser():
    """Identity: ``fields.field_resolution`` for the radial settings of tests/mist2_reference.py, three with a
    quadrature of their own and four with a wide Zernike element, narrow annular elements or Gauss points of their
    own in the axis region. Order, elements and quadrature do not decrease; a Zernike element has 16 functions at
    least and shrinks to r = 0.1 at most, with three elements at least outside it and none wider than those of the
    setting; a conducting core keeps its radius, with elements whose radii grow by 10^(1/4) at most; the window is
    kept, the setting is valid, and it is its own field resolution."""
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, 1e4, 10000, free=True)
    base = mist2.Resolution(n0=5000, m_range=(-2, 2), j_range=(0, 0), wall=0.7)
    assert fld.field_resolution(base) == replace(base, order=10, elements=4, axis_order=16, axis_radius=0.1,
                                                 axis_elements=3)
    axis = [dict(order=10, axis_order=20, axis_radius=0.7, axis_elements=3), dict(axis_radius=0.3, axis_elements=2),
            dict(order=12, axis_radius=0.5, axis_elements=8), dict(axis_order=5, axis_quad=12)]
    for setting in [*ref.SETTINGS.values(), dict(quad=8), dict(order=12, elements=6, quad=12), dict(order=14, quad=20),
                    *axis]:
        res = replace(base, **setting)
        fine = fld.field_resolution(res)
        fine.check(eq)
        assert fine.order == max(res.order, 10) and fine.elements == max(res.elements, 4)
        assert fine.quad is None if res.quad is None else fine.quad == max(res.quad, fine.order)
        edges, coarse = axis_edges(fine), axis_edges(res)
        if res.axis == "cut":
            assert edges[0] == coarse[0] and fine.axis_elements >= res.axis_elements
            assert edges[1] / edges[0] <= 10 ** (1 / 6) * (1 + 1e-12)
        else:
            assert fine.zernike_order == max(res.zernike_order, 16) and fine.axis_radius == min(res.axis_radius, 0.1)
            if res.axis_quad is not None:
                assert fine.axis_quad - fine.zernike_order == res.axis_quad - res.zernike_order
            if res.axis_radius <= 0.1:
                assert fine.axis_elements == res.axis_elements
            else:
                assert fine.axis_elements >= 3
                assert not res.axis_elements or np.diff(edges).max() <= np.diff(coarse).max() * (1 + 1e-12)
        kept = dict(order=res.order, elements=res.elements, quad=res.quad, axis_order=res.axis_order,
                    axis_quad=res.axis_quad, axis_radius=res.axis_radius, axis_elements=res.axis_elements)
        assert replace(fine, **kept) == res and fld.field_resolution(fine) == fine


# Difference at 112 steps (axis region, worst other region) x (P, J b^theta, J b^zeta), largest over the walls
AT_112 = {
    ("tokamak", False): [[3.0e-7, 1.9e-7, 3.1e-8], [2.1e-9, 3.8e-9, 3.0e-10]],
    ("w7x_vacuum", False): [[3.7e-9, 1.6e-7, 3.0e-9], [3.6e-9, 2.5e-9, 9.0e-10]],
    ("w7x_vacuum", True): [[5.1e-9, 1.5e-7, 4.5e-9], [4.1e-9, 2.2e-9, 9.0e-10]],
    ("ncsx_p1.00", False): [[5.6e-7, 1.8e-6, 5.0e-7], [1.2e-9, 1.3e-9, 6.7e-10]],
}


@pytest.mark.slow
@pytest.mark.parametrize("name, fixed", CASES)
def test_mist_converges_at_fourth_order_onto_the_elements(name, fixed):
    """Lowest mode, every wall of ``ref.walls``: the difference of MIST from ``CORE`` falls by 2^4 per doubling of
    the steps from 28 to 112 in all regions and components (measured order 3.66 to 4.06) and ends at ``AT_112``.
    Tokamak with 224 steps: 1.3e-10, 3.7e-10, 1.9e-11 in the annular regions, where the two codes agree to the
    error of the elements."""
    for wall in ref.walls(case(name, fixed)[0]):
        d = {steps: against_mist(name, fixed, wall, steps, CORE) for steps in STEPS}
        for coarse, fine in zip(STEPS[:-1], STEPS[1:]):
            order = np.log2(d[coarse] / d[fine])
            assert np.abs(order - 4).max() < 0.5, (wall, coarse, order)
        assert (d[112] < 5 * np.array(AT_112[name, fixed])).all(), (wall, d[112])
        if name == "tokamak":
            last = against_mist(name, fixed, wall, 224, CORE)
            assert (last < 5 * np.array([[1.9e-8, 1.4e-8, 1.9e-9], [1.3e-10, 3.7e-10, 1.9e-11]])).all(), (wall, last)


# Difference from MIST with 112 steps in the regions outside the axis region (P, J b^theta, J b^zeta), largest over
# the walls: the default (E, p) = (2, 6), and ``FINE``
DEFAULT_112 = {
    ("tokamak", False): [2.7e-5, 5.2e-4, 2.9e-5],
    ("w7x_vacuum", False): [8.8e-5, 1.9e-3, 1.0e-3],
    ("w7x_vacuum", True): [1.0e-4, 1.6e-3, 1.0e-3],
    ("ncsx_p1.00", False): [9.2e-6, 2.8e-4, 1.4e-4],
}
FINE_112 = {
    ("tokamak", False): [2.2e-9, 1.9e-8, 3.7e-10],
    ("w7x_vacuum", False): [3.9e-9, 6.1e-8, 3.3e-8],
    ("w7x_vacuum", True): [4.5e-9, 5.3e-8, 3.3e-8],
    ("ncsx_p1.00", False): [1.2e-9, 1.3e-9, 6.9e-10],
}
# The same in the axis region at r > 0.1: the Zernike element of H on the whole region, and ``AXIS``
ZERNIKE_112 = {
    ("tokamak", False): [3.0e-7, 5.1e-7, 3.1e-8],
    ("w7x_vacuum", False): [1.2e-5, 2.1e-5, 1.1e-5],
    ("w7x_vacuum", True): [2.2e-5, 3.7e-5, 1.8e-5],
    ("ncsx_p1.00", False): [2.2e-4, 9.1e-4, 4.0e-4],
}
AXIS_112 = {
    ("tokamak", False): [3.0e-7, 5.1e-7, 3.1e-8],
    ("w7x_vacuum", False): [1.2e-7, 5.1e-7, 9.5e-8],
    ("w7x_vacuum", True): [1.1e-7, 5.1e-7, 9.0e-8],
    ("ncsx_p1.00", False): [5.6e-7, 1.8e-6, 5.0e-7],
}
# MIST at its default of 14 steps and the cut at 1e-2: (axis region at r > 0.1, worst other region)
MIST_14 = {
    ("tokamak", False): [[1.1e-3, 5.1e-3, 9.8e-5], [8.6e-6, 1.6e-5, 1.2e-6]],
    ("w7x_vacuum", False): [[1.1e-3, 5.1e-3, 9.5e-4], [1.4e-5, 9.2e-6, 3.5e-6]],
    ("w7x_vacuum", True): [[1.1e-3, 5.1e-3, 9.0e-4], [1.7e-5, 8.1e-6, 3.5e-6]],
    ("ncsx_p1.00", False): [[3.7e-4, 2.4e-3, 1.7e-4], [5.0e-6, 5.2e-6, 2.8e-6]],
}


@pytest.mark.slow
@pytest.mark.parametrize("name, fixed", CASES)
def test_accuracy_of_the_radial_settings(name, fixed):
    """Against MIST with 112 steps (its own error: ``AT_112``). Outside the axis region the elements of the default
    (E, p) = (2, 6) give P to 1e-4 and the tangential components to 2e-3 (``DEFAULT_112``), ``FINE`` 6e-8
    (``FINE_112``). In the axis region at r > 0.1 the Zernike element of H on the whole region (order 8; 9 on the
    tokamak) gives 4e-5 on W7-X and 9e-4 on NCSX (``ZERNIKE_112``); an element of order 6 inside r = 0.1 with three
    elements of order 10 outside it gives 5e-7 and 1.8e-6, the error of MIST (``AXIS_112``; 5.1e-7 in J b^theta is
    the conducting core of MIST). The default of ``mode_fields`` refines (2, 6) to these numbers and is more than
    30 times closer to MIST with 112 steps than MIST at its default of 14 steps (``MIST_14``; measured ratio 106
    at least)."""
    key = (name, fixed)
    for wall in ref.walls(case(name, fixed)[0]):
        axis, rest = against_mist(name, fixed, wall, 112, {}, rmin=0.1)
        assert (rest < 5 * np.array(DEFAULT_112[key])).all(), (wall, rest)
        assert (axis < 5 * np.array(ZERNIKE_112[key])).all(), (wall, axis)
        coarse = mist_default(name, fixed, wall, 112)
        assert (coarse < 3 * np.array(MIST_14[key])).all(), (wall, coarse)
        for setting, solve in (({**FINE, **AXIS}, on_elements), ({}, mode_fields)):
            axis, rest = against_mist(name, fixed, wall, 112, setting, rmin=0.1, solve=solve)
            assert (rest < 5 * np.array(FINE_112[key])).all(), (wall, rest)
            assert (axis < 5 * np.array(AXIS_112[key])).all(), (wall, axis)
            assert (30 * np.array([axis, rest]) < coarse).all(), (wall, axis, rest, coarse)


# Axis region on 1e-3 <= r <= 1 against a conducting core of radius 1e-7: the Zernike element of H on the whole
# region (order 8; 9 on the tokamak), and ``FINE`` with ``AXIS``
VANISHING_CORE = {
    "tokamak": ([4.1e-10, 1.8e-8, 7.1e-9], [6.5e-11, 1.0e-8, 5.2e-11]),
    "w7x_vacuum": ([1.2e-5, 3.0e-4, 1.1e-5], [1.5e-6, 1.3e-4, 6.3e-7]),
    "ncsx_p1.00": ([2.2e-4, 7.7e-3, 4.0e-4], [2.8e-5, 3.4e-3, 1.5e-5]),
}


def against_core(name, wall, setting):
    """Axis region of the lowest mode on 61 radii from 1e-3 to 1: the radial ``setting`` against a conducting core
    of radius 1e-7 with (E, p) = (4, 12) and 40 elements in the axis region."""
    eq, window = case(name)
    v = lowest(eq, mist2.Resolution(**window, **FINE, wall=wall))
    radii = [np.geomspace(1e-3, 1, 61)] + [None] * (eq.regions - 1)
    core = dict(order=12, elements=4, axis="cut", axis_radius=1e-7, axis_elements=40)
    fields = [on_elements(eq, mist2.Resolution(**window, **s, wall=wall), v, radii=radii)[:1] for s in (setting, core)]
    return difference(*fields)[0]


@pytest.mark.slow
@pytest.mark.parametrize("name", list(VANISHING_CORE))
def test_zernike_element_against_a_vanishing_core(name):
    """The two closures of the axis region, the regular element and the conducting core of radius 1e-7 (30
    elements in place of 40 change its field by 5.3e-10): they agree on the axisymmetric tokamak and differ on
    W7-X and NCSX by the amounts of ``VANISHING_CORE``. A Zernike element of order 12 in place of 8 changes the
    difference by less than a factor 1.5; the element inside r = 0.1 halves it."""
    for wall in ref.walls(case(name)[0]):
        coarse = against_core(name, wall, dict(order=12, elements=4, axis="cut", axis_radius=1e-7, axis_elements=30))
        assert coarse.max() < 5e-9, (wall, coarse)
        for setting, measured in zip(({}, {**FINE, **AXIS}), VANISHING_CORE[name]):
            got = against_core(name, wall, setting)
            assert (got < 5 * np.array(measured)).all(), (wall, got)


def torus(R0, mirror):
    """The free-boundary cylinder of tests/test_cylinder.py in a torus of major radius R0, and a window with
    k = n / R0 = 1/2 and -1/2 +- 1."""
    nfp = int(R0)
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, nfp, mirror, free=True)
    return eq, dict(n0=nfp // 2, m_range=(-2, 4), j_range=(-1, 1), grid=32)


def cylinder_profile(m, k, region, r_in, r_out, e_in, e_out, rho, axis):
    """b_r / i, b_theta and b_z of the harmonic exp[i(m theta + k z)] at the radii rho of a cylinder region whose
    faces r_in, r_out are displaced by e_in, e_out (axis: the region r < r_out, regular on the axis)."""
    fs, mu = cyl._basis(m, k, region.mu), region.mu
    G = lambda f, r: mu * m * f[0](r) / r + k * f[1](r)
    F = lambda r: m * region.Bth(r) / r + k * region.Bz(r)
    if axis:
        C = np.array([F(r_out) * e_out / G(fs[0], r_out), 0.0])
    else:
        A = np.array([[G(fs[0], r_in), G(fs[1], r_in)], [G(fs[0], r_out), G(fs[1], r_out)]])
        C = np.linalg.solve(A, np.array([F(r_in) * e_in, F(r_out) * e_out]))
    return (sum(C[j] * G(fs[j], rho) for j in range(2)),
            sum(C[j] * (-mu * fs[j][1](rho) - m * k / rho * fs[j][0](rho)) for j in range(2)),
            sum(C[j] * (mu * mu - k * k) * fs[j][0](rho) for j in range(2)))


def cylinder_errors(R0, mirror, wall, setting, solve=on_elements):
    """Field of one harmonic m = -2, -1, 1, 2, 3 on both interfaces against the exact cylinder: the largest error
    in every region relative to the largest exact value (3, 3) [region, component], and the largest error
    relative to the local value at the radii r <= 0.03 of the axis region."""
    eq, window = torus(R0, mirror)
    res = mist2.Resolution(**window, **setting, wall=wall)
    mn = res.labels(eq.nfp)
    sJ = 1.0 if mirror else -1.0
    edge = np.concatenate([[0.0], FREE_RADII[:2], [FREE_RADII[1] + wall * (FREE_RADII[2] - FREE_RADII[1])]])
    width = np.diff(np.concatenate([[0.0], FREE_RADII]))  # of the regions; the chart of the vacuum region ends at 1.6
    r0 = np.geomspace(1e-4 if res.axis == "zernike" else 1e-2, 1, 25)
    shift = np.array([0.0, 1.0, 0.7, 0.0])  # displacement of the axis, the two interfaces and the wall
    worst, near = np.zeros((3, 3)), 0.0
    for m in (-2, -1, 1, 2, 3):
        l = int(np.flatnonzero((mn[:, 0] == m) & (mn[:, 1] == window["n0"]))[0])
        eta = np.zeros((2, len(mn)))
        eta[:, l] = shift[1:3]
        field = solve(eq, res, eta.ravel(), radii=[r0, None, None])
        for i, f in enumerate(field):
            rho = edge[i] + f.r * width[i]
            br, bth, bz = cylinder_profile(m, sJ * mn[l, 1] / R0, FREE_REGIONS[i], edge[i], edge[i + 1], shift[i],
                                           shift[i + 1], rho, i == 0)
            exact = [1j * sJ * R0 * rho * br, sJ * R0 * width[i] * bth, rho * width[i] * bz]
            for c, (got, ex) in enumerate(zip((f.P[:, l], f.Jbt[:, l], f.Jbz[:, l]), exact)):
                worst[i, c] = max(worst[i, c], np.abs(got - ex).max() / np.abs(ex).max())
                if i == 0:
                    near = max(near, np.abs(got / ex - 1)[r0 <= 0.03].max())
    return worst, near


EXACT = np.array([[1.5e-8, 1.1e-8, 7.5e-8], [4.7e-9, 3.5e-9, 1.6e-7], [9.5e-8, 2.6e-8, 4.2e-7]])  # FINE, R0 = 1e4


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("wall", [1.0, 0.5])
def test_field_follows_the_exact_cylinder(mirror, wall):
    """All regions and components at aspect ratio 1e4 with ``FINE``, both signs of the Jacobian: measured
    ``EXACT`` [region, component] (the toroidal correction), and 6.0e-8 of the local value at the radii from 1e-4
    to 0.03 of the axis region: the Zernike element is regular on the axis. The same bounds for the default field
    solve of the default setting of H, where these radii lie in a Zernike element of radius 0.1."""
    for setting, solve in ((FINE, on_elements), ({}, mode_fields)):
        worst, near = cylinder_errors(1e4, mirror, wall, setting, solve)
        assert (worst < 5 * EXACT).all(), (setting, worst)
        assert near < 5e-7, (setting, near)


@pytest.mark.slow
def test_field_error_on_the_cylinder_is_the_toroidal_correction():
    """Aspect ratio 100 against 1e4 with ``FINE``: the error of every region and component is 1e4 times larger
    (measured ratio 0.9999e4 to 1.0002e4), so ``EXACT`` holds no error of the elements. Then the other radial
    settings at aspect ratio 1e4: the default, a Zernike element inside r = 0.3 with two elements outside it, and
    a conducting core of radius 1e-6 (compared at r >= 1e-2)."""
    near, far = cylinder_errors(100.0, False, 0.5, FINE)[0], cylinder_errors(1e4, False, 0.5, FINE)[0]
    assert (np.abs(near / far / 1e4 - 1) < 1.5e-3).all(), near / far
    for mirror in (False, True):
        worst, local = cylinder_errors(1e4, mirror, 0.5, {})  # measured 5.3e-8, 3.6e-6, 2.0e-5 in the annulus
        assert (worst < 5 * np.array([EXACT[0], [5.3e-8, 3.6e-6, 2.0e-5], [9.5e-8, 4.6e-7, 4.7e-7]])).all(), worst
        assert local < 5e-7, local
        worst, local = cylinder_errors(1e4, mirror, 0.5, ref.SETTINGS["disc0.3"])
        assert (worst < 5 * np.array([EXACT[0], [4.7e-9, 1.9e-8, 1.7e-7], [9.5e-8, 1.7e-8, 4.1e-7]])).all(), worst
        assert local < 5e-7, local
        worst, _ = cylinder_errors(1e4, mirror, 0.5, dict(order=10, axis="cut", axis_radius=1e-6, axis_elements=12))
        assert (worst < 5 * np.array([EXACT[0], [4.7e-9, 3.5e-9, 1.6e-7], [9.5e-8, 1.7e-8, 4.1e-7]])).all(), worst


def element_edges(eq, res):
    """Boundaries of the annular elements of every region; the first one of the axis region is the radius of the
    Zernike element or of the conducting core."""
    space = np.linspace if res.axis == "zernike" else np.geomspace
    unit = np.linspace(0, 1, res.elements + 1)
    last = eq.regions - 1 if eq.free else 0  # the vacuum region ends at the wall
    return [space(res.axis_radius, 1, res.axis_elements + 1)] + [(res.wall if i == last else 1.0) * unit
                                                                  for i in range(1, eq.regions)]


def identities(eq, window, res, v):
    """Largest relative residuals of the field of the displacement v.

    energy: the sum over the Gauss nodes of the elements of J (b.b - mu a.b), plus the gauge term of the faces,
    against eta' Hloc eta of every region. curl: i m b_zeta - i n b_theta = mu J b^r at those nodes. div: P across
    every element against the integral of -(i m J b^theta + i n J b^zeta) by Gauss-Legendre with 24 points. face:
    P = d_theta(C_t eta) + d_zeta(C_z eta) on the displaced faces, C_a = conv(sJ da B^a) of the equilibrium field.
    drive: the same against the face operator of MIST.
    """
    R, mn = eq.regions, res.labels(eq.nfp)
    m, n = mn[:, 0].astype(float), mn[:, 1].astype(float)
    L = len(mn)
    e = np.concatenate([np.zeros((1, L)), v.reshape(R - 1, L), np.zeros((1, L))])  # faces of region i: e[i], e[i + 1]
    mres = mx.Resolution(**window)
    sp = mop._spectral(mres, eq.nfp)
    w = geo.wave(eq, *geo.angle_grid(eq.nfp, mres.grid))

    @jax.jit
    def metric(inner, outer, power, r):
        """conv of J h^tt, J h^tz, J h^zz, v^theta, v^zeta and (g_rr - g_ra v^a) / J at radius r; sign of J."""
        c, dc = geo.coefficients(inner, outer, power, r)
        f = geo.frame(eq, w, c, dc)
        J = geo.det3(f)
        g = jnp.einsum("pai,pbi->pab", f, f)
        h = geo.inv2(g[:, 1:, 1:])
        u = jnp.einsum("pab,pb->pa", h, g[:, 1:, 0])
        grr = g[:, 0, 0] - jnp.sum(u * g[:, 1:, 0], axis=1)
        return mop._project(sp, mres.grid, jnp.stack([J * h[:, 0, 0], J * h[:, 0, 1], J * h[:, 1, 1], u[:, 0], u[:, 1],
                                                      grr / J])), jnp.sign(jnp.mean(J))

    x, wx = radial.gauss(res.quad or res.order)
    edges = element_edges(eq, res)
    nodes, weights = [], []
    for i, ed in enumerate(edges):
        a, h = ed[:-1, None], np.diff(ed)[:, None]
        r, wr = (a + h * (x + 1) / 2).ravel(), (h * wx / 2).ravel()
        if i == 0 and res.axis == "zernike":
            rho, wq = radial.axis_rule(res.zernike_order, int(np.abs(m).max()), res.axis_quad)
            r, wr = np.concatenate([ed[0] * rho, r]), np.concatenate([ed[0] * wq, wr])
        nodes.append(r), weights.append(wr)
    Hloc = ref.region_blocks(lambda q: mist2.assemble(q, res), eq)[0]
    mb = ref.mist_blocks(eq, window, 4, res.wall, 1e-2)  # its face matrices; the radial steps are not used
    gauge = ref.gauge_part(mn, np.asarray(eq.mu), mb.sJ, mb.Ct, mb.Cz)
    out = dict.fromkeys(("energy", "curl", "div", "face", "drive"), 0.0)
    for i, f in enumerate(on_elements(eq, res, v, radii=nodes)):
        mu, W, curl, scale = float(eq.mu[i]), 0.0, 0.0, 0.0
        for k, r in enumerate(f.r):
            C, sJ = metric(eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), r)
            C = np.asarray(C)
            Jh = np.block([[C[0], C[1]], [C[1], C[2]]])
            # covariant b_theta, b_zeta
            b = np.linalg.solve(Jh, np.concatenate([f.Jbt[k] + C[3] @ f.P[k], f.Jbz[k] + C[4] @ f.P[k]]))
            bb = np.real(np.vdot(f.P[k], C[5] @ f.P[k]) + np.vdot(b, Jh @ b))
            ab = -np.sum(2 / n * np.imag(np.conj(f.Jbt[k]) * f.P[k]))  # in the gauge a_zeta = 0
            W += weights[i][k] * float(sJ) * (bb - mu * ab)
            curl = max(curl, np.abs(1j * m * b[L:] - 1j * n * b[:L] - mu * f.P[k]).max())
            scale = max(scale, np.abs(n * b[:L]).max())
        g = sum(e[i + s] @ gauge[i, s, s] @ e[i + s] for s in (0, 1))
        hl = sum(e[i + a] @ Hloc[i, a, b] @ e[i + b] for a in (0, 1) for b in (0, 1))
        out["energy"], out["curl"] = max(out["energy"], abs(W + g - hl) / abs(hl)), max(out["curl"], curl / scale)

    xg, wg = radial.gauss(24)
    spans = [np.stack([ed[:-1], ed[1:]], axis=1) for ed in edges]
    if res.axis == "zernike":
        spans[0] = np.concatenate([[[edges[0][0] / 50, edges[0][0]]], spans[0]])
    radii = [np.concatenate([np.concatenate([[a], a + (b - a) * (xg + 1) / 2, [b]]) for a, b in s]) for s in spans]
    for f, span in zip(on_elements(eq, res, v, radii=radii), spans):
        for j, (a, b) in enumerate(span):
            s = slice(26 * j, 26 * (j + 1))
            dP = -1j * (m * f.Jbt[s] + n * f.Jbz[s])[1:-1]
            resid = f.P[s][-1] - f.P[s][0] - (b - a) / 2 * wg @ dP
            out["div"] = max(out["div"], np.abs(resid).max() / np.abs(f.P).max())

    for i, f in enumerate(on_elements(eq, res, v)):
        scale = np.abs(f.P).max()
        assert f.r[-1] == edges[i][-1] and (i == 0 or f.r[0] == 0)
        for side, P in ((0, f.P[0]), (1, f.P[-1])):
            if (i, side) not in ((0, 0), (R - 1, 1)):  # the displaced faces
                shift = e[i + side]
                flux = 1j * (m * (mb.Ct[i, side] @ shift) + n * (mb.Cz[i, side] @ shift))
                out["face"] = max(out["face"], np.abs(P - flux).max() / scale)
                out["drive"] = max(out["drive"], np.abs(P - mb.drive[i, side] @ shift).max() / scale)
    return out


def check_identities(got):
    """Largest residuals measured in the four cases and the settings below: energy 2.4e-12 (ncsx_p1.00), curl
    6.4e-15, div 6.7e-16, face 6.5e-14 (W7-X)."""
    assert got["energy"] < 2e-11 and got["curl"] < 5e-14 and got["div"] < 6e-15, got
    assert got["face"] < 5e-13 and got["drive"] < 5e-13, got


def test_field_identities_on_the_tokamak():
    """Divergence, face conditions, radial curl and region energy of the lowest mode with ``FINE``, wall at 0.5."""
    eq, window = case("tokamak")
    res = mist2.Resolution(**window, **FINE, wall=0.5)
    check_identities(identities(eq, window, res, lowest(eq, res)))


@pytest.mark.slow
@pytest.mark.parametrize("name, fixed", CASES)
@pytest.mark.parametrize("setting", ["default", "accurate", "coarse core"])
def test_field_identities(name, fixed, setting):
    """The same in every case for the default, a Zernike element inside r = 0.1 with elements outside it, and a
    conducting core of radius 1e-2; every wall of ``ref.walls``."""
    eq, window = case(name, fixed)
    for wall in ref.walls(eq):
        res = mist2.Resolution(**window, **ref.SETTINGS[setting], wall=wall)
        check_identities(identities(eq, window, res, lowest(eq, res)))


def test_radii_guards_and_one_program_for_n0_and_wall():
    """Default radii, radii of the caller, a complex displacement, the argument checks, and no new compilation
    for another n0 or wall, nor of the tangential components for another number of radii or radial setting."""
    eq, window = torus(1e4, False)
    res = mist2.Resolution(**window, **FINE, wall=0.5)
    L = len(res.labels(eq.nfp))
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 2 * L))
    fa, fb, fc = (on_elements(eq, res, x) for x in (a, b, a + 1j * b))
    assert [f.region for f in fa] == [0, 1, 2]
    np.testing.assert_allclose(fa[0].r, np.arange(1, 9) / 8, rtol=0, atol=1e-15)  # Zernike element on the region
    np.testing.assert_allclose(fa[1].r, np.arange(33) / 32, rtol=0, atol=1e-15)  # 4 elements, 8 samples in each
    np.testing.assert_allclose(fa[2].r, 0.5 * np.arange(33) / 32, rtol=0, atol=1e-15)  # up to the wall
    assert all(x.shape == (len(f.r), L) and x.dtype == complex for f in fa for x in f[2:])
    assert [len(f.r) for f in on_elements(eq, res, a, samples=2)] == [2, 9, 9]
    for f, g, h in zip(fa, fb, fc):
        for x, y, z in zip(f[2:], g[2:], h[2:]):
            assert np.abs(x + 1j * y - z).max() < 1e-14 * np.abs(z).max()  # linear in eta
    pick = [f.r[1::3] for f in fa]
    for f, g in zip(fa, on_elements(eq, res, a, radii=pick)):
        for x, y in zip(f[2:], g[2:]):
            assert np.abs(x[1::3] - y).max() < 1e-14 * np.abs(x).max()
    # the default solve of the (2, 6) setting: on the elements of its refinement, with their default radii
    fd = mode_fields(eq, replace(res, order=6, elements=2), a)
    inner = np.concatenate([0.1 * np.arange(1, 9) / 8, 0.1 + 0.9 * np.arange(1, 25) / 24])
    np.testing.assert_allclose(fd[0].r, inner, rtol=0, atol=1e-15)  # Zernike element inside 0.1, three outside
    refined = replace(res, axis_order=16, axis_radius=0.1, axis_elements=3)
    for f, g in zip(fd, on_elements(eq, refined, a), strict=True):
        for x, y in zip(f[1:], g[1:]):
            np.testing.assert_array_equal(x, y)

    with pytest.raises(ValueError, match="one array"):
        on_elements(eq, res, a, radii=[None, None])
    with pytest.raises(ValueError, match=r"entry 0 \(region 0\)"):
        on_elements(eq, res, a, radii=[[0.0, 0.5], None, None])  # the field is not defined on the axis itself
    with pytest.raises(ValueError, match=r"entry 2 \(region 2\)"):
        on_elements(eq, res, a, radii=[None, None, [0.6]])  # behind the conducting wall
    with pytest.raises(ValueError, match="vacuum behind it"):
        on_elements(eq, res, a, wall_flux=np.zeros(L), outer=0.5)
    fixed = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, 1e4, 10000)
    with pytest.raises(ValueError, match="free-boundary"):
        on_elements(fixed, replace(res, wall=1.0), a, wall_flux=np.zeros(L))
    with pytest.raises(ValueError, match="samples must be a positive number"):
        on_elements(eq, res, a, samples=0)
    with pytest.raises(ValueError, match=r"entry 1 \(region 1\)"):
        on_elements(eq, res, a, radii=[None, [0.5, np.nan], None])
    with pytest.raises(ValueError, match="eta needs .* 2 x 21 entries, not 41"):
        on_elements(eq, res, a[:-1])
    with pytest.raises(ValueError, match="wall_flux needs one entry per harmonic, 21, not 20"):
        on_elements(eq, res, a, wall_flux=np.zeros(L - 1), outer=0.8)
    with pytest.raises(ValueError, match="it needs wall_flux"):
        on_elements(eq, res, a, outer=0.8)

    programs = fld._coefficients_jit._cache_size(), fld._tangential_jit._cache_size()
    moved = on_elements(eq, replace(res, n0=3000, wall=0.7), a)
    assert (fld._coefficients_jit._cache_size(), fld._tangential_jit._cache_size()) == programs
    assert moved[2].r[-1] == 0.7 and np.abs(moved[1].P - fa[1].P).max() > 1e-2 * np.abs(fa[1].P).max()
    # the radii go through the program of the tangential components 64 at a time: 74 above, here 15 to 110
    for kw in (dict(samples=3), dict(samples=11), dict(radii=[np.linspace(0.05, 1, 70), np.linspace(0, 1, 5), None])):
        on_elements(eq, res, a, **kw)
    assert (fld._coefficients_jit._cache_size(), fld._tangential_jit._cache_size()) == programs
    on_elements(eq, replace(res, order=8, elements=3), a)  # another radial setting: its own coefficients
    assert (fld._coefficients_jit._cache_size(), fld._tangential_jit._cache_size()) == (programs[0] + 1, programs[1])


def test_field_solve_maps_the_regions_in_batches(monkeypatch):
    """Identity. The field solve maps all annular regions at once while the element matrices of its elements fit
    in ``fields._BATCH_BYTES`` (1 GiB), fewer otherwise, and with ``region_batch`` as many as take the memory of
    that many regions of H. One region at a time gives the same field to 8e-15 of the largest value of a
    component (measured: 9.2e-16)."""
    eq, window = torus(1e4, False)
    res = mist2.Resolution(**window, wall=0.5)
    fine = fld.field_resolution(res)
    L = len(res.labels(eq.nfp))
    assert fld._field_batch(eq, res, fine) is None
    assert fld._field_batch(eq, replace(res, region_batch=1), fine) == 1  # 2 x 7^2 of H against 4 x 11^2 a region
    assert fld._field_batch(eq, replace(res, region_batch=20), fine) is None  # 20 regions of H: 4 of the solve
    a = np.random.default_rng(2).standard_normal(2 * L)
    whole = mode_fields(eq, res, a)
    region_bytes = fld._ELEMENT_MATRICES * 8 * fine.elements * ((fine.order + 1) * L) ** 2
    monkeypatch.setattr(fld, "_BATCH_BYTES", 2 * region_bytes)
    assert fld._field_batch(eq, res, fine) is None
    monkeypatch.setattr(fld, "_BATCH_BYTES", 2 * region_bytes - 1)
    assert fld._field_batch(eq, res, fine) == 1
    for f, g in zip(mode_fields(eq, res, a), whole, strict=True):
        np.testing.assert_array_equal(f.r, g.r)
        for x, y in zip(f[2:], g[2:]):
            np.testing.assert_allclose(x, y, rtol=0, atol=8e-15 * np.abs(y).max())


def test_field_of_the_mirror_image():
    """NCSX at finite pressure, Z -> -Z with mu -> -mu: sJ = -1 in every region of a non-axisymmetric equilibrium
    with mu != 0. The field of a complex displacement by the default solve is minus that of the original,
    digit for digit."""
    eq, window = case("ncsx_p1.00")
    res = mist2.Resolution(**window)
    eta = np.array([1, 1j]) @ np.random.default_rng(1).standard_normal((2, (eq.regions - 1) * len(res.labels(eq.nfp))))
    for f, g in zip(mode_fields(eq, res, eta), mode_fields(ref.mirror_image(eq), res, eta), strict=True):
        for x, y in zip(f[2:], g[2:]):
            np.testing.assert_array_equal(y, -x)


@pytest.mark.slow
def test_field_next_to_a_conducting_core_is_refined():
    """NCSX at finite pressure with a conducting core of radius 1e-2 on two elements (boundaries 1e-2, 0.1, 1),
    lowest mode, the axis region on 41 radii from the core to the interface against 16 elements of order 12. The
    default solve takes twelve elements of order 10 there, six per decade of the radius: P, J b^theta, J b^zeta to
    1e-6 (measured: 2.8e-7 in J b^theta); the two elements of order 6 of the setting leave more than 1e-3."""
    eq, window = case("ncsx_p1.00")
    core = dict(axis="cut", axis_radius=1e-2)
    res = mist2.Resolution(**window, **core, axis_elements=2)
    assert fld.field_resolution(res).axis_elements == 12
    v = lowest(eq, mist2.Resolution(**window, **FINE))
    radii = [np.geomspace(1e-2, 1, 41)] + [None] * (eq.regions - 1)
    exact = on_elements(eq, mist2.Resolution(**window, **core, order=12, elements=4, axis_elements=16), v, radii=radii)
    np.testing.assert_allclose(difference(mode_fields(eq, res, v, radii=radii)[:1], exact[:1])[0], 0, rtol=0, atol=1e-6)
    assert difference(on_elements(eq, res, v, radii=radii)[:1], exact[:1])[0].max() > 1e-3


# Axis region at r >= 0.1, default solve against a conducting core of radius 1e-4 (``CORE``): the lowest and the
# highest eigenvector, and a random displacement
ANY_DISPLACEMENT = {
    "ncsx_p1.00": ([2.5e-8, 1.2e-7, 7.6e-9], [1.2e-7, 1.5e-6, 1.0e-8], [6.6e-8, 5.0e-7, 1.0e-8]),
    "w7x_vacuum": ([1.2e-7, 9.3e-7, 9.5e-8], [6.5e-8, 1.4e-6, 1.0e-8], [2.8e-8, 2.4e-7, 1.0e-8]),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(ANY_DISPLACEMENT))
def test_default_field_solve_in_the_axis_region_for_any_displacement(name):
    """The Zernike element of the field solve has 16 functions at least, so that its error at r >= 0.1 does not
    depend on the displacement: ``ANY_DISPLACEMENT``, where the 1e-7 to 1e-6 are the conducting core of the
    reference, (1e-4 / r)^2 of the harmonics |m| = 1. With the 8 functions of H the highest eigenvector has
    2.5e-7, 3.6e-6, 9.7e-9 on NCSX in place of 1.2e-7, 1.5e-6."""
    eq, window = case(name)
    res = mist2.Resolution(**window)
    op = mist2.assemble(eq, res)
    V = np.asarray(mist2.generalized_eigh(op.H, op.M)[1])
    radii = [np.linspace(0.1, 1, 46)] + [None] * (eq.regions - 1)
    etas = (V[:, 0], V[:, -1], np.random.default_rng(3).standard_normal(len(V)))
    for eta, measured in zip(etas, ANY_DISPLACEMENT[name], strict=True):
        core = on_elements(eq, mist2.Resolution(**window, **CORE), eta, radii=radii)
        got = difference(mode_fields(eq, res, eta, radii=radii)[:1], core[:1])[0]
        np.testing.assert_allclose(got / np.array(measured), 0, rtol=0, atol=5)
