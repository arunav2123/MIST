"""Perturbed field inside the regions (mist.fields): exact cylinder profile, div b = 0, wall conditions."""
from dataclasses import replace

import numpy as np

import mist as mx
from mist.fields import mode_fields
from mist.wall import resistive_wall
from tests import cylinder as cyl
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0

RES = mx.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), steps=12, grid=32)


def _eq():
    return cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)


def divergence(f, mn):
    """Residual of d_r P + D_theta (J b^theta) + D_zeta (J b^zeta) = 0 on uniform radial nodes.

    Simpson's rule over two segments, relative to the largest P of the region: fourth order, like the
    collocation, but a different quadrature from the one the solve uses.
    """
    m, n = mn.T
    dP = -(1j * m * f.Jbt + 1j * n * f.Jbz)
    h = f.r[1] - f.r[0]
    return np.abs(f.P[2:] - f.P[:-2] - h / 3 * (dP[:-2] + 4 * dP[1:-1] + dP[2:])).max() / np.abs(f.P).max()


def test_axis_region_follows_the_exact_cylinder_profile():
    """One harmonic of the first interface: the normal flux in the axis region is the regular Bessel solution.

    With rho = a s the radius, P = J b^s is proportional to s b_r(a s), and b_r = i (mu m f / rho + k f')
    for the regular f of tests/cylinder.py. The toroidal curvature (a / R0 = 7e-3) drives the neighbouring
    harmonics at the per cent level and changes this one at second order.
    """
    eq = _eq()
    mn = RES.labels(eq.nfp)
    L, a = len(mn), FREE_RADII[0]
    for m in (2, 3):
        l = int(np.flatnonzero((mn[:, 0] == m) & (mn[:, 1] == 50))[0])
        eta = np.zeros(eq.interfaces * L, dtype=complex)
        eta[l] = 1.0
        f = mode_fields(eq, RES, eta)[0]
        k, mu = -50 / R0, FREE_REGIONS[0].mu
        g, dg = cyl._basis(m, k, mu)[0]
        G = lambda rho: mu * m * g(rho) / rho + k * dg(rho)
        exact = f.r * G(a * f.r) / G(a)
        got = (f.P[:, l] / f.P[-1, l]).real
        assert np.abs(got - exact).max() < 1e-3, (m, np.abs(got - exact).max())
        assert np.abs(f.P[-1, l]) > 20 * np.abs(np.delete(f.P[-1], l)).max()  # the other harmonics are not driven
        assert np.abs(f.P[0]).max() < 1e-10 * np.abs(f.P).max()  # conducting cutoff at the axis


def test_field_is_divergence_free_and_meets_the_wall_conditions():
    eq = _eq()
    op = mx.assemble(eq, RES)
    v = np.asarray(mx.spectrum(op.H, op.M).vectors[:, 0])
    fields = mode_fields(eq, RES, v)
    assert [f.region for f in fields] == [0, 1, 2]
    assert np.abs(fields[-1].P[-1]).max() < 1e-10 * np.abs(fields[-1].P).max()  # conducting wall
    for f in fields[1:]:
        assert divergence(f, op.mn) < 1e-5, (f.region, divergence(f, op.mn))

    # thin resistive wall at 0.5 of the vacuum region: the vacuum region comes back in two parts
    res = replace(RES, wall=0.5)
    rw = resistive_wall(eq, res)
    flux = rw.flux[:, 0]
    fields = mode_fields(eq, res, rw.eta[:, 0], wall_flux=flux)
    assert [f.region for f in fields] == [0, 1, 2, 2]
    inner, outer = fields[-2], fields[-1]
    assert inner.r[-1] == outer.r[0] == 0.5 and outer.r[-1] == 1.0
    scale = np.abs(flux).max()
    assert np.abs(inner.P[-1] - flux).max() < 1e-10 * scale  # the prescribed flux, on both sides of the wall
    assert np.abs(outer.P[0] - flux).max() < 1e-10 * scale
    assert np.abs(outer.P[-1]).max() < 1e-10 * scale  # conducting wall behind it
    for f in fields[1:]:
        assert divergence(f, rw.mn) < 1e-5, (f.region, divergence(f, rw.mn))
