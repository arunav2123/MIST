"""Vacuum region and conducting wall on free-boundary SPECTRE equilibria (examples/free_boundary).

The exact check of the vacuum block is the cylinder (tests/test_cylinder.py). Here the same operator runs
on three-dimensional free-boundary output: the loader, the force balance at the plasma boundary, the
Hermitian symmetry of the Hessian, the ordering in the wall position, and the vacuum null test.
"""
from pathlib import Path

import numpy as np
import pytest

import mist as mx
from mist import pressure

RUNS = Path(__file__).resolve().parents[1] / "examples" / "free_boundary"
WALLS = (1.0, 0.5, 0.1)


def _load(case):
    path = RUNS / case / f"{case}_opt.h5"
    if not path.exists():
        pytest.skip(f"free-boundary run {case} not present (examples/free_boundary/run_freeb.py)")
    return mx.load_equilibrium(str(path))


def _wall_scan(eq, **kw):
    spectra = []
    for wall in WALLS:
        op = mx.assemble(eq, mx.Resolution(wall=wall, **kw))
        sp = mx.spectrum(op.H, op.M)
        assert float(sp.skew) < 1e-4  # force/coordinate duality: the Hessian is Hermitian
        spectra.append(np.asarray(sp.values))
    fixed = eq.fixed_boundary()
    opf = mx.assemble(fixed, mx.Resolution(**kw))
    return spectra, np.asarray(mx.spectrum(opf.H, opf.M).values)


def _check_ordering(spectra, fixed):
    tol = 1e-8 * np.abs(spectra[0]).max()
    for a, b in zip(spectra[:-1], spectra[1:]):
        assert np.all(b - a >= -tol)  # the wall moving in raises every ordered eigenvalue
    assert fixed[0] >= spectra[-1][0] - tol  # the plasma boundary held fixed is an upper bound


def test_vacuum_field_with_free_plasma_boundary_is_a_minimum():
    """W7-X-like vacuum field (p = 0, mu = 0, no currents), Nfp = 5, plasma boundary free.

    A vacuum field minimizes the energy, so no eigenvalue may be negative beyond the accuracy of the
    equilibrium, which is the force-balance residual on the interfaces.
    """
    eq = _load("w7x_vacuum")
    assert eq.free and eq.plasma_regions == 2 and eq.regions == 3 and eq.interfaces == 2
    assert float(eq.mu[-1]) == 0.0 and float(eq.pressure[-1]) == 0.0
    fb = pressure.force_balance(eq)
    assert fb.relative_rms[-1] < 3e-4, fb.relative_rms  # the plasma boundary is in force balance
    noise = float(fb.residual_rms.max())
    spectra, fixed = _wall_scan(eq, n0=1, m_range=(-6, 6), j_range=(-2, 2), steps=12, grid=64)
    _check_ordering(spectra, fixed)
    assert spectra[0][0] > -noise, (spectra[0][:3], noise)
    assert fixed[0] > 0
    op = mx.assemble(eq, mx.Resolution(n0=2, m_range=(-6, 6), j_range=(-2, 2), steps=12, grid=64))
    assert float(mx.spectrum(op.H, op.M).values[0]) > 0


def test_free_boundary_tokamak_wall_ordering():
    """Axisymmetric tokamak with pressure, current and a vacuum region: n = 1 is a closed family."""
    eq = _load("tokamak")
    assert eq.free and eq.axisymmetric and eq.plasma_regions == 8
    with pytest.raises(ValueError, match="nontrivial Floquet sector"):
        mx.Resolution(n0=0, m_range=(-4, 4), j_range=(0, 0), grid=32).check(eq)
    spectra, fixed = _wall_scan(eq, n0=1, m_range=(-10, 10), j_range=(0, 0), steps=12, grid=64)
    _check_ordering(spectra, fixed)


def test_resistive_wall_modes_of_a_vacuum_field_decay():
    """W7-X-like vacuum field with a thin resistive wall halfway through the vacuum region.

    Nothing is unstable without the wall, so every wall mode must decay. The wall blocks must reproduce
    the two conducting-wall spectra: wall flux zero (wall at 0.5) and wall flux eliminated (wall at 1).
    """
    from mist.wall import conducting_wall_spectrum, resistive_wall

    eq = _load("w7x_vacuum")
    res = mx.Resolution(n0=2, m_range=(-6, 6), j_range=(-2, 2), steps=12, grid=64, wall=0.5)
    rw = resistive_wall(eq, res)
    assert rw.skew < 1e-4, rw.skew
    assert rw.valid and rw.unstable == 0 and np.all(rw.rates < 0), rw.rates[:4]
    scale = np.abs(rw.no_wall).max()
    np.testing.assert_allclose(rw.ideal_wall, conducting_wall_spectrum(eq, res, 0.5), rtol=0, atol=1e-10 * scale)
    np.testing.assert_allclose(rw.no_wall, conducting_wall_spectrum(eq, res, 1.0), rtol=0, atol=1e-6 * scale)
