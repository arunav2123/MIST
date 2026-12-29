"""Fourier windows and families of the interface operator on the SPEC benchmark G3V08L3Fi, its fold check and the
invariant of the rays."""
import numpy as np

import mist as mx
from mist import operator, rays


def test_window_given_by_ranges_equals_window_given_by_band(bench):
    """A window given as ranges of m and j is the window m0 +- band, |j| <= band when the two coincide."""
    a = mx.assemble(bench, mx.Resolution(band=1, steps=6, grid=24))
    b = mx.assemble(bench, mx.Resolution(steps=6, grid=24, m_range=(5, 7), j_range=(-1, 1)))
    np.testing.assert_allclose(np.asarray(a.H), np.asarray(b.H), atol=0)


def test_stellarator_symmetry_pairs_families(bench):
    """The families nu and Nfp - nu have equal spectra in a stellarator-symmetric equilibrium."""
    kw = dict(steps=6, grid=24, m_range=(-2, 2), j_range=(-1, 1))
    a = mx.assemble(bench, mx.Resolution(n0=-1, **kw))
    b = mx.assemble(bench, mx.Resolution(n0=1, **kw))
    wa = np.asarray(mx.generalized_eigh(a.H, a.M)[0])
    wb = np.asarray(mx.generalized_eigh(b.H, b.M)[0])
    np.testing.assert_allclose(wa, wb, rtol=1e-8, atol=1e-14 * np.abs(wa).max())


def test_ray_conserves_its_hamiltonian(bench):
    _, _, _, val = rays.trace(bench, 1, [0.2, 0.1], [36.0, -8.0], 4.0, 160)
    assert float(np.ptp(val) / val[0]) < 1e-10


def test_fold_check_is_positive_in_every_region_of_the_benchmark(bench):
    fold = operator.fold_check(bench, mx.Resolution(band=1, steps=6, grid=24))
    assert fold.shape == (bench.regions,) and (fold > 0).all()
