"""Test of the radial setting (mist2.convergence, Resolution.finer) on the cylinder of tests/cylinder.py in a torus
of aspect ratio 100 with mu = 30 between the radii 0.7 and 1: |mu| times the width is 9, which two elements of
order 6 resolve to 4e-4 of the lowest eigenvalues and one element not at all."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import eigh

import mist2
from tests import cylinder as cyl
from tests import mist2_reference as ref

Region = cyl.Region
WINDOW = dict(n0=50, m_range=(-3, 4), j_range=(-1, 1), grid=32)
DEFAULT = mist2.Resolution(**WINDOW)
COARSE = mist2.Resolution(**WINDOW, elements=1, axis_order=4)  # its next finer setting is the default
REGIONS = [Region(0.8, 1.0), Region(30.0, 1.0, 0.2), Region(0, 0.95, 0.5)]


def lowest(eq, res, k=4, **kw):
    op = mist2.assemble(eq, res, **kw)
    return eigh(np.asarray(op.H), np.asarray(op.M), eigvals_only=True)[:k]


@pytest.fixture(scope="module")
def cylinder():
    return cyl.torus_equilibrium(ref.RADII, REGIONS, ref.R0, ref.NFP)


def test_finer_setting(cylinder):
    """Identity: twice the annular elements of every region and four more functions (and Gauss points, if they
    are given) in the Zernike element; the window, the order and the radius are kept, and the setting is valid."""
    assert COARSE.finer() == replace(DEFAULT, axis_order=8)  # the default: the axis order of the window, which is 8
    assert DEFAULT.finer() == replace(DEFAULT, elements=4, axis_order=12)
    split = mist2.Resolution(**WINDOW, order=8, axis_order=4, axis_quad=14, axis_radius=0.3, axis_elements=3)
    assert split.finer() == replace(split, elements=4, axis_order=8, axis_quad=18, axis_elements=6)
    cut = mist2.Resolution(**WINDOW, axis="cut", axis_radius=1e-2, axis_elements=2)
    assert cut.finer() == replace(cut, elements=4, axis_elements=4)
    for res in (DEFAULT, split, cut):
        res.finer().check(cylinder)


def test_change_is_the_error_of_a_coarse_setting(cylinder):
    """Against scipy.linalg.eigh of mist2.assemble at the two settings: both sets of eigenvalues to 2e-14 of the
    largest (measured: 2.5e-15). Against the setting (4 elements, axis_order 12), whose own error is 9e-8 to 1.2e-7
    (measured against eight elements of order 12): one element with axis_order 4 changes the four lowest
    eigenvalues by 0.21 to 0.26, which is their error to 1 % of it (measured: 1.1e-3); the default changes them by
    2.8e-4 to 3.9e-4 (their error against eight elements of order 12: the same to 3e-4 of it)."""
    exact = lowest(cylinder, DEFAULT.finer())
    coarse, default = mist2.convergence(cylinder, COARSE), mist2.convergence(cylinder, DEFAULT)
    for c, res in ((coarse, COARSE), (default, DEFAULT)):
        assert c.resolution == res.finer()
        for values, r in ((c.values, res), (c.finer, c.resolution)):
            assert values.shape == (4,)
            np.testing.assert_allclose(values, lowest(cylinder, r), rtol=0, atol=2e-14 * np.abs(exact).max())
        np.testing.assert_array_equal(c.change, (c.values - c.finer) / np.abs(c.finer))
        np.testing.assert_array_equal(c.scaled, (c.values - c.finer) / np.abs(c.finer).max())
    assert np.all((coarse.change > 0.2) & (coarse.change < 0.27))
    np.testing.assert_allclose(coarse.change, (coarse.values - exact) / np.abs(exact), rtol=1e-2)
    assert np.all((default.change > 2.5e-4) & (default.change < 4.5e-4))


def test_values_and_mode_number(cylinder):
    """Identity: eigenvalues that are given replace the assembly at the setting (the first k are used; fewer than
    k are refused, as is k below one), a window with fewer than k eigenvalues gives them all, and a mode number as
    argument is the one of the resolution."""
    full = mist2.convergence(cylinder, DEFAULT)
    with pytest.raises(ValueError, match="values holds 3 eigenvalues: the 4 lowest"):
        mist2.convergence(cylinder, DEFAULT, values=full.values[:3])
    with pytest.raises(ValueError, match="positive number of eigenvalues"):
        mist2.convergence(cylinder, DEFAULT, k=0)
    every = mist2.convergence(cylinder, DEFAULT, k=1000)
    assert every.values.shape == every.finer.shape == (48,)
    np.testing.assert_array_equal(every.finer[:4], full.finer)
    given = mist2.convergence(cylinder, DEFAULT, k=2, values=lowest(cylinder, DEFAULT, 6))
    assert given.values.shape == given.finer.shape == given.change.shape == (2,)
    np.testing.assert_array_equal(given.finer, full.finer[:2])
    np.testing.assert_allclose(given.change, full.change[:2], rtol=0, atol=2e-14)  # 2.5e-15
    a, b = mist2.convergence(cylinder, DEFAULT, n0=150), mist2.convergence(cylinder, replace(DEFAULT, n0=150))
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_array_equal(x, y)
    assert np.abs(a.values - full.values).max() > 1e-3


@pytest.mark.slow
def test_wall_position():
    """Identity on a free-boundary cylinder: a wall position as argument is the one of the resolution, and it
    changes the eigenvalues."""
    eq = cyl.torus_equilibrium(np.array([0.7, 1.0, 1.6]), [Region(0.8, 1.0), Region(-0.6, 1.0, 0.2), REGIONS[2]],
                               ref.R0, ref.NFP, free=True)
    a, b = mist2.convergence(eq, DEFAULT, k=3, wall=0.5), mist2.convergence(eq, replace(DEFAULT, wall=0.5), k=3)
    for x, y in zip(a[:3], b[:3]):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)
    for values, res in ((a.values, DEFAULT), (a.finer, DEFAULT.finer())):
        np.testing.assert_allclose(values, lowest(eq, res, 3, wall=0.5), rtol=0, atol=2e-14)  # 2.4e-15
    assert np.abs(a.values - mist2.convergence(eq, DEFAULT, k=3).values).max() > 1e-4
