"""Memory of the dense route (``Resolution.element_memory``): the elements of a region taken a few at a time, and an
element summed one radial node after the other and condensed by blocks, give the matrices of the elements taken all
at once; and the eigenvalue problem by ``mist2.generalized_eigh`` is that of ``mist.eig``."""
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist2
from mist import eig as mist_eig
from mist2 import region
from tests import mist2_reference as ref
from tests.test_blocks import _eq, _five_regions
from tests.test_mist2_blocks import EPS, resolution, same

ALL, BLOCKS = math.inf, 0.0  # every element of a region at once (the route before), every element by blocks


def one_element(res, L):
    """Memory in which one annular element fits and two do not: the annular elements are taken one after the other
    and the Zernike element, which has more functions per harmonic, by blocks."""
    return 1.5 * region.ELEMENT_MATRICES * 8 * ((res.order + 1) * L) ** 2 / 2**30


def matrices(eq, res, memory, wall=None, **kw):
    return mist2.assemble(eq, replace(res, element_memory=memory, **kw), wall=wall)


def compare(a, b, tol=1e-14):
    for x, y in zip(a[:4], b[:4]):  # H, M, H_bend, H_curv
        same(x, y, tol)
    np.testing.assert_allclose(np.asarray(a.fold), np.asarray(b.fold), rtol=10 * EPS)
    np.testing.assert_allclose(float(a.defect), float(b.defect), rtol=1e-6, atol=1e-15)
    np.testing.assert_array_equal(np.asarray(a.H), np.asarray(a.H).T)  # symmetric without rounding


def test_how_the_elements_are_taken():
    """The rule: six matrices of the size of an element matrix, (functions per harmonic x harmonics)^2, must fit in
    element_memory (GiB). None: all elements at once; k: k at a time; 0: one at a time, by blocks."""
    wide = mist2.Resolution(n0=1, m_range=(-32, 32), j_range=(-7, 7), grid=140)
    L = len(wide.labels(3))
    assert (L, wide.order + 1, wide.zernike_order + 1) == (975, 7, 17)
    assert region.element_batch(wide, L, 17, 1) == 0  # 17 x 975 = 16575 functions: 98 GiB by the estimate
    assert region.element_batch(wide, L, 7, 2) == 1  # 7 x 975 = 6825: 2.1 GiB an element
    assert region.element_batch(wide, 1387, 7, 2) == 0  # |m| <= 36, |j| <= 9: 4.2 GiB an element
    small = mist2.Resolution(n0=1, m_range=(-10, 10), j_range=(-2, 2), grid=64)
    assert region.element_batch(small, 105, small.zernike_order + 1, 1) is None
    assert region.element_batch(small, 105, 7, 8) is None
    assert region.element_batch(replace(wide, element_memory=ALL), L, 17, 1) is None
    assert region.element_batch(replace(small, element_memory=BLOCKS), 105, 7, 2) == 0
    assert region.element_batch(replace(wide, element_memory=8.0), L, 7, 4) == 3


@pytest.mark.parametrize("free, wall, five, radial", [
    (True, 1.0, False, "default"), (True, 0.6, False, "disc"), (False, None, False, "cut"),
    pytest.param(True, 0.8, True, "order8", marks=pytest.mark.slow),
    pytest.param(False, None, False, "disc", marks=pytest.mark.slow),
    pytest.param(True, 0.6, False, "cut", marks=pytest.mark.slow),
])
@pytest.mark.parametrize("memory", ["blocks", "one element"])
def test_the_matrices_do_not_depend_on_the_memory_of_the_elements(free, wall, five, radial, memory):
    """Torus cylinder (free and fixed boundary, wall inside the vacuum region, three and five regions; Zernike
    element alone, with annular elements, conducting core), every element by blocks, and the annular elements one at
    a time with the Zernike element by blocks, against all elements at once: every matrix to 1e-14 of its largest
    entry, the fold indicator to rounding."""
    eq, res = _five_regions() if five else _eq(free), resolution(radial)
    L = len(res.labels(eq.nfp))
    lean = matrices(eq, res, BLOCKS if memory == "blocks" else one_element(res, L), wall)
    compare(lean, matrices(eq, res, ALL, wall))


@pytest.mark.slow
@pytest.mark.parametrize("name, setting, wall, mirror", [
    ("tokamak", "accurate", 0.5, False), ("ncsx_p1.00", "default", 1.0, False), ("ncsx_p1.00", "default", 1.0, True)])
def test_the_matrices_do_not_depend_on_the_memory_on_stored_equilibria(name, setting, wall, mirror):
    """Free-boundary tokamak (nine regions, wall halfway), NCSX at finite pressure (mu != 0) and its mirror image
    (sJ = -1), every element by blocks against all at once: every matrix to 2e-13 of its largest entry."""
    eq = ref.load(name)[0]
    if mirror:
        eq = ref.mirror_image(eq)
    res, wall = ref.resolution(name, setting), wall if eq.free else None
    for batch in (None, 1):
        compare(matrices(eq, res, BLOCKS, wall, region_batch=batch), matrices(eq, res, ALL, wall), tol=2e-13)


def test_the_kinetic_matrix_does_not_depend_on_the_memory_of_the_elements():
    """The kinetic matrix takes a second Schur complement of every plasma region, at mu = 0, from the same
    elements: H and M by blocks against all elements at once."""
    eq, res = _eq(True), replace(resolution("disc"), mass_norm="kinetic")
    compare(matrices(eq, res, BLOCKS, 0.6), matrices(eq, res, ALL, 0.6))


def test_the_default_takes_the_elements_of_a_small_window_at_once():
    """Four GiB hold every element of a small window: the default is the program of all elements at once, bit for
    bit."""
    eq, res = _eq(True), resolution("disc")
    assert res.element_memory == 4.0
    a, b = mist2.assemble(eq, res, wall=0.6), matrices(eq, res, ALL, 0.6)
    for x, y in zip(a[:4], b[:4]):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_derivatives_and_batches_do_not_depend_on_the_memory_of_the_elements():
    """Forward and reverse derivatives of a weighted sum of H with respect to the Beltrami multipliers, and a batch
    over the toroidal mode number and the wall position (``jax.vmap``), by blocks against all elements at once."""
    eq, res = _eq(True), resolution("disc")
    tangent = jnp.asarray(np.random.default_rng(0).standard_normal(eq.mu.shape)) * (jnp.abs(eq.mu) > 0)

    def functions(memory):
        r = replace(res, element_memory=memory)
        H = lambda mu, n0=None, wall=0.6: mist2.assemble(eq.replace(mu=mu), r, n0=n0, wall=wall).H
        f = lambda mu: jnp.sum(H(mu) * jnp.cos(0.37 * jnp.arange(H(mu).size)).reshape(H(mu).shape))
        n0, walls = jnp.asarray([50.0, 51.0, 50.0]), jnp.asarray([0.6, 0.8, 0.9])
        return jax.jvp(f, (eq.mu,), (tangent,))[1], jax.grad(f)(eq.mu), jax.vmap(lambda a, b: H(eq.mu, a, b))(n0, walls)

    (jv, grad, batch), (jv0, grad0, batch0) = functions(BLOCKS), functions(ALL)
    np.testing.assert_allclose(float(jv), float(jv0), rtol=1e-10)
    same(grad, grad0, 1e-10)
    same(batch, batch0, 1e-13)
    np.testing.assert_allclose(float(jv), float(grad @ tangent), rtol=1e-10)


@pytest.mark.parametrize("value", [-1.0, math.nan, "4"])
def test_a_memory_that_is_not_a_size_is_refused(value):
    with pytest.raises(ValueError, match="element_memory"):
        mist2.assemble(_eq(True), replace(resolution(), element_memory=value))


@pytest.mark.parametrize("blocks", [None, 2])
def test_eigenvalue_problem_equals_the_one_of_mist(blocks):
    """``mist2.generalized_eigh`` and ``mist2.spectrum`` against ``mist.eig`` on the free-boundary cylinder (two
    interfaces, area matrix): eigenvalues to 1e-12 of the largest, the vectors M-orthonormal eigenvectors of the
    Hermitian part of H, skew ratio and residual as reported there. blocks: the number of diagonal blocks of M (the
    interfaces), for which its Cholesky factor is taken block by block."""
    op = mist2.assemble(_eq(True), resolution("disc"), wall=0.6)
    H, M = op.H + 1e-9 * jnp.triu(jnp.ones_like(op.H), 1), op.M  # a Hessian that is not exactly symmetric
    w0, _ = mist_eig.generalized_eigh(H, M)
    w, V = mist2.generalized_eigh(H, M, blocks=blocks)
    scale = float(jnp.abs(w0).max())
    np.testing.assert_allclose(np.asarray(w), np.asarray(w0), rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(np.asarray(V.T @ M @ V), np.eye(len(w)), rtol=0, atol=1e-10)
    Hh = (H + H.T) / 2
    assert float(jnp.linalg.norm(Hh @ V - (M @ V) * w)) < 1e-11 * float(jnp.linalg.norm(Hh @ V))  # every pair
    sp0, sp = mist_eig.spectrum(H, M), mist2.spectrum(H, M, blocks=blocks)
    np.testing.assert_allclose(np.asarray(sp.values), np.asarray(sp0.values), rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(float(sp.skew), float(sp0.skew), rtol=1e-10)
    assert float(sp.raw_residual) < 10 * float(sp0.raw_residual) + 1e-12
    grad = jax.grad(lambda h: mist2.generalized_eigh(h, M, blocks=blocks)[0][0])(H)
    same(grad, jax.grad(lambda h: mist_eig.generalized_eigh(h, M)[0][0])(H), 1e-9)


def test_blocks_of_the_mass_matrix_must_divide_its_size():
    op = mist2.assemble(_eq(True), resolution("disc"), wall=0.6)
    with pytest.raises(ValueError, match="blocks"):
        mist2.generalized_eigh(op.H, op.M, blocks=7)
