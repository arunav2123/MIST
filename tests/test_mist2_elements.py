"""Radial tables and element algebra of mist2, and the elements alone against the exact straight cylinder.

The node matrices of a straight cylinder are known in closed form and are diagonal in the harmonics
(tests/mist2_reference.py). Stiffness, static condensation and the chain of elements are therefore tested
against the Bessel solution of tests/cylinder.py without geometry or projections: annular elements of degree p
with q Gauss points, and the Zernike element of the axis region. Every harmonic of a test is one row of a single
system, so couplings between harmonics must vanish as well.
"""
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial import legendre
from scipy import special

from mist2 import element, radial
from tests import cylinder as cyl
from tests import mist2_reference as ref

# annulus 0.6 < r < 1.1: 7 poloidal and 3 axial mode numbers, k^2 != mu^2
M_ANN, N_ANN = (x.ravel().astype(float)
                for x in np.meshgrid([-7, -2, -1, 0, 1, 3, 12], [-2.0, 0.5, 1.45], indexing="ij"))
# axis region r < 0.9: |m| up to 40, both signs
M_AXIS = np.repeat([0, 1, -1, 2, -2, 3, -3, 6, -6, 12, -12, 20, -20, 40, -40], 2).astype(float)
N_AXIS = np.tile([0.3, -1.5], len(M_AXIS) // 2)


def test_gauss_rule_and_integrated_legendre_basis():
    for q in (2, 6, 12):
        x, w = radial.gauss(q)
        x0, w0 = legendre.leggauss(q)
        np.testing.assert_allclose(x, x0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(w, w0, rtol=0, atol=1e-14)
    p = 9
    x, w = legendre.leggauss(p + 3)
    phi, dphi = radial.lobatto(p, x)
    assert phi.shape == dphi.shape == (p + 3, p + 1)  # (points, functions)
    np.testing.assert_allclose(phi[:, 0], (1 - x) / 2, atol=1e-15)
    np.testing.assert_allclose(phi[:, 1], (1 + x) / 2, atol=1e-15)
    P = lambda j, t: legendre.legval(t, np.eye(p + 1)[j])
    for j in range(2, p + 1):
        np.testing.assert_allclose(phi[:, j], (P(j, x) - P(j - 2, x)) / np.sqrt(2 * (2 * j - 1)), atol=1e-14)
        np.testing.assert_allclose(dphi[:, j], np.sqrt((2 * j - 1) / 2) * P(j - 1, x), atol=1e-14)
    ends = radial.lobatto(p, np.array([-1.0, 1.0]))[0]
    np.testing.assert_allclose(ends[:, :2], np.eye(2), atol=1e-15)  # vertex functions
    np.testing.assert_allclose(ends[:, 2:], 0.0, atol=1e-14)  # interior functions vanish at both ends
    gram = np.einsum("q,qi,qj->ij", w, dphi[:, 2:], dphi[:, 2:])  # the derivatives are orthonormal
    np.testing.assert_allclose(gram, np.eye(p - 1), atol=1e-13)


def test_zernike_table_and_axis_rule():
    N, m = 5, np.array([0.0, 1.0, -1.0, 2.0, -7.0, 20.0])
    rho = np.linspace(0.05, 1.0, 9)
    A, dA = radial.zernike(m, N, rho)
    assert A.shape == dA.shape == (len(m), len(rho), N + 1)
    s, x = rho**2, 2 * rho**2 - 1
    for l, ml in enumerate(m):
        e = 2 if ml == 0 else int(abs(ml))
        np.testing.assert_allclose(A[l, :, N], rho**e, rtol=1e-13)  # boundary function
        np.testing.assert_allclose(dA[l, :, N], e * rho ** (e - 1), rtol=1e-13)
        for j in range(N):
            c = np.sqrt(2 * j + e + 2)
            Pj = special.eval_jacobi(j, 1, e, x)
            dPj = (j + e + 2) / 2 * special.eval_jacobi(j - 1, 2, e + 1, x) if j else 0 * x  # d P_j / dx
            Z = c * rho**e * (1 - s) * Pj
            dZ = c * ((e * rho ** (e - 1) - (e + 2) * rho ** (e + 1)) * Pj + rho**e * (1 - s) * 4 * rho * dPj)
            np.testing.assert_allclose(A[l, :, j], Z, rtol=1e-11, atol=1e-13 * np.abs(Z).max())
            np.testing.assert_allclose(dA[l, :, j], dZ, rtol=1e-11, atol=1e-12 * np.abs(dZ).max())
        assert np.abs(A[l, -1, :N]).max() < 1e-13  # interior functions vanish at rho = 1
    h = 1e-6  # the derivative table is the derivative of the function table
    fd = (radial.zernike(m, N, rho[1:-1] + h)[0] - radial.zernike(m, N, rho[1:-1] - h)[0]) / (2 * h)
    np.testing.assert_allclose(dA[:, 1:-1], fd, rtol=1e-6, atol=1e-7 * np.abs(dA).max())

    for N, M in ((6, 5), (8, 20), (4, 0)):
        rho, w = radial.axis_rule(N, M)
        nq = N + 4 + (M + 1) // 2
        assert rho.shape == w.shape == (nq,) and np.all((rho > 0) & (rho < 1))
        for k in (0, 1, nq, 2 * nq - 1):  # Gauss in s = rho^2: exact for rho times a polynomial of degree 2 nq - 1 in s
            assert abs(np.sum(w * rho ** (2 * k + 1)) - 1 / (2 * k + 2)) < 1e-14
    assert radial.axis_rule(6, 5, 21)[0].shape == (21,)


def stiffness(*arrays):
    """``element.stiffness`` of NumPy arrays (Q00, Q10, Q11, A, dA, wq)."""
    return element.stiffness(*map(jnp.asarray, arrays))


def _nodes(rng, nq, L):
    """Node matrices without special structure: Q00 symmetric, Q11 symmetric positive definite, Q10 general."""
    a, b = rng.standard_normal((2, nq, L, L))
    Q11 = np.einsum("qij,qkj->qik", a, a) + L * np.eye(L)
    Q00 = b + b.transpose(0, 2, 1) + 6 * L * np.eye(L)
    return Q00, 0.3 * rng.standard_normal((nq, L, L)), Q11


def test_stiffness_is_the_quadrature_sum_and_symmetric():
    rng = np.random.default_rng(0)
    nq, L, p = 7, 3, 4
    x, w = legendre.leggauss(nq)
    A, dA = radial.lobatto(p, x)
    Q00, Q10, Q11 = _nodes(rng, nq, L)
    K = np.asarray(stiffness(Q00, Q10, Q11, A, dA, w))
    assert K.shape == ((p + 1) * L, (p + 1) * L) and K.dtype == np.float64
    direct = (np.einsum("q,qi,qj,qlk->iljk", w, A, A, Q00) + np.einsum("q,qi,qj,qlk->iljk", w, dA, dA, Q11)
              + np.einsum("q,qi,qj,qlk->iljk", w, dA, A, Q10) + np.einsum("q,qi,qj,qkl->iljk", w, A, dA, Q10))
    scale = np.abs(direct).max()
    assert np.abs(K - direct.reshape(K.shape)).max() < 1e-13 * scale  # (function i, harmonic l) has the index i L + l
    assert np.abs(K - K.T).max() < 1e-14 * scale
    # one table per harmonic (the form of the axis element)
    A3, dA3 = rng.standard_normal((2, L, nq, p + 1))
    K3 = np.asarray(stiffness(Q00, Q10, Q11, A3, dA3, w))
    direct = (np.einsum("q,lqi,kqj,qlk->iljk", w, A3, A3, Q00) + np.einsum("q,lqi,kqj,qlk->iljk", w, dA3, dA3, Q11)
              + np.einsum("q,lqi,kqj,qlk->iljk", w, dA3, A3, Q10) + np.einsum("q,lqi,kqj,qkl->iljk", w, A3, dA3, Q10))
    assert np.abs(K3 - direct.reshape(K3.shape)).max() < 1e-13 * np.abs(direct).max()
    same = np.asarray(stiffness(Q00, Q10, Q11, np.tile(A, (L, 1, 1)), np.tile(dA, (L, 1, 1)), w))
    assert np.abs(same - K).max() < 1e-13 * scale


@pytest.mark.parametrize("p", [4, 1])
def test_condense_merge_and_chain_against_one_dense_solve(p):
    """Three elements of degree p with three coupled harmonics: the chain of the condensed elements is the Schur
    complement of the assembled matrix on the two end values, computed here by one dense solve. Degree 1 has no
    interior function: nothing is condensed in an element."""
    rng = np.random.default_rng(1)
    E, L = 3, 3
    x, w = legendre.leggauss(p)
    A, dA = radial.lobatto(p, x)
    nb, ni = 2 * L, (p - 1) * L
    Ks = [np.asarray(stiffness(*_nodes(rng, p, L), A, dA * 2 * E, w / (2 * E))) for _ in range(E)]

    def schur(K, keep):
        rest = np.setdiff1d(np.arange(K.shape[0]), keep)
        Kbb, Kbi, Kii = K[np.ix_(keep, keep)], K[np.ix_(keep, rest)], K[np.ix_(rest, rest)]
        return Kbb - Kbi @ np.linalg.solve(Kii, Kbi.T)

    first = np.asarray(element.condense(jnp.asarray(Ks[0]), nb, True))
    np.testing.assert_allclose(first, schur(Ks[0], np.arange(nb)), rtol=0, atol=1e-12 * np.abs(Ks[0]).max())
    assert np.array_equal(first, first.T)
    if ni:
        last = np.asarray(element.condense(jnp.asarray(Ks[0]), ni, False))
        np.testing.assert_allclose(last, schur(Ks[0], nb + np.arange(ni)), rtol=0, atol=1e-12 * np.abs(Ks[0]).max())
    else:
        np.testing.assert_allclose(first, Ks[0], rtol=0, atol=1e-14 * np.abs(Ks[0]).max())

    # global numbering: the E + 1 vertex values, then the interior functions of every element
    size = (E + 1) * L + E * ni
    big = np.zeros((size, size))
    for e, K in enumerate(Ks):
        idx = np.concatenate([e * L + np.arange(2 * L), (E + 1) * L + e * ni + np.arange(ni)])
        big[np.ix_(idx, idx)] += K
    ends = np.concatenate([np.arange(L), E * L + np.arange(L)])
    dense = schur(big, ends)
    S = jnp.stack([element.condense(jnp.asarray(K), nb, True) for K in Ks])
    chained = np.asarray(element.chain(S))
    scale = np.abs(dense).max()
    assert chained.shape == (nb, nb) and np.abs(chained - dense).max() < 1e-12 * scale
    two = element.merge(S[0], S[1])
    assert np.abs(np.asarray(element.merge(two, S[2])) - dense).max() < 1e-12 * scale
    assert np.abs(np.asarray(element.merge(S[0], element.merge(S[1], S[2]))) - dense).max() < 1e-12 * scale
    assert np.abs(np.asarray(element.chain(S[:1])) - np.asarray(S[0])).max() < 1e-14 * scale
    assert np.abs(np.asarray(element.chain(S[:2])) - np.asarray(two)).max() < 1e-14 * scale


def annulus(m, n, region, sJ, r_in, r_out, E, p, q, r_end=1.0):
    """Hloc (2L, 2L), face-major, of the chart interval [0, r_end] of the annulus as (bending part, gauge part)."""
    x, wx = radial.gauss(q)
    phi, dphi = radial.lobatto(p, x)
    L, width, h = len(m), r_out - r_in, r_end / E
    S = []
    for e in range(E):
        Q = ref.cylinder_nodes(m, n, region.mu, sJ, r_in + h * (e + (x + 1) / 2) * width, width)
        S.append(element.condense(stiffness(*Q, phi, dphi * 2 / h, wx * h / 2), 2 * L, True))
    S = np.asarray(element.chain(jnp.stack(S)))
    T0, G0 = ref.cylinder_face(m, n, region, sJ, r_in)
    T1, G1 = ref.cylinder_face(m, n, region, sJ, r_in + r_end * width)
    T = np.concatenate([T0, T1])
    return T[:, None] * S * T[None, :], region.mu * sJ * np.diag(np.concatenate([-G0, G1]))


def axis(m, n, region, sJ, a, N):
    """Hloc[1, 1] (L, L) of the axis region r < a with one Zernike element, as (bending part, gauge part)."""
    L = len(m)
    rho, wq = radial.axis_rule(N, int(np.abs(m).max()))
    A, dA = radial.zernike(m, N, rho)
    Q = ref.cylinder_nodes(m, n, region.mu, sJ, a * rho, a)
    S = np.asarray(element.condense(stiffness(*Q, A, dA, wq), L, False))
    T, G = ref.cylinder_face(m, n, region, sJ, a)
    return T[:, None] * S * T[None, :], region.mu * sJ * np.diag(G)


def by_harmonic(H):
    """(L, 2, 2) [face, eta] of every harmonic out of a face-major (2L, 2L) matrix, and the largest other entry."""
    L = H.shape[0] // 2
    a = np.arange(L)
    out = np.stack([np.stack([H[a, a], H[a, L + a]], -1), np.stack([H[L + a, a], H[L + a, L + a]], -1)], 1)
    rest = H.copy()
    rest[a, a] = rest[a, L + a] = rest[L + a, a] = rest[L + a, L + a] = 0.0
    return out, np.abs(rest).max()


def worst(H, exact):
    """Largest error of a harmonic, relative to the largest entry of its exact 2 x 2 block."""
    return float((np.abs(by_harmonic(H)[0] - exact).max(axis=(1, 2)) / np.abs(exact).max(axis=(1, 2))).max())


@pytest.mark.parametrize("sJ", [1.0, -1.0])
@pytest.mark.parametrize("mu", [0.8, -1.7, 0.0])
def test_annular_elements_match_exact_cylinder(sJ, mu):
    """(E, p, q) = (4, 12, 12) on 0.6 < r < 1.1, both orientations: measured 3.0e-14."""
    region = cyl.Region(mu, 1.0, 0.4)
    exact = ref.cylinder_exact(M_ANN, N_ANN, region, sJ, 0.6, 1.1)
    bend, gauge = annulus(M_ANN, N_ANN, region, sJ, 0.6, 1.1, 4, 12, 12)
    assert worst(bend + gauge, exact) < 1e-12
    assert by_harmonic(bend)[1] < 1e-12 * np.abs(exact).max()  # harmonics do not couple
    # conducting wall inside the region, at chart radius 0.4 (r = 0.8): the block of the inner face
    bend_w, gauge_w = annulus(M_ANN, N_ANN, region, sJ, 0.6, 1.1, 4, 12, 12, r_end=0.4)
    inner = ref.cylinder_exact(M_ANN, N_ANN, region, sJ, 0.6, 0.8)[:, 0, 0]
    walled = by_harmonic(bend_w + gauge_w)[0][:, 0, 0]
    assert np.abs(walled / inner - 1).max() < 1e-12  # measured 9.0e-15
    assert np.abs(walled / exact[:, 0, 0] - 1).max() > 1e-2  # control: the wall position counts
    # controls: the comparison fails without the gauge term, with the other sign of sJ in it, and with the
    # chart harmonic taken for the physical one (measured 3.3 to 35, 6.6 to 71, 4.3 to 41)
    if mu != 0:
        assert worst(bend, exact) > 1.0
        assert worst(bend - gauge, exact) > 1.0
    assert worst(bend + gauge, ref.cylinder_exact(M_ANN, N_ANN, region, -sJ, 0.6, 1.1)) > 1.0


@pytest.mark.parametrize("sJ", [1.0, -1.0])
def test_zernike_element_matches_exact_cylinder(sJ):
    """Axis region r < 0.9, |m| <= 40. Measured: N = 2, 3, 4: 2.7e-6, 1.5e-9, 3.0e-13; N = 6, 8, 12: <= 8.2e-14."""
    errors = {N: 0.0 for N in (2, 3, 4, 6, 8, 12)}
    for mu in (0.8, -0.6, 0.0, 2.5):
        region = cyl.Region(mu, 1.0)
        exact = ref.cylinder_exact(M_AXIS, N_AXIS, region, sJ, 0.0, 0.9)[:, 1, 1]
        scale = np.maximum(np.abs(exact), np.abs(mu * ref.cylinder_face(M_AXIS, N_AXIS, region, sJ, 0.9)[1]))
        for N in errors:
            bend, gauge = axis(M_AXIS, N_AXIS, region, sJ, 0.9, N)
            H = bend + gauge
            errors[N] = max(errors[N], float((np.abs(np.diag(H) - exact) / scale).max()),
                            float(np.abs(H - np.diag(np.diag(H))).max() / np.abs(exact).max()))
            if mu != 0 and N == 8:  # control: without the gauge term the error is of order one (measured 1.0)
                assert (np.abs(np.diag(bend) - exact) / scale).max() > 0.5
    assert max(errors[N] for N in (6, 8, 12)) < 1e-12, errors
    assert errors[4] < 3e-12 and errors[3] < 1.5e-8 and 1e-7 < errors[2] < 3e-5, errors  # spectral convergence


def _negative(K, keep):
    """Number of negative eigenvalues of an element matrix without its first (keep > 0) or last ``keep`` unknowns."""
    K = np.asarray(K)[keep:, keep:] if keep > 0 else np.asarray(K)[:keep, :keep]
    return int(np.sum(np.linalg.eigvalsh((K + K.T) / 2) < 0))


@pytest.mark.parametrize("sJ", [1.0, -1.0])
def test_condensation_is_exact_beyond_the_dirichlet_resonances(sJ):
    """mu = 30 on 0.7 < r < 1 and mu = 9 on r < 0.7: the interior blocks of the elements are indefinite and the
    Schur complements are still those of the exact solution. Measured: annulus (E, p) = (2, 14) 9.9e-14 to 1.6e-13,
    (4, 10) 1.8e-13, and (2, 6), the default, 5.3e-4; axis element N = 8: 2.2e-12, N = 6: 1.0e-6."""
    L = len(M_ANN)
    region = cyl.Region(30.0, 1.0, 0.2)
    x, wx = radial.gauss(14)
    phi, dphi = radial.lobatto(14, x)
    Q = ref.cylinder_nodes(M_ANN, N_ANN, 30.0, sJ, 0.7 + 0.15 * (x + 1) / 2, 0.3)  # the inner of two elements
    assert _negative(stiffness(*Q, phi, dphi * 4, wx / 4), 2 * L) > 0
    exact = ref.cylinder_exact(M_ANN, N_ANN, region, sJ, 0.7, 1.0)
    error = lambda E, p: worst(sum(annulus(M_ANN, N_ANN, region, sJ, 0.7, 1.0, E, p, p)), exact)
    assert error(2, 14) < 1e-11 and error(4, 10) < 1e-11
    assert 5e-5 < error(2, 6) < 5e-3  # control: the degree counts
    region = cyl.Region(9.0, 1.0)
    rho, wq = radial.axis_rule(8, int(np.abs(M_AXIS).max()))
    Q = ref.cylinder_nodes(M_AXIS, N_AXIS, 9.0, sJ, 0.7 * rho, 0.7)
    assert _negative(stiffness(*Q, *radial.zernike(M_AXIS, 8, rho), wq), -len(M_AXIS)) > 0
    exact = ref.cylinder_exact(M_AXIS, N_AXIS, region, sJ, 0.0, 0.7)[:, 1, 1]
    scale = np.maximum(np.abs(exact), np.abs(9.0 * ref.cylinder_face(M_AXIS, N_AXIS, region, sJ, 0.7)[1]))
    error = lambda N: float((np.abs(np.diag(sum(axis(M_AXIS, N_AXIS, region, sJ, 0.7, N))) - exact) / scale).max())
    assert error(8) < 1e-10 and 1e-7 < error(6) < 1e-5


def test_as_many_gauss_points_as_the_degree_is_the_accurate_rule():
    """(E, p) = (2, 6) on 0.3 < r < 1.5, mu = 0.8, (m, k) = (2, 0.5): 7.1e-7 with q = p, 4.5e-5 with q = p + 2."""
    m, n, region = np.array([2.0]), np.array([0.5]), cyl.Region(0.8, 1.0, 0.4)
    exact = ref.cylinder_exact(m, n, region, 1.0, 0.3, 1.5)
    err = {q: worst(sum(annulus(m, n, region, 1.0, 0.3, 1.5, 2, 6, q)), exact) for q in (6, 8)}
    assert err[6] < 5e-6 and err[8] > 10 * err[6], err  # measured ratio 63


@pytest.mark.parametrize("p, measured", [(1, 1.99), (2, 3.80), (3, 5.59)])
def test_annular_elements_converge_at_order_2p_in_the_element_size(p, measured):
    """Errors with 8 and 16 elements and q = p on 0.3 < r < 1.5: orders 1.99 (p = 1), 3.80 (p = 2) and 5.59 (p = 3),
    towards 2p."""
    m, n, region = np.array([2.0]), np.array([0.5]), cyl.Region(0.8, 1.0, 0.4)
    exact = ref.cylinder_exact(m, n, region, 1.0, 0.3, 1.5)
    e8, e16 = (worst(sum(annulus(m, n, region, 1.0, 0.3, 1.5, E, p, p)), exact) for E in (8, 16))
    assert abs(np.log2(e8 / e16) - measured) < 0.15, (e8, e16)
