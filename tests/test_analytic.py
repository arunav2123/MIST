"""Analytic checks that need no equilibrium file."""
import jax.numpy as jnp
import numpy as np

import mist  # noqa: F401  (enables float64)
from mist import fieldline, packets, symbol
from mist.eig import generalized_eigh, ritz


def test_slab_twenty_interfaces():
    N, h = 20, 0.1
    k = np.array([12.0, 4.0])
    B = np.tile([0.45, 1.0], (N + 1, 1))
    K = symbol.slab(k, B, [h] * (N + 1), np.zeros(N))
    x = np.linalg.norm(k) * h
    c = (B[0] @ k) ** 2 / np.linalg.norm(k)
    ref = 2 * c * (np.cosh(x) - np.cos(np.arange(1, N + 1) * np.pi / (N + 1))) / np.sinh(x)
    np.testing.assert_allclose(np.linalg.eigvalsh(np.asarray(K)), ref, rtol=1e-12)


def test_line_solver_lowest_mode():
    phi = np.linspace(0, np.pi, 257)
    one = np.ones_like(phi)
    val, _ = symbol.line(phi, one, 2 * one, one)  # -u'' - 2u = lambda u  ->  lambda_1 = 1 - 2
    assert abs(float(val[0]) + 1) < 2e-5


def test_generalized_eigh_matches_scipy():
    from scipy.linalg import eigh

    rng = np.random.default_rng(1)
    A = rng.standard_normal((12, 12)) + 1j * rng.standard_normal((12, 12))
    Bm = rng.standard_normal((12, 12))
    M = Bm @ Bm.T + 12 * np.eye(12)
    w, V = generalized_eigh(jnp.asarray(A), jnp.asarray(M))
    np.testing.assert_allclose(np.asarray(w), eigh((A + A.conj().T) / 2, M, eigvals_only=True), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(V.conj().T @ M @ V), np.eye(12), atol=1e-12)


def test_ritz_full_space_is_exact():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((8, 8))
    A = A + A.T
    val, _, r = ritz(jnp.asarray(A), jnp.eye(8), jnp.eye(8))
    np.testing.assert_allclose(np.asarray(val), np.linalg.eigvalsh(A), rtol=1e-12)
    assert float(r.max()) < 1e-12


def test_straight_field_line_labels_and_folding():
    g, nfp, periods = 32, 5, 9
    d = 2 * np.pi / nfp
    z = (np.arange(g * periods) / g - periods // 2) * d
    th = np.arange(g) * 2 * np.pi / g
    origin = g * (periods // 2) + g // 2
    label, ok = fieldline.trace_labels(lambda t, zz: 0.72 * jnp.ones_like(t), g, nfp, origin, periods)
    exact = th[:, None] - 0.72 * (z - z[origin])
    assert bool(ok)
    assert np.max(np.abs(np.exp(1j * np.asarray(label)) - np.exp(1j * exact))) < 1e-10
    mn = np.array([[2, -1], [2, 4], [4, -6]])
    wave = np.exp(2j * np.asarray(label)) * np.sin(np.arange(len(z)) * np.pi / len(z)) ** 4
    folded = packets.fold(jnp.asarray(wave)[:, :, None], periods, g, 4, nfp)[:, :, 0]
    t, q = np.meshgrid(th, np.arange(g) * d / g, indexing="ij")
    coef = np.asarray(packets.packet_basis(mn, t, q, folded)).ravel()
    direct = np.array([np.sum(wave * np.exp(-1j * (m * th[:, None] + n * z))) / g**2 for m, n in mn])
    assert np.max(np.abs(coef - direct)) < 1e-12


def test_grid_pitch_interpolant_is_exact_for_band_limited_data():
    g, nfp = 16, 3
    th, ze = np.meshgrid(2 * np.pi * np.arange(g) / g, 2 * np.pi * np.arange(g) / (g * nfp), indexing="ij")
    pitch = 0.4 + 0.1 * np.cos(th - nfp * ze)
    B = np.stack([pitch.ravel(), np.ones(g * g)], -1)
    f = fieldline.pitch_from_grid(B, g, nfp)
    tq, zq = jnp.array([0.3, 2.0]), jnp.array([0.1, 1.7])
    np.testing.assert_allclose(np.asarray(f(tq, zq)), 0.4 + 0.1 * np.cos(tq - nfp * zq), atol=1e-13)


def test_interface_ballooning_constant_coefficients():
    """Discrete line operator vs exact eigenvalues P (k pi / L)^2 + Q - C^2 / (4P), incl. phase twist."""
    from mist import ballooning as bl

    n, Lz = 800, 7.0
    z = jnp.linspace(0, Lz, n + 1)
    one = jnp.ones(n + 1)
    m, g, gam, bm, bp, D = 20.0, 3.0, 0.05, 1.1, 0.9, -0.3
    c = bl.LineCoefficients(z, 0 * z, one, g * one, gam * one, bm * one, bp * one, D * one)
    r = bl.solve(None, 1, m, coefficients=c)
    P = (bm**2 + bp**2) / (m * g)
    C = 2 * gam * bp / g
    exact = np.array([P * (k * np.pi / Lz) ** 2 + m * gam**2 / g + D - C**2 / (4 * P) for k in (1, 2, 3)])
    np.testing.assert_allclose(np.asarray(r.values[:3]), exact, rtol=1e-4)


def test_interchange_threshold_root():
    """sigma = smallest generalized eigenvalue of T relative to h, against numpy."""
    from mist import symbol

    rng = np.random.default_rng(4)
    a = rng.standard_normal((2, 2))
    h = a @ a.T + np.eye(2)
    Bm, Bp = rng.standard_normal(2), rng.standard_normal(2)
    T = np.outer(Bm, Bm) + np.outer(Bp, Bp)
    ref = np.min(np.linalg.eigvals(np.linalg.solve(h, T)).real)
    sigma = symbol.smallest_generalized_root(jnp.asarray(T)[None], jnp.asarray(h)[None])[0]
    np.testing.assert_allclose(float(sigma), ref, rtol=1e-12)
