"""Autodiff of eigenvalues through geometry, regional collocation solve, assembly and eigensolver."""
import jax
import jax.numpy as jnp
import numpy as np

import mist as mx
from mist import sensitivity

RES = mx.Resolution(band=1, steps=6, grid=24)


def _direction(eq, name, seed):
    rng = np.random.default_rng(seed)
    leaf = getattr(eq, name)
    d = rng.standard_normal(leaf.shape)
    if name == "rz":
        d[0] = 0.0
        d[-1] = 0.0  # keep axis and fixed boundary
    zero = jax.tree_util.tree_map(jnp.zeros_like, eq)
    return zero.replace(**{name: jnp.asarray(d) * float(jnp.abs(leaf).max()) * 1e-3})


def _check(eq, name, seed, rtol, steps):
    """Central differences converge to the JVP until round-off: test the best step."""
    jv, fd = sensitivity.finite_difference_check(eq, RES, _direction(eq, name, seed), steps=steps)
    assert np.min(np.abs(fd - jv)) <= rtol * abs(jv), (name, jv, fd)


def test_jvp_vs_fd_mu(bench):
    # lambda depends weakly on mu here, so larger steps are needed to beat round-off.
    _check(bench, "mu", 0, 1e-5, (1e-1, 3e-2, 1e-2))


def test_jvp_vs_fd_geometry(bench):
    _check(bench, "rz", 1, 1e-5, (1e-3, 1e-4, 1e-5))


def test_jvp_vs_fd_field(bench):
    _check(bench, "bc", 2, 1e-4, (1e-4, 1e-5, 1e-6))


def test_reverse_equals_forward(bench):
    _, g = sensitivity.value_and_grad(bench, RES)
    d = _direction(bench, "rz", 3)
    _, jv = sensitivity.directional_derivative(bench, RES, d)
    rev = sum(float(jnp.vdot(a, b).real) for a, b in zip(jax.tree_util.tree_leaves(g), jax.tree_util.tree_leaves(d)))
    np.testing.assert_allclose(rev, float(jv), rtol=1e-9)
    assert np.all(np.asarray(g.pressure) == 0.0)  # p enters only through the equilibrium


def test_ballooning_jvp_through_field_line_tracing(bench):
    """Forward-mode derivative through RK4 field-line tracing and the line eigenproblem."""
    from mist import ballooning

    fn = lambda e: ballooning.solve(e, 2, 32.0, theta0=0.3, periods=4.0, points_per_period=32).values[0]
    d = _direction(bench, "rz", 5)
    _, jv = sensitivity.total_derivative(fn, bench, d)
    fd = []
    for h in (1e-3, 1e-4):
        ep = jax.tree_util.tree_map(lambda a, b: a + h * b, bench, d)
        em = jax.tree_util.tree_map(lambda a, b: a - h * b, bench, d)
        fd.append((float(fn(ep)) - float(fn(em))) / (2 * h))
    assert np.min(np.abs(np.array(fd) - jv)) <= 1e-5 * abs(jv), (jv, fd)


def test_tangent_between_separately_loaded_equilibria(bench):
    """Equilibria read from different files share a tree structure (tangent + jvp must work)."""
    from tests.conftest import BENCH

    other = mx.load_equilibrium(str(BENCH))
    shifted = other.replace(mu=other.mu * 1.01)
    tan = sensitivity.tangent_from_equilibria(shifted, bench, 0.5)
    np.testing.assert_allclose(np.asarray(tan.mu), np.asarray(bench.mu) * 0.01, rtol=1e-10)
    _, d = sensitivity.directional_derivative(bench, RES, tan)
    assert np.isfinite(float(d))
