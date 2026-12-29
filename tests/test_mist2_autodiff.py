"""Derivatives of the mist2 operator and of its eigenvalues with respect to the equilibrium, the wall and n0.

Forward mode against central differences along stellarator-symmetric directions of the interface harmonics, the
field harmonics and the Beltrami multipliers; reverse mode against forward mode; exact zeros (pressure, the odd
columns that mist2 discards); the compiled functions of ``mist2.sensitivity``, kept from call to call; and the
eigenvalue derivative of MIST (``mist.sensitivity``) along the same tangent.
"""
from dataclasses import replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
import mist2
from mist import sensitivity as mist_sensitivity
from mist2 import operator as op2
from mist2 import sensitivity
from tests import cylinder as cyl
from tests import mist2_reference as ref

# case and wall position; the free-boundary cases with the wall inside the vacuum region
CASES = [("tokamak", 0.7), pytest.param("w7x_vacuum", 0.7, marks=pytest.mark.slow),
         pytest.param("ncsx_p1.00", 1.0, marks=pytest.mark.slow)]


def _directions(eq):
    """Symmetric tangents: random even columns of rz (axis and outermost surface fixed) and of bc, and mu."""
    rng = np.random.default_rng(0)
    zero = jax.tree_util.tree_map(jnp.zeros_like, eq)
    out = {}
    for leaf, columns in (("rz", (0, 3)), ("bc", (0, 2))):
        a = np.asarray(getattr(eq, leaf))
        d = np.zeros_like(a)
        for c in columns:
            d[..., c] = rng.standard_normal(a.shape[:-1]) * (np.abs(a[..., c]) > 0)
        if leaf == "rz":
            d[0] = d[-1] = 0.0
        out[leaf] = zero.replace(**{leaf: jnp.asarray(d * 1e-3 * np.abs(a).max())})
    out["mu"] = zero.replace(mu=jnp.asarray(rng.standard_normal(eq.mu.shape) * (np.abs(np.asarray(eq.mu)) > 0)))
    return out


@lru_cache(maxsize=None)
def _functions(name):
    """(f, jvp of f) for f(eq, n0, wall) = (sum of H times fixed weights, lambda[:3]); one compilation each."""
    res = ref.resolution(name)

    def f(eq, n0, wall):
        op = mist2.assemble(eq, res, n0=n0, wall=wall)
        weights = jnp.cos(0.37 * jnp.arange(op.H.size)).reshape(op.H.shape)
        return jnp.sum(op.H * weights), mist2.generalized_eigh(op.H, op.M)[0][:3]

    return jax.jit(f), jax.jit(lambda x, dx: jax.jvp(f, x, dx)[1])


def _best(jv, fd):
    """Smallest difference between the JVP and the central differences of several steps, relative to the JVP."""
    jv = np.atleast_1d(np.asarray(jv))
    return min(np.abs(np.atleast_1d(np.asarray(d)) - jv).max() for d in fd) / np.abs(jv).max()


@pytest.mark.parametrize("name, wall", CASES)
def test_jvp_against_central_differences(name, wall):
    """Best of the steps 1e-3, 1e-4, 1e-5. Measured over the three cases: the weighted sum of H 4e-12 to 1.2e-9;
    lambda[:3] 1.7e-9 to 4.5e-7, where the truncation error of the differences is what remains."""
    eq = ref.load(name)[0]
    f, jvp = _functions(name)
    n0, wall = jnp.asarray(float(ref.load(name)[1]["n0"])), jnp.asarray(wall)
    zero, one = jax.tree_util.tree_map(jnp.zeros_like, eq), jnp.asarray(1.0)
    tangents = {k: (d, 0.0 * one, 0.0 * one) for k, d in _directions(eq).items()}
    tangents["n0"] = (zero, one, 0.0 * one)
    if eq.free:
        tangents["wall"] = (zero, 0.0 * one, one)
    for key, (d_eq, d_n0, d_wall) in tangents.items():
        if key == "mu" and not np.any(np.asarray(d_eq.mu)):
            continue  # vacuum field: every multiplier is zero and stays zero
        jv = jvp((eq, n0, wall), (d_eq, d_n0, d_wall))
        assert all(np.all(np.isfinite(np.asarray(x))) for x in jv), key
        shifted = lambda s: (jax.tree_util.tree_map(lambda a, b: a + s * b, eq, d_eq), n0 + s * d_n0, wall + s * d_wall)
        fd = []
        for h in (1e-3, 1e-4, 1e-5):
            plus, minus = f(*shifted(h)), f(*shifted(-h))
            fd.append([(np.asarray(a) - np.asarray(b)) / (2 * h) for a, b in zip(plus, minus)])
        assert _best(jv[0], [d[0] for d in fd]) < 1e-8, key
        assert _best(jv[1], [d[1] for d in fd]) < 3e-6, key


@pytest.mark.slow
def test_mode_number_derivative_where_the_eigenvalues_cross_in_pairs():
    """Cylinder in the sector n0 = Nfp / 2 = 50: (m, n) and (-m, -n) share the window and the eigenvalues are double.
    H is differentiable in n0 (weighted sum against central differences: measured 1.5e-9). The lowest ordered
    eigenvalue has a kink: one-sided slopes +-3.935e-3, central difference 5.4e-9. The JVP of the lowest pair
    returned the slopes of the two branches; their sum is the derivative of the sum of the pair (measured -9e-14,
    central differences -5e-12). At n0 = 49 the eigenvalues are simple and the JVP is the central difference."""
    eq = ref.load("cylinder")[0]
    f, jvp = _functions("cylinder")
    zero, one, wall, h = jax.tree_util.tree_map(jnp.zeros_like, eq), jnp.asarray(1.0), jnp.asarray(1.0), 1e-4

    def slopes(n0):
        """JVP, central and left-sided differences of (weighted sum of H, lambda[:3]) with respect to n0."""
        n0 = jnp.asarray(n0)
        jv = [np.asarray(x) for x in jvp((eq, n0, wall), (zero, one, 0.0 * one))]
        plus, here, minus = ([np.asarray(x) for x in f(eq, n0 + s * h, wall)] for s in (1, 0, -1))
        return jv, [(a - b) / (2 * h) for a, b in zip(plus, minus)], (here[1] - minus[1]) / h

    jv, central, left = slopes(50.0)
    assert abs(jv[0] - central[0]) < 1e-7 * abs(jv[0])
    branch = abs(left[0])
    assert branch > 1e-3 and abs(central[1][0]) < 1e-4 * branch
    assert np.all(np.abs(jv[1][:2]) < 1.001 * branch) and abs(jv[1][0] + jv[1][1]) < 1e-6 * branch
    assert abs(central[1][0] + central[1][1]) < 1e-6 * branch
    jv, central, _ = slopes(49.0)
    assert abs(jv[0] - central[0]) < 1e-7 * abs(jv[0])
    assert np.abs(jv[1] - central[1]).max() < 3e-6 * np.abs(jv[1]).max()


@pytest.mark.parametrize("name, wall", CASES)
def test_reverse_equals_forward_and_the_exact_zeros(name, wall):
    """lambda_min: reverse against forward measured 3e-14 to 4.9e-10. The pressure does not enter the operator: its
    gradient is exactly zero. The odd columns (Rbs, Zbc, Btomn, Bzomn) do not enter either: their gradients were
    measured at most 1.4e-13 of the even ones."""
    eq, window = ref.load(name)
    res = ref.resolution(name, wall=wall)
    value, grad = sensitivity.value_and_grad(eq, res)
    leaves = jax.tree_util.tree_leaves(grad)
    assert np.isfinite(float(value)) and all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    assert np.all(np.asarray(grad.pressure) == 0.0)
    g_rz, g_bc = np.asarray(grad.rz), np.asarray(grad.bc)
    assert np.abs(g_rz[..., 1:3]).max() <= 1e-12 * np.abs(g_rz[..., [0, 3]]).max()
    assert np.abs(g_bc[..., 1::2]).max() <= 1e-12 * np.abs(g_bc[..., 0::2]).max()
    primals = (eq, jnp.asarray(float(window["n0"])), jnp.asarray(wall))
    for key, d in _directions(eq).items():
        if key == "mu" and not np.any(np.asarray(d.mu)):
            continue
        reverse = sum(float(jnp.vdot(a, b)) for a, b in zip(leaves, jax.tree_util.tree_leaves(d)))
        forward = float(_functions(name)[1](primals, (d, jnp.asarray(0.0), jnp.asarray(0.0)))[1][0])
        assert abs(reverse - forward) <= 3e-9 * abs(forward), (key, reverse, forward)
    # another sector and another wall position are other numbers for the same compiled function
    other = replace(res, n0=2 * window["n0"], wall=0.5 if eq.free else 1.0)
    lam = ref.spectrum(mist2.assemble(eq, other))
    assert float(sensitivity.value_and_grad(eq, other)[0]) == pytest.approx(lam[0], abs=1e-12 * np.abs(lam).max())
    assert op2._program_key(other) == op2._program_key(res)
    assert sensitivity._programs(op2._program_key(res), 0)[1]._cache_size() == 1


def test_finite_difference_check_of_the_sensitivity_module():
    """The interface of mist.sensitivity on mist2.assemble, on the free-boundary cylinder (9 harmonics). The step
    1e-4 has the truncation error 2.5e-10 and the rounding error of the differences: measured 7.7e-11 on the GPU and
    1.6e-9 on the CPU."""
    regions = [cyl.Region(0.8, 1.0), cyl.Region(-0.6, 1.0, 0.2), cyl.Region(0, 0.95, 0.5)]
    eq = cyl.torus_equilibrium(np.array([0.7, 1.0, 1.6]), regions, ref.R0, ref.NFP, free=True)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32, wall=0.6)
    direction = _directions(eq)["rz"]
    jv, fd = sensitivity.finite_difference_check(eq, res, direction, steps=(1e-2, 1e-3, 1e-4))
    assert np.min(np.abs(fd - jv)) <= 1e-8 * abs(jv), (jv, fd)
    third = float(sensitivity.eigenvalue_fn(res, index=2)(eq))
    assert third == pytest.approx(float(ref.spectrum(mist2.assemble(eq, res))[2]), rel=1e-9)
    # the value and the JVP are compiled once: another mode number and wall position use the same functions
    other = replace(res, n0=51, wall=0.9)
    value, derivative = (float(x) for x in sensitivity.directional_derivative(eq, other, direction))
    assert value == pytest.approx(float(ref.spectrum(mist2.assemble(eq, other))[0]), rel=1e-9) and derivative != jv
    value_fn, _, jvp_fn = sensitivity._programs(op2._program_key(res), 0)
    assert value_fn._cache_size() == 1 and jvp_fn._cache_size() == 1


@pytest.mark.slow
@pytest.mark.parametrize("name", ["ncsx_p1.00", "tokamak"])
def test_eigenvalue_derivative_matches_mist(name):
    """lambda_min and its derivative along one symmetric tangent: MIST with 112 steps and the cut at 1e-3 against
    mist2 with the same conducting core, and against the default Zernike element.

    Measured (value, derivative), relative: same core 5.8e-8, 7.0e-7 (NCSX) and 3.6e-11, 7.1e-11 (tokamak), which is
    the error of MIST (16 times larger with 56 steps: 8.9e-7, 1.1e-5); default 6.0e-7, 3.8e-5 and 3.7e-10, 2.5e-9,
    which is the closure at the axis. MIST keeps the odd columns; its gradient with respect to them vanishes for a
    symmetric equilibrium (measured with 56 steps: 4e-14 to 3.5e-13 of the even ones)."""
    eq, window = ref.load(name)
    res = mx.Resolution(steps=ref.STEPS, cut=1e-3, **window)
    tangent = jax.tree_util.tree_map(lambda *x: sum(x), *_directions(eq).values())
    value, d_mist = (float(x) for x in mist_sensitivity.directional_derivative(eq, res, tangent))
    for setting, tol_value, tol_derivative in (("cut0.001", 5e-7, 5e-6), ("default", 5e-6, 3e-4)):
        v2, d2 = (float(x) for x in sensitivity.directional_derivative(eq, ref.resolution(name, setting), tangent))
        assert abs(v2 - value) < tol_value * abs(value), (setting, v2, value)
        assert abs(d2 - d_mist) < tol_derivative * abs(d_mist), (setting, d2, d_mist)
    grad = mist_sensitivity.value_and_grad(eq, mx.Resolution(steps=56, cut=1e-3, **window))[1]
    g_rz, g_bc = np.asarray(grad.rz), np.asarray(grad.bc)
    assert np.abs(g_rz[..., 1:3]).max() < 3e-12 * np.abs(g_rz[..., [0, 3]]).max()
    assert np.abs(g_bc[..., 1::2]).max() < 3e-12 * np.abs(g_bc[..., 0::2]).max()
