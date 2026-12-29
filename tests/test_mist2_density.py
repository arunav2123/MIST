"""Density of the plasma regions in the kinetic and the E x B mass matrix of mist2 (``Resolution.density``).

M = sum over the plasma regions of rho_v M_v, M_v the matrix of region v at density 1 and rho_v its density relative
to the axis region: 1 ("uniform"), p_v / p_0 of the stepped pressure ("pressure", not below ``density_floor``) or the
numbers given. References that do not pass through the option:

  exact cylinder     modified Bessel functions (``ref.cylinder_kinetic``), region by region with the weights;
  region matrices    M_v from the differences of matrices of given densities: each lives on the two faces of its
                     region, is positive semi-definite, and the matrix of any density is their weighted sum;
  bounds             the negative eigenvalues of a density rho_v <= 1 lie between those of the uniform density and
                     those over the smallest rho_v (min-max principle);
  finite differences of the lowest eigenvalue in the pressure of every region.

Then the dense route against the block route, the E x B matrix, what is left as it was (H, the area matrix, the
uniform density), the errors, the compiled programs and the command line.
"""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

import mist2
from mist2 import blocks, cli, exb, sensitivity
from mist2 import operator as op2
from tests import cylinder as cyl
from tests import mist2_exb_reference as xr
from tests import mist2_reference as ref

herm, rel = ref.herm, ref.rel
NFP = ref.NFP
FREE_RADII = np.array([0.7, 1.0, 1.6])  # two interfaces (the second is the plasma boundary), then the wall
REGIONS = [cyl.Region(*g) for g in ref.REGIONS]
TORUS = dict(m_range=(-3, 4), j_range=(0, 0), grid=32)
PRESSURE = np.array([2.0, 1.2, 0.3])  # of the three regions of the cylinder; the last is the vacuum of a free boundary
WEIGHTS = (1.0, 0.35, 2.5)  # a density that is not monotonic
SMALL = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7, mass_norm="kinetic")  # tokamak


def torus(R0=1e3, free=False, pressure=PRESSURE):
    """The cylinder in a torus of major radius R0 with a pressure of its own in every region (H does not depend on
    it), and its radii."""
    radii = FREE_RADII if free else ref.RADII
    eq = cyl.torus_equilibrium(radii, REGIONS, R0, NFP, free=free)
    p = np.array(pressure, dtype=float)
    if free:
        p[-1] = 0.0
    return eq.replace(pressure=jnp.asarray(p)), radii


def kinetic(n0=500, **kw):
    return mist2.Resolution(n0=n0, **TORUS, mass_norm="kinetic", **kw)


def matrix(eq, res):
    return np.asarray(mist2.assemble(eq, res).M)


def region_matrices(eq, res, mass=matrix):
    """M_v of every plasma region at density 1, from matrices of two densities: M(1 + e_v) - M(1)."""
    P = eq.plasma_regions
    base = mass(eq, replace(res, density=(1.0,) * P))
    return [mass(eq, replace(res, density=tuple(1.0 + (i == v) for i in range(P)))) - base for v in range(P)], base


def tokamak():
    eq = ref.load("tokamak")[0]
    p = np.asarray(eq.pressure, dtype=float)[: eq.plasma_regions]
    return eq, p / p[0]


def test_density_profile():
    """``mist2.density_profile``: ones; p_v / p_0 of the plasma regions (the vacuum region has no entry), which the
    scale of the pressure leaves as it is and which ``density_floor`` bounds from below; the numbers given. The
    profile of the tokamak of the repository falls from 1 to 0.118 and that of NCSX at full pressure reads 1, 0.917,
    0.763, 0.536, 0.256, 0.041."""
    for free in (False, True):
        eq, _ = torus(free=free)
        P = eq.plasma_regions
        assert P == (2 if free else 3)
        res = kinetic()
        np.testing.assert_array_equal(mist2.density_profile(eq, res), np.ones(P))
        rho = np.asarray(mist2.density_profile(eq, replace(res, density="pressure")))
        np.testing.assert_allclose(rho, (PRESSURE / PRESSURE[0])[:P], rtol=1e-15)
        scaled = eq.replace(pressure=37.0 * eq.pressure)
        np.testing.assert_allclose(mist2.density_profile(scaled, replace(res, density="pressure")), rho, rtol=1e-15)
        floored = np.asarray(mist2.density_profile(eq, replace(res, density="pressure", density_floor=0.4)))
        np.testing.assert_allclose(floored, np.maximum(rho, 0.4), rtol=1e-15)
        given = replace(res, density=np.array(WEIGHTS[:P]))  # an array becomes a tuple: the resolution is hashable
        assert given.density == WEIGHTS[:P] and hash(given) == hash(replace(res, density=WEIGHTS[:P]))
        np.testing.assert_array_equal(mist2.density_profile(eq, given), WEIGHTS[:P])
    eq, rho = tokamak()
    assert rho[0] == 1 and np.all(np.diff(rho) < 0) and rho[-1] == pytest.approx(0.118, abs=1e-3)
    eq = ref.load("ncsx_p1.00")[0]
    rho = np.asarray(mist2.density_profile(eq, replace(SMALL, density="pressure")))
    np.testing.assert_allclose(rho, [1, 0.917, 0.763, 0.536, 0.256, 0.041], rtol=0, atol=6e-4)


def test_density_of_the_axis_region_is_the_constant_one():
    """``mist2.density_profile`` with "pressure": tokamak of the repository, its pressure times 200 factors between
    0.5 and 2. The axis region is the reference, its density is 1 whatever the pressure: the derivative with respect
    to the pressure of every region is exactly zero, where p_0 / p_0 leaves the rounding remainder of
    1 / p_0 - p_0 / p_0^2 (2^-61 in the gradient of an eigenvalue). The other regions keep p_v / p_0 bit for bit and
    its derivatives 1 / p_0 and -p_v / p_0^2 (1e-14). With density_floor = 1 the floor holds every region and the
    whole Jacobian is exactly zero."""
    eq, _ = tokamak()
    P = eq.plasma_regions
    p = np.asarray(eq.pressure, dtype=float)
    q = np.random.default_rng(0).uniform(0.5, 2.0, 200)[:, None] * p
    profile = lambda res: lambda pressure: mist2.density_profile(eq.replace(pressure=pressure), res)
    res = replace(SMALL, density="pressure")
    rho = np.asarray(jax.vmap(profile(res))(jnp.asarray(q)))
    assert np.array_equal(rho, q[:, :P] / q[:, :1]) and np.all(rho[:, 0] == 1.0)
    J = np.asarray(jax.vmap(jax.jacobian(profile(res)))(jnp.asarray(q)))  # (factors, plasma regions, regions)
    assert J.shape == (200, P, len(p))
    assert np.all(J[:, 0] == 0.0), np.abs(J[:, 0]).max()
    exact, v = np.zeros_like(J), np.arange(1, P)
    exact[:, v, v] = 1 / q[:, :1]
    exact[:, v, 0] = -q[:, 1:P] / q[:, :1] ** 2
    np.testing.assert_allclose(J, exact, rtol=1e-14, atol=0)
    floored = jax.vmap(jax.jacobian(profile(replace(res, density_floor=1.0))))(jnp.asarray(q))
    assert np.all(np.asarray(floored) == 0.0), np.abs(np.asarray(floored)).max()


@pytest.mark.parametrize("free", [False, True])
def test_weighted_matrix_tends_to_the_exact_cylinder(free):
    """Reference: the closed form. Two interfaces in a torus of major radius 1e3 and 1e4, m = -3 to 4, k = 0.5: every
    (m, k) block of M / R0 with the densities 1, 0.35, 2.5 (fixed boundary; 1, 0.35 and a vacuum region with the free
    one) and with the density of the pressure 2, 1.2, 0.3 against the sum over the regions of the density times the
    exact matrix of the region. The difference is the toroidicity, proportional to R0^-2. Measured, fixed and free
    boundary: given 1.5e-6, 1.5e-8 and 1.9e-6, 1.9e-8; pressure 1.9e-6, 1.9e-8 and 2.0e-6, 2.0e-8.

    Control: the exact matrix of the uniform density is 0.35 to 1.8 away from these in its worst harmonic."""
    error = {}
    for R0 in (1e3, 1e4):
        eq, radii = torus(R0, free)
        P, N = eq.plasma_regions, len(radii) - 1
        for name, density in (("given", WEIGHTS[:P]), ("pressure", "pressure")):
            res = kinetic(n0=round(0.5 * R0), density=density)
            rho = np.asarray(mist2.density_profile(eq, res))
            op = mist2.assemble(eq, res)
            L = len(op.mn)
            M = np.asarray(op.M).reshape(N, L, N, L) / R0
            worst = control = 0.0
            for l, (m, n) in enumerate(op.mn):
                parts = [ref.cylinder_kinetic_matrix(int(m), n / R0, radii, v) for v in range(P + 1)]
                exact = sum(rho[v] * (parts[v + 1] - parts[v]) for v in range(P))
                worst = max(worst, float(np.abs(M[:, l, :, l] - exact).max() / np.abs(exact).max()))
                control = max(control, float(np.abs(parts[-1] - exact).max() / np.abs(exact).max()))
            error[name, R0] = worst
            assert control > 0.2, control
    for name in ("given", "pressure"):
        assert error[name, 1e3] < 5e-6 and 80 < error[name, 1e3] / error[name, 1e4] < 125, error


@pytest.mark.parametrize("free", [False, True])
def test_matrix_is_the_weighted_sum_of_the_region_matrices(free):
    """Identity. The cylinder in a torus (R0 = 1e3, k = 0.5). M_v = M(1 + e_v) - M(1): symmetric, positive
    semi-definite (lowest eigenvalue above -1e-12 of the largest; measured: none negative), exactly zero outside the
    faces of region v, and they sum to the matrix of the uniform density (1e-13; measured 2.6e-16). The matrix of the
    density of the pressure, of the same numbers given and of a floor is sum rho_v M_v (1e-13; measured 2.3e-16),
    the first two equal to rounding (1e-14: two compiled programs). H, H_bend, H_curv and the fold are those of the
    uniform density to rounding, and density = "uniform" is the matrix of ones given."""
    eq, radii = torus(free=free)
    P, N = eq.plasma_regions, len(radii) - 1
    res = kinetic()
    parts, ones = region_matrices(eq, res)
    uniform = mist2.assemble(eq, res)
    scale = np.abs(ones).max()
    L = ones.shape[0] // N
    assert rel(uniform.M, ones) < 1e-14  # another compiled program
    np.testing.assert_allclose(sum(parts), ones, rtol=0, atol=1e-13 * scale)
    for v, part in enumerate(parts):
        np.testing.assert_allclose(part, part.T, rtol=0, atol=1e-13 * scale)
        assert np.linalg.eigvalsh(herm(part))[0] > -1e-12 * scale and np.abs(part).max() > 1e-3 * scale
        faces = np.zeros((N, N), dtype=bool)
        own = [f for f in (v - 1, v) if 0 <= f < N]
        faces[np.ix_(own, own)] = True
        assert not np.any(part.reshape(N, L, N, L).transpose(0, 2, 1, 3)[~faces])
    rho = (PRESSURE / PRESSURE[0])[:P]
    by_pressure = mist2.assemble(eq, replace(res, density="pressure"))
    np.testing.assert_allclose(by_pressure.M, sum(r * part for r, part in zip(rho, parts)), rtol=0, atol=1e-13 * scale)
    assert rel(by_pressure.M, matrix(eq, replace(res, density=tuple(rho)))) < 1e-14
    floored = matrix(eq, replace(res, density="pressure", density_floor=0.7))
    np.testing.assert_allclose(floored, sum(max(r, 0.7) * part for r, part in zip(rho, parts)), rtol=0,
                               atol=1e-13 * scale)
    assert rel(floored, np.asarray(by_pressure.M)) > 1e-2
    for name in ("H", "H_bend", "H_curv", "fold"):
        assert rel(getattr(by_pressure, name), getattr(uniform, name)) < 1e-14, name
    assert np.array_equal(by_pressure.mn, uniform.mn)


def test_eigenvalues_scale_and_stay_within_the_bounds_of_the_density():
    """Free-boundary tokamak of the repository, |m| <= 4, wall at 0.7, kinetic matrix: one negative eigenvalue.
    A density c in every region divides every eigenvalue by c (1e-12; measured 1.2e-14 with c = 0.37), so that
    gamma tau_A falls as c^-1/2. With the density of the pressure, 1 down to 0.118, the number of negative
    eigenvalues is that of the uniform density and of the area matrix (Sylvester), and every eigenvalue lies between
    the one of the uniform density and that over the smallest density, on its side of zero (min-max principle).
    Measured: gamma tau_A = 0.03928 with the uniform density and 0.03961 with that of the pressure, a factor 1.0085
    where the bound is 2.91, because the mode lives on the innermost interfaces, where the density is near 1; it is
    the same mode (overlap 0.999997 with the uniform one in the uniform matrix). The stable eigenvalues rise by
    factors 1.07 to 6.0 (bound 8.47)."""
    eq, rho = tokamak()
    tau = mist2.alfven_time(eq)
    uniform = mist2.assemble(eq, SMALL)
    H, M = np.asarray(uniform.H), np.asarray(uniform.M)
    w, V = eigh(H, M)
    c = 0.37
    scaled = eigh(H, matrix(eq, replace(SMALL, density=(c,) * eq.plasma_regions)), eigvals_only=True)
    np.testing.assert_allclose(scaled, w / c, rtol=0, atol=1e-12 * np.abs(w).max() / c)
    Mp = matrix(eq, replace(SMALL, density="pressure"))
    wp, Vp = eigh(H, Mp)
    area = ref.spectrum(mist2.assemble(eq, replace(SMALL, mass_norm="area")))
    assert np.sum(wp < 0) == np.sum(w < 0) == np.sum(area < 0) == 1
    slack = 1e-10 * np.abs(w).max()
    lo, hi = np.minimum(w, w / rho.min()), np.maximum(w, w / rho.min())
    assert np.all(wp >= lo - slack) and np.all(wp <= hi + slack)
    growth = np.sqrt(-np.array([w[0], wp[0]])) * tau
    assert growth[0] == pytest.approx(0.03928, abs=2e-5) and growth[1] == pytest.approx(0.03961, abs=2e-5), growth
    assert 1.0 < growth[1] / growth[0] < rho.min() ** -0.5
    overlap = abs(V[:, 0] @ M @ Vp[:, 0]) / np.sqrt(Vp[:, 0] @ M @ Vp[:, 0])
    assert overlap > 0.95, overlap


@pytest.mark.parametrize("free", [False, True])
@pytest.mark.parametrize("density", ["pressure", "given"])
def test_block_route_equals_the_dense_one(free, density):
    """``mist2.blocks.assemble`` with a density against ``mist2.assemble``: H and M to 1e-13 of the largest entry
    (measured at most 3.2e-16), and the four lowest eigenvalues of the pencil by blocks against scipy.linalg.eigh
    (1e-11 of the largest of them; measured at most 2.7e-15). Its H is the one of the uniform density bit for bit.

    Control: the block matrix of the uniform density is 0.37 to 1.2 away."""
    eq, _ = torus(free=free)
    res = kinetic(density="pressure" if density == "pressure" else WEIGHTS[: eq.plasma_regions])
    reference = mist2.assemble(eq, res)
    op = blocks.assemble(eq, res)
    full = blocks.dense(op)
    assert rel(full.H, reference.H) < 1e-13 and rel(full.M, reference.M) < 1e-13
    plain = blocks.assemble(eq, replace(res, density="uniform"))
    for name in ("diag", "upper", "lower", "curv", "fold"):
        np.testing.assert_array_equal(getattr(op, name), getattr(plain, name))
    assert rel(blocks.dense(plain).M, reference.M) > 0.3
    w = ref.spectrum(reference)
    low = blocks.lowest(op, k=4)
    np.testing.assert_allclose(low.values, w[:4], rtol=0, atol=1e-11 * np.abs(w[:4]).max())
    assert blocks.count_below(op, 0.0) == int(np.sum(w < 0))


def test_block_route_on_the_tokamak():
    """Tokamak, |m| <= 4, wall at 0.7, density of the pressure: the block operator against the dense one (1e-13;
    measured 3.2e-16 for H and 4.1e-16 for M) and its two lowest eigenvalues against scipy (1e-11; measured 5.0e-17)."""
    eq, _ = tokamak()
    res = replace(SMALL, density="pressure")
    reference = mist2.assemble(eq, res)
    op = blocks.assemble(eq, res)
    full = blocks.dense(op)
    assert rel(full.H, reference.H) < 1e-13 and rel(full.M, reference.M) < 1e-13
    w = ref.spectrum(reference)
    np.testing.assert_allclose(blocks.lowest(op, k=2).values, w[:2], rtol=0, atol=1e-11 * np.abs(w).max())


def test_exb_matrix_takes_the_density():
    """The E x B matrix of the cylinder in a torus (analytic interior field) and of the tokamak (field of the file):
    the matrix of a density is the weighted sum of the region matrices M(1 + e_v) - M(1) (1e-12; measured 1.0e-16
    and 7.3e-17), each of them zero outside the faces of its region and positive semi-definite, "pressure" is the
    same numbers given bit for bit (the matrix is weighted in NumPy), and ``mist2.assemble`` returns that matrix
    with the H of the kinetic operator (1e-14; measured 1.8e-17). Tokamak, |m| <= 4, wall at 0.7: gamma tau_A of
    the unstable mode 0.03924 with the uniform density and 0.03958 with that of the pressure."""
    eq, window = ref.load("cylinder")
    eq = eq.replace(pressure=jnp.asarray(PRESSURE))
    field = xr.CylinderField(ref.RADII, REGIONS, ref.R0, False)
    res = mist2.Resolution(**window, exb_pad=(2, 1), mass_norm="exb")
    cases = [(eq, res, field, (PRESSURE / PRESSURE[0]))]
    tok, rho = tokamak()
    cases.append((tok, replace(SMALL, mass_norm="exb"), None, rho))
    for e, r, f, rho in cases:
        N = e.regions - 1
        mass = lambda eq_, res_: exb.mass_matrix(eq_, res_, f).M
        parts, ones = region_matrices(e, r, mass)
        scale = np.abs(ones).max()
        L = ones.shape[0] // N
        assert np.array_equal(mass(e, r), ones)
        for v, part in enumerate(parts):
            faces = np.zeros((N, N), dtype=bool)
            own = [k for k in (v - 1, v) if 0 <= k < N]
            faces[np.ix_(own, own)] = True
            assert np.abs(part.reshape(N, L, N, L).transpose(0, 2, 1, 3)[~faces]).max(initial=0.0) <= 1e-13 * scale
            assert np.linalg.eigvalsh(herm(part))[0] > -1e-11 * scale
        by_pressure = mass(e, replace(r, density="pressure"))
        np.testing.assert_allclose(by_pressure, sum(x * part for x, part in zip(rho, parts)), rtol=0,
                                   atol=1e-12 * scale)
        assert np.array_equal(by_pressure, mass(e, replace(r, density=tuple(float(x) for x in rho))))
        assert rel(by_pressure, ones) > 1e-2
    op, plain = mist2.assemble(tok, replace(SMALL, mass_norm="exb", density="pressure")), mist2.assemble(tok, SMALL)
    assert np.array_equal(np.asarray(op.M), by_pressure) and rel(op.H, plain.H) < 1e-14
    tau = mist2.alfven_time(tok)
    growth = [np.sqrt(-eigh(np.asarray(op.H), M, eigvals_only=True)[0]) * tau for M in (ones, by_pressure)]
    assert growth[0] == pytest.approx(0.03924, abs=2e-5) and growth[1] == pytest.approx(0.03958, abs=2e-5), growth


def test_derivative_with_respect_to_the_pressure():
    """Tokamak, |m| <= 4, wall at 0.7, kinetic matrix with the density of the pressure, lowest eigenvalue.
    ``sensitivity.value_and_grad``: the gradient with respect to the pressure of every plasma region against central
    differences of scipy.linalg.eigh on ``mist2.assemble`` (relative step 1e-4: 1e-6 of the largest entry; measured
    1.1e-7); the entry of the vacuum region is exactly zero; sum p_v d lambda / d p_v = 0, the scale of the pressure
    drops out (1e-10 of sum |p_v d lambda / d p_v|; measured 5.0e-17). The derivative along a tangent of the pressure
    by forward mode is the gradient contracted with it (1e-9; measured 1.1e-12). With the uniform density, with the
    area matrix and where the floor holds every region, the gradient with respect to the pressure is exactly zero."""
    eq, _ = tokamak()
    P = eq.plasma_regions
    res = replace(SMALL, density="pressure")
    value, grad = sensitivity.value_and_grad(eq, res)
    g, p = np.asarray(grad.pressure), np.asarray(eq.pressure, dtype=float)
    lowest = lambda e: ref.spectrum(mist2.assemble(e, res))[0]
    assert float(value) == pytest.approx(lowest(eq), rel=1e-9)
    assert np.all(g[P:] == 0.0) and np.all(g[1:P] != 0.0)
    assert abs(g @ p) <= 1e-10 * np.abs(g * p).sum()
    fd = np.zeros(P)
    for v in range(P):
        h = 1e-4 * p[v]
        up, down = (eq.replace(pressure=jnp.asarray(p + s * h * (np.arange(len(p)) == v))) for s in (1, -1))
        fd[v] = (lowest(up) - lowest(down)) / (2 * h)
    np.testing.assert_allclose(g[:P], fd, rtol=0, atol=1e-6 * np.abs(fd).max())
    zero = jax.tree_util.tree_map(jnp.zeros_like, eq)
    direction = np.zeros_like(p)
    direction[:P] = np.random.default_rng(0).standard_normal(P) * p[:P]
    forward = float(sensitivity.directional_derivative(eq, res, zero.replace(pressure=jnp.asarray(direction)))[1])
    assert forward == pytest.approx(float(g @ direction), rel=1e-9)
    for other in (SMALL, replace(res, mass_norm="area"), replace(res, density_floor=1.0)):
        assert np.all(np.asarray(sensitivity.value_and_grad(eq, other)[1].pressure) == 0.0)


def test_area_matrix_and_the_compiled_programs():
    """The area matrix has no density: its operator with any density is the one without, bit for bit, from the same
    compiled program (the key of the program drops the density). The kinetic matrix keeps it in the key: "uniform"
    and "pressure" are two programs, and another pressure is a number of the second (no compilation)."""
    eq, _ = torus()
    area = replace(kinetic(), mass_norm="area")
    first = mist2.assemble(eq, area)
    programs = op2._assemble_jit._cache_size()
    for density in ("pressure", WEIGHTS):
        other = replace(area, density=density, density_floor=0.3)
        assert op2._program_key(other) == op2._program_key(area)
        op = mist2.assemble(eq, other)
        assert np.array_equal(np.asarray(op.H), np.asarray(first.H))
        assert np.array_equal(np.asarray(op.M), np.asarray(first.M))
    assert op2._assemble_jit._cache_size() == programs
    res = kinetic(density="pressure")
    assert op2._program_key(res) != op2._program_key(kinetic())
    assert op2._program_key(replace(res, n0=7, wall=1.0)) == op2._program_key(res)
    mist2.assemble(eq, res)
    programs = op2._assemble_jit._cache_size()
    M = matrix(eq.replace(pressure=jnp.asarray([1.0, 0.2, 0.9])), res)
    assert op2._assemble_jit._cache_size() == programs
    assert rel(M, matrix(eq, replace(res, density=(1.0, 0.2, 0.9)))) < 1e-14


def test_densities_that_are_refused():
    """``Resolution.check``: an unknown name, a wrong number of densities, one that is not positive, a floor outside
    [0, 1]; with "pressure" and a kinetic or the E x B matrix, an equilibrium without pressure in the axis region, a
    negative pressure, and a plasma region without pressure unless a floor gives it a mass. The area matrix takes no
    density and does not look at the pressure."""
    eq, _ = torus()
    free, _ = torus(free=True)
    res = kinetic()
    for bad, text in ((dict(density="isothermal"), "uniform"), (dict(density=(1.0, 0.5)), "each of the 3"),
                      (dict(density=(1.0, 0.5, 0.2, 0.1)), "each of the 3"),
                      (dict(density=(1.0, 0.0, 0.5)), "positive"),
                      (dict(density=(1.0, -0.2, 0.5)), "positive"), (dict(density=(1.0, np.nan, 0.5)), "positive"),
                      (dict(density_floor=-0.1), "density_floor"), (dict(density_floor=1.5), "density_floor")):
        with pytest.raises(ValueError, match=text):
            mist2.assemble(eq, replace(res, **bad))
    with pytest.raises(ValueError, match="each of the 2"):  # the vacuum region has no density
        mist2.assemble(free, replace(res, density=WEIGHTS))
    by_pressure = replace(res, density="pressure")
    for p, text in (([0.0, 1.0, 0.5], "axis region"), ([1.0, -0.1, 0.5], "none negative"),
                    ([1.0, 0.0, 0.5], "region 1 has no pressure")):
        broken = eq.replace(pressure=jnp.asarray(p))
        for mass_norm in ("kinetic", "exb"):
            with pytest.raises(ValueError, match=text):
                op2.check(broken, replace(by_pressure, mass_norm=mass_norm))
        with pytest.raises(ValueError, match=text):
            blocks.assemble(broken, by_pressure)
        op2.check(broken, replace(by_pressure, mass_norm="area"))
    empty = eq.replace(pressure=jnp.asarray([1.0, 0.0, 0.5]))
    M = matrix(empty, replace(by_pressure, density_floor=0.05))
    assert rel(M, matrix(eq, replace(res, density=(1.0, 0.05, 0.5)))) < 1e-14
    assert np.linalg.eigvalsh(M)[0] > 0


def test_command_line(tmp_path, capsys):
    """``mist2 spectrum --mass-norm kinetic --density pressure`` on the tokamak (|m| <= 4, wall at 0.7), dense and
    by blocks: the eigenvalues of scipy.linalg.eigh on ``mist2.assemble`` with that density (1e-12 of the largest),
    and the file holds ``density``, the profile, beside ``mass_norm`` and ``tau_A``.
    ``--density-floor`` reaches the resolution. ``mist2 grad`` adds ``d_pressure``, the gradient of
    ``sensitivity.value_and_grad``. Without the option the files have neither key."""
    eq, rho = tokamak()
    path = str(ref.ROOT / ref.CASES["tokamak"]["path"])
    window = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7",
              "--mass-norm", "kinetic"]
    res = replace(SMALL, density="pressure")
    w = ref.spectrum(mist2.assemble(eq, res))
    out = tmp_path / "out.npz"
    for branch in ([], ["--blocks", "--modes", "4"]):
        cli.main(["spectrum", path, str(out), *window, "--density", "pressure", *branch])
        data = np.load(out)
        np.testing.assert_allclose(data["density"], rho, rtol=1e-15)
        assert str(data["mass_norm"]) == "kinetic" and float(data["tau_A"]) == mist2.alfven_time(eq)
        k = len(data["ritz"])
        np.testing.assert_allclose(data["ritz"], w[:k], rtol=0, atol=1e-12 * np.abs(w).max())
        cli.main(["spectrum", path, str(out), *window, *branch])
        assert "density" not in np.load(out).files
    cli.main(["spectrum", path, str(out), *window, "--density", "pressure", "--density-floor", "0.5"])
    data = np.load(out)
    np.testing.assert_allclose(data["density"], np.maximum(rho, 0.5), rtol=1e-15)
    floored = ref.spectrum(mist2.assemble(eq, replace(res, density_floor=0.5)))
    np.testing.assert_allclose(data["ritz"], floored[: len(data["ritz"])], rtol=0, atol=1e-12 * np.abs(w).max())
    cli.main(["grad", path, str(out), *window, "--density", "pressure"])
    data = np.load(out)
    value, grad = sensitivity.value_and_grad(eq, res)
    assert float(data["value"]) == pytest.approx(float(value), rel=1e-12)
    np.testing.assert_allclose(data["d_pressure"], np.asarray(grad.pressure), rtol=1e-9, atol=0)
    np.testing.assert_allclose(data["density"], rho, rtol=1e-15)
    cli.main(["grad", path, str(out), *window])
    assert not {"density", "d_pressure"} & set(np.load(out).files)
    capsys.readouterr()
