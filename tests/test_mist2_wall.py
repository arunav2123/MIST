"""Thin resistive wall of mist2 (mist2.wall): against the exact cylinder, against MIST, and its own identities.

Exact. ``resistive_wall_rate`` of tests/cylinder.py (Ohm's and Faraday's law on the wall, not the energy pairing
of the code) for the free-boundary cylinder of tests/test_cylinder.py in a torus of aspect ratio 1e4. The toroidal
correction to the rate of the growing mode is proportional to R0^-2: 1.1e-3 at R0 = 100, 1.1e-7 at R0 = 1e4.

MIST. ``mist.wall.resistive_wall`` and ``mist.operator.wall_blocks`` with the axis cut at 1e-4, against (E, p) =
(4, 10) with MIST's conducting core of radius 1e-4 on 8 elements (``CORE``). The collocation of MIST is of fourth
order in 1 / steps. The tokamak is unstable with the wall perfectly conducting (``valid`` is False): its rates
are compared as eigenvalues of the same matrix problem.

Identities. In the extended matrix K on (eta, alpha_w), alpha_w = 0 gives the Hessian with the conductor at
s = wall; with alpha_w eliminated K is the Hessian with the conductor at s = outer on the elements of [0, wall]
and [wall, outer]; the number of growing wall modes is the difference of the numbers of negative eigenvalues.
The field of a wall mode (``mist2.fields.mode_fields`` with wall_flux) carries the flux P_w on both sides of the
wall and the jump of its tangential components is the wall current, [[b_theta]] = i m kappa and [[b_zeta]] =
i n kappa, with gamma P_w = sJ Lap kappa.
"""
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
import mist2
from mist import geometry as geo
from mist import operator as mop
from mist.fields import mode_fields as mist_fields
from mist.io import from_arrays
from mist.wall import resistive_wall as mist_wall
from mist2 import blocks
from mist2 import wall as w2
from mist2.fields import field_resolution, mode_fields
from mist2.wall import conducting_wall_spectrum, resistive_wall, wall_blocks
from tests import cylinder as cyl
from tests import mist2_reference as ref
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0

CORE = dict(order=10, elements=4, axis="cut", axis_radius=1e-4, axis_elements=8)  # MIST's closure at the axis
on_elements = partial(mode_fields, refine=False)  # the region problems on the elements of the resolution itself
PAIRS = ((0.5, 1.0), (0.3, 1.0), (0.5, 0.8), (0.2, 0.6), (0.8, 1.0))  # (wall, outer)
top = lambda a, b: float(np.abs(a - b).max() / np.abs(b).max())
negative = lambda a: int(np.sum(np.asarray(a) < 0))


def torus(R0, mirror=False):
    """The free-boundary cylinder of tests/test_cylinder.py in a torus of major radius R0, and its window with
    k = n / R0 = 1/2 and -1/2 +- 1."""
    nfp = int(R0)
    eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, nfp, mirror, free=True)
    return eq, dict(n0=nfp // 2, m_range=(2, 4), j_range=(-1, 1), grid=32)


def exact_rates(mn, R0, mirror, wall):
    """Exact gamma mu0 sigma d of the harmonics mn of the cylinder, largest first."""
    r_w = FREE_RADII[1] + wall * (FREE_RADII[2] - FREE_RADII[1])
    k = (1.0 if mirror else -1.0) / R0
    return np.sort([cyl.resistive_wall_rate(int(m), k * n, FREE_RADII, FREE_REGIONS, r_w) for m, n in mn])[::-1]


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("wall", [0.5, 0.2])
def test_resistive_wall_matches_exact_cylinder(mirror, wall):
    """Aspect ratio 1e4, default (E, p) = (2, 6), MIST with 16 steps beside it. The harmonic m = 2, k = -1/2 is
    unstable with the wall removed and stable with it conducting: the one growing wall mode of the window.
    Measured against the exact rates: growing mode 1.1e-7 (MIST 1.5e-6, the error of 16 steps), all rates 6.6e-7
    of the largest; MIST from mist2 3.8e-7."""
    R0 = 1e4
    eq, window = torus(R0, mirror)
    res = mist2.Resolution(**window, wall=wall)
    rw = resistive_wall(eq, res)
    exact = exact_rates(rw.mn, R0, mirror, wall)
    assert rw.valid and rw.unstable == 1 and exact[0] > 0 > exact[1], (rw.rates, exact)
    assert abs(rw.rates[0] - exact[0]) < 1e-6 * exact[0], (rw.rates[0], exact[0])
    assert top(rw.rates, exact) < 5e-6, (rw.rates, exact)
    rm = mist_wall(eq, mx.Resolution(**window, steps=16, cut=1e-4, wall=wall))
    assert rm.unstable == 1 and abs(rm.rates[0] - exact[0]) < 1e-5 * exact[0], (rm.rates[0], exact[0])
    assert top(rm.rates, rw.rates) < 3e-6, (rm.rates, rw.rates)
    # the result in the layout of MIST: flux P_w = -i n alpha_w with alpha_w real, eta real, K symmetric
    assert rw.skew == 0.0 and not rw.flux.real.any() and rw.eta.dtype == float
    assert rw.flux.shape == (len(rw.mn),) * 2 and rw.eta.shape == (2 * len(rw.mn), len(rw.mn))
    l = int(np.argmax(np.abs(rw.flux[:, 0])))
    assert tuple(int(v) for v in rw.mn[l]) == (2, -5000 if mirror else 5000), rw.mn[l]
    # alpha_w = 0 is the conductor at ``wall`` (the same program); eliminated, the conductor at s = 1 on the
    # elements of [0, wall] and [wall, 1] against E elements on [0, 1]: measured 4.8e-12 of the largest
    scale = np.abs(rw.ideal_wall).max()
    np.testing.assert_allclose(rw.ideal_wall, conducting_wall_spectrum(eq, res, wall), rtol=0, atol=1e-14 * scale)
    np.testing.assert_allclose(rw.no_wall, conducting_wall_spectrum(eq, res, 1.0), rtol=0, atol=2e-11 * scale)
    assert negative(rw.no_wall) - negative(rw.ideal_wall) == rw.unstable


@pytest.mark.slow
def test_wall_rate_error_on_the_cylinder_is_the_toroidal_correction():
    """Growing rate against the exact one at aspect ratios 100, 1000 and 1e4: 1.1e-3, 1.1e-5, 1.1e-7, a factor
    100 per decade (measured 100.19 and 100.002), so the wall equation of the elements holds no error of its own
    at 1e-7. (E, p) = (4, 10) changes the rates by 1.0e-13."""
    for wall in (0.5, 0.2):
        err = []
        for R0 in (100.0, 1000.0, 1e4):
            eq, window = torus(R0)
            rw = resistive_wall(eq, mist2.Resolution(**window, wall=wall))
            exact = exact_rates(rw.mn, R0, False, wall)
            err.append(abs(rw.rates[0] - exact[0]) / exact[0])
        assert abs(err[0] / err[1] / 100 - 1) < 0.015 and abs(err[1] / err[2] / 100 - 1) < 2e-4, err
        fine = resistive_wall(eq, mist2.Resolution(**window, wall=wall, order=10, elements=4))
        assert top(rw.rates, fine.rates) < 1e-12, top(rw.rates, fine.rates)


def against_mist(name, wall, outer, steps, setting=CORE):
    """Differences of MIST with ``steps`` radial steps from mist2 (``setting``): rates, ideal_wall and no_wall
    relative to their largest value; the wall blocks in the variables of MIST (H_bw = i K_bw N^-1, H_ww = N^-1
    K_ww N^-1) and the stiffness in the Frobenius norm; the numbers of growing modes (MIST, mist2)."""
    eq, window = ref.load(name)
    res = mist2.Resolution(**window, **setting, wall=wall)
    rw, wb = resistive_wall(eq, res, outer), wall_blocks(eq, res, outer)
    mres = mx.Resolution(**window, steps=steps, cut=1e-4, wall=wall)
    rm, wm = mist_wall(eq, mres, outer), mop.wall_blocks(eq, mres, outer)
    n = rw.mn[:, 1].astype(float)
    return dict(rates=top(rm.rates, rw.rates), ideal=top(rm.ideal_wall, rw.ideal_wall),
                no_wall=top(rm.no_wall, rw.no_wall),
                H_bw=ref.rel((np.asarray(wm.H_bw) + np.asarray(wm.H_wb).conj().T) / 2, 1j * np.asarray(wb.K_bw) / n),
                H_ww=ref.rel(ref.herm(np.asarray(wm.H_ww)), np.asarray(wb.K_ww) / np.outer(n, n)),
                stiffness=ref.rel(np.asarray(wm.stiffness), np.asarray(wb.stiffness)),
                unstable=(rm.unstable, rw.unstable))


def test_resistive_wall_matches_mist_on_the_tokamak():
    """(wall, outer) = (0.2, 0.6), one growing mode, and (0.5, 1), none; MIST with 14 and 28 steps. Measured at 28
    steps: rates 2.1e-9, ideal_wall 1.8e-7, no_wall 2.0e-7, H_bw 3.5e-10, H_ww 3.4e-11, each the error of MIST
    (rates and blocks 16 times less than at 14 steps); stiffness 2.3e-16."""
    for wall, outer, growing in ((0.2, 0.6, 1), (0.5, 1.0, 0)):
        d14, d28 = (against_mist("tokamak", wall, outer, steps) for steps in (14, 28))
        assert d14["unstable"] == d28["unstable"] == (growing, growing)
        assert d28["rates"] < 1e-8 and d28["ideal"] < 1e-6 and d28["no_wall"] < 1e-6, d28
        assert d28["H_bw"] < 2e-9 and d28["H_ww"] < 2e-10 and d28["stiffness"] < 1e-15, d28
        for key in ("rates", "H_bw", "H_ww"):
            assert abs(np.log2(d14[key] / d28[key]) - 4) < 0.5, (key, d14[key], d28[key])


# Differences at 112 steps, largest over ``PAIRS``: rates, ideal_wall, no_wall, H_bw, H_ww
AT_112 = {"tokamak": [1.4e-11, 1.2e-9, 1.2e-9, 7.0e-12, 4.5e-13],
          "w7x_vacuum": [1.1e-10, 7.6e-10, 7.9e-10, 1.3e-12, 2.0e-13]}


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tokamak", "w7x_vacuum"])
def test_resistive_wall_matches_mist(name):
    """Every (wall, outer) of ``PAIRS``, MIST with 14 to 112 steps: the same number of growing modes (one on the
    tokamak with (0.2, 0.6), none elsewhere), the rates fall by 2^4 per doubling from 14 to 56 steps (measured
    order 3.77 to 4.01) and every difference ends at ``AT_112``. The rates of the default (E, p) = (2, 6) with
    the Zernike element against MIST with 112 steps: 2.2e-11 (tokamak), 8.7e-8 (W7-X)."""
    for wall, outer in PAIRS:
        d = {steps: against_mist(name, wall, outer, steps) for steps in (14, 28, 56, 112)}
        growing = int(name == "tokamak" and (wall, outer) == (0.2, 0.6))
        assert all(x["unstable"] == (growing, growing) for x in d.values()), (wall, outer)
        for coarse, fine in ((14, 28), (28, 56)):
            assert abs(np.log2(d[coarse]["rates"] / d[fine]["rates"]) - 4) < 0.5, (wall, outer, coarse)
        last = [d[112][key] for key in ("rates", "ideal", "no_wall", "H_bw", "H_ww")]
        assert (np.array(last) < 5 * np.array(AT_112[name])).all(), (wall, outer, last)
        assert d[112]["stiffness"] < 2e-15, d[112]["stiffness"]
        default = against_mist(name, wall, outer, 112, {})["rates"]
        assert default < 5 * (2.2e-11 if name == "tokamak" else 8.7e-8), (wall, outer, default)


def identities(eq, res, outer):
    """Relative residuals of the extended matrix K = [[H, B], [B', K_ww]] and of the wall modes.

    ideal, no_wall: the two spectra of ``resistive_wall`` against the conductor at ``wall`` and at ``outer``
    (``conducting_wall_spectrum``). balance, equation: H eta + B alpha_w = 0 and gamma alpha_w =
    -N^-1 Lap N^-1 (K_ww alpha_w + B' eta) for every mode, alpha_w = i N^-1 P_w. counts: negative eigenvalues of K,
    of the ideal-wall and of the no-wall spectrum, and the number of growing modes.
    """
    rw, wb, op = resistive_wall(eq, res, outer), wall_blocks(eq, res, outer), mist2.assemble(eq, res)
    H, Kww, Lap = np.asarray(op.H), np.asarray(wb.K_ww), np.asarray(wb.stiffness)
    L = len(op.mn)
    n = op.mn[:, 1].astype(float)
    B = np.zeros((H.shape[0], L))
    B[-L:] = np.asarray(wb.K_bw)
    K = np.block([[H, B], [B.T, Kww]])
    alpha = (1j * rw.flux / n[:, None]).real
    drive = (Lap / np.outer(n, n)) @ (Kww @ alpha + B.T @ rw.eta)
    scale = np.abs(rw.ideal_wall).max()
    assert float(wb.fold) > 0 and float(wb.defect) < 1e-14 and np.linalg.eigvalsh(Lap)[0] > 0
    return dict(ideal=np.abs(rw.ideal_wall - conducting_wall_spectrum(eq, res, res.wall)).max() / scale,
                no_wall=np.abs(rw.no_wall - conducting_wall_spectrum(eq, res, outer)).max() / scale,
                balance=np.abs(H @ rw.eta + B @ alpha).max() / np.abs(B @ alpha).max(),
                equation=np.abs(alpha * rw.rates + drive).max() / np.abs(alpha * rw.rates).max(),
                counts=(negative(np.linalg.eigvalsh(K)), negative(rw.ideal_wall), negative(rw.no_wall), rw.unstable))


def check_identities(got, no_wall):
    """Measured on the tokamak and W7-X for every (wall, outer) of ``PAIRS``: the ideal-wall spectrum identical
    (0: the same program), balance 2.3e-14 and wall equation 9.3e-15 of the modes. K_ww is positive, so K has the
    negative eigenvalues of the no-wall spectrum, and the growing modes are those beyond the ideal-wall
    spectrum."""
    assert got["ideal"] == 0, got
    assert got["no_wall"] < no_wall and got["balance"] < 2e-13 and got["equation"] < 9e-14, got
    neg_K, neg_ideal, neg_open, growing = got["counts"]
    assert neg_K == neg_open and growing == neg_open - neg_ideal, got


def test_extended_matrix_identities_on_the_tokamak():
    """``CORE`` with (wall, outer) = (0.2, 0.6) and (0.5, 1). The no-wall spectrum has the elements of [0, wall]
    and [wall, outer], the conductor at ``outer`` E elements on [0, outer]: measured 4.6e-16 of the largest."""
    eq, window = ref.load("tokamak")
    for wall, outer in ((0.2, 0.6), (0.5, 1.0)):
        check_identities(identities(eq, mist2.Resolution(**window, **CORE, wall=wall), outer), 4e-15)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tokamak", "w7x_vacuum"])
def test_extended_matrix_identities(name):
    """Default (E, p) = (2, 6), every (wall, outer) of ``PAIRS``; no-wall spectrum against E elements on
    [0, outer]: measured 8.1e-13 (tokamak), 2.7e-14 (W7-X) of the largest eigenvalue.

    Then the conductor at ``outer`` on the same elements: with wall = outer / 2 the elements of [0, wall] and
    [wall, outer] are 2 E uniform elements of [0, outer], and the block of the vacuum region (``ref.region_blocks``)
    with alpha_w eliminated is that of 2 E elements with the conductor at ``outer``. Measured 1.6e-15; against E
    elements instead, 1.0e-10 on the tokamak with (0.5, 1)."""
    eq, window = ref.load(name)
    for wall, outer in PAIRS:
        check_identities(identities(eq, mist2.Resolution(**window, wall=wall), outer), 8e-12)
    for wall, outer in ((0.5, 1.0), (0.3, 0.6)):
        res = mist2.Resolution(**window, wall=wall)
        wb = wall_blocks(eq, res, outer)
        vacuum = lambda r, w: ref.region_blocks(lambda q: mist2.assemble(q, r, wall=w), eq)[0][-1, 0, 0]
        Kbw = np.asarray(wb.K_bw)
        split = vacuum(res, wall) - Kbw @ np.linalg.solve(np.asarray(wb.K_ww), Kbw.T)
        whole = vacuum(replace(res, elements=2 * res.elements), outer)
        assert ref.rel(split, whole) < 1.5e-14, (wall, outer, ref.rel(split, whole))


def wall_metric(eq, window, wall):
    """conv of J h^ab, (2 L, 2 L) on (theta, zeta), on the surface s = wall of the vacuum region with the
    projection of MIST, and the sign of the Jacobian."""
    mres = mx.Resolution(**window)
    w = geo.wave(eq, *geo.angle_grid(eq.nfp, mres.grid))
    i = eq.regions - 1
    f = geo.frame(eq, w, *geo.coefficients(eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), wall))
    J = geo.det3(f)
    h = geo.inv2(jnp.einsum("pai,pbi->pab", f, f)[:, 1:, 1:])
    C = np.asarray(mop._project(mop._spectral(mres, eq.nfp), mres.grid,
                                jnp.stack([J * h[:, 0, 0], J * h[:, 0, 1], J * h[:, 1, 1]])))
    return np.block([[C[0], C[1]], [C[1], C[2]]]), float(jnp.sign(jnp.mean(J)))


def wall_mode_fields(eq, window, res, outer, modes, solve=on_elements):
    """Largest relative residuals of the fields of the wall modes ``modes``: P on the two sides of the wall against
    P_w (flux), P on the conductor at ``outer``, the wall equation gamma P_w = sJ Lap kappa with kappa =
    [[b_zeta]] / (i n) (equation), and [[b_theta]] = i m kappa (current). solve = mode_fields: the default field
    solve, on the elements of ``field_resolution``."""
    rw = resistive_wall(eq, res, outer)
    Lap = np.asarray(wall_blocks(eq, res, outer).stiffness)
    Jh, sJ = wall_metric(eq, window, res.wall)
    m, n = rw.mn[:, 0].astype(float), rw.mn[:, 1].astype(float)
    L = len(n)
    out = dict.fromkeys(("flux", "conductor", "equation", "current"), 0.0)
    for k in modes:
        flux, rate = rw.flux[:, k], rw.rates[k]
        fields = solve(eq, res, rw.eta[:, k], wall_flux=flux, outer=outer)
        assert [f.region for f in fields] == list(range(eq.regions)) + [eq.regions - 1]
        inner, behind = fields[-2:]
        assert inner.r[-1] == behind.r[0] == res.wall and behind.r[-1] == outer
        jump = np.linalg.solve(Jh, np.concatenate([behind.Jbt[0] - inner.Jbt[-1], behind.Jbz[0] - inner.Jbz[-1]]))
        kappa = jump[L:] / (1j * n)
        got = dict(flux=max(np.abs(inner.P[-1] - flux).max(), np.abs(behind.P[0] - flux).max()) / np.abs(flux).max(),
                   conductor=np.abs(behind.P[-1]).max() / np.abs(flux).max(),
                   equation=np.abs(rate * flux - sJ * Lap @ kappa).max() / np.abs(rate * flux).max(),
                   current=np.abs(jump[:L] - 1j * m * kappa).max() / np.abs(jump).max())
        out = {key: max(out[key], got[key]) for key in out}
    return out


def test_wall_mode_field_satisfies_the_wall_equation():
    """Tokamak, ``CORE``, (wall, outer) = (0.2, 0.6): the growing mode, the two slowest and the fastest decaying
    one. Measured: P on both sides of the wall equal to P_w and zero on the conductor (0), wall equation 2.5e-14,
    [[b_theta]] against i m kappa 1.4e-15."""
    eq, window = ref.load("tokamak")
    res = mist2.Resolution(**window, **CORE, wall=0.2)
    got = wall_mode_fields(eq, window, res, 0.6, (0, 1, 2, len(res.labels(eq.nfp)) - 1))
    assert got["flux"] < 1.8e-15 and got["conductor"] == 0 and got["equation"] < 2.5e-13 and got["current"] < 1e-14, got


def test_default_field_solve_of_a_wall_mode():
    """Tokamak, default (E, p) = (2, 6), (wall, outer) = (0.2, 0.6), the growing mode and the slowest decaying one.
    ``mode_fields`` solves on the elements of ``field_resolution`` on both sides of the wall (the same arrays as
    that setting without refinement): the wall equation holds to 3e-13 with the modes of the (2, 6) eigenproblem
    (measured: 1.1e-14 to 3.0e-14), where the field on the elements of H leaves 3.2e-8."""
    eq, window = ref.load("tokamak")
    res = mist2.Resolution(**window, wall=0.2)
    rw = resistive_wall(eq, res, 0.6)
    eta, args = rw.eta[:, 0], dict(wall_flux=rw.flux[:, 0], outer=0.6)
    fine = on_elements(eq, field_resolution(res), eta, **args)
    for f, g in zip(mode_fields(eq, res, eta, **args), fine, strict=True):
        for x, y in zip(f[1:], g[1:]):
            np.testing.assert_array_equal(x, y)
    refined = wall_mode_fields(eq, window, res, 0.6, (0, 1), solve=mode_fields)
    assert refined["flux"] < 1.8e-15 and refined["conductor"] == 0 and refined["current"] < 1e-14, refined
    assert refined["equation"] < 3e-13, refined
    assert wall_mode_fields(eq, window, res, 0.6, (0, 1))["equation"] > 1e-8


def shaped_boundary(a=0.0, odd=0.0):
    """The free-boundary cylinder of tests/test_cylinder.py with the computational boundary 1.6 e^{i t} +
    a e^{3 i t}, and Rbs(m = 1) = odd on that boundary."""
    base = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)
    rz = np.zeros((4, 3, 4))
    rz[:, :2] = np.asarray(base.rz)
    rz[3, 2, 0] = rz[3, 2, 3] = a
    rz[3, 1, 1] = odd
    bc = np.zeros((3, 2, 3, 4))
    bc[:, :, :2] = np.asarray(base.bc)
    return from_arrays(rz, bc, np.asarray(base.mu), np.asarray(base.pressure), NFP, (0, 1, 3), (0, 0, 0), free=True)


def test_fold_behind_the_wall_is_refused_and_the_defect_is_reported():
    """Wall at s = 0.5. For a > 0.547 the Jacobian of the vacuum region changes sign near s = 1, behind the wall.
    a = 0.53: no fold, one growing mode. a = 0.56: the regions up to the wall are not folded (fold of ``assemble``
    positive) and the vacuum up to a conductor at s = 0.7 is not; up to s = 1 ``wall_blocks(...).fold`` is negative
    (measured: -124) and ``resistive_wall`` raises instead of returning rates.

    Symmetry defect: Rbs(m = 1) = 5e-11 R0 on the computational boundary, below the 1e-10 that ``check`` refuses.
    The plasma boundary, where the face map is taken, has no odd part (defect of that face: 1.3e-17); the radial
    nodes on the two sides of the wall see it, and ``wall_blocks``, ``mist2.assemble`` and ``blocks.assemble``
    report the same 4.1e-9."""
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), grid=32, wall=0.5)
    eq = shaped_boundary(0.53)
    assert np.all(np.asarray(mist2.assemble(eq, res).fold) > 0) and float(wall_blocks(eq, res).fold) > 0
    assert resistive_wall(eq, res).unstable == 1
    eq = shaped_boundary(0.56)
    assert np.all(np.asarray(mist2.assemble(eq, res).fold) > 0)
    assert float(wall_blocks(eq, res).fold) < 0 < float(wall_blocks(eq, res, 0.7).fold)
    with pytest.raises(ValueError, match="folded coordinates"):
        resistive_wall(eq, res)
    assert np.all(np.isfinite(resistive_wall(eq, res, 0.7).rates))

    eq = shaped_boundary(odd=5e-11 * R0)
    defect = float(wall_blocks(eq, res).defect)
    assert 1e-9 < defect < 1e-8
    others = [float(mist2.assemble(eq, res).defect), blocks.assemble(eq, res).defect]
    np.testing.assert_allclose(others, defect, rtol=5e-8)  # 8.2e-9
    assert float(wall_blocks(shaped_boundary(), res).defect) < 4e-16  # 4.6e-17


@pytest.mark.parametrize("name", ["tokamak", pytest.param("w7x_vacuum", marks=pytest.mark.slow)])
def test_wall_modes_of_the_mirror_image(name):
    """Z -> -Z with mu -> -mu, wall at s = 0.5: the same plasma with sJ = -1 in every region. K_ww, the stiffness,
    the rates and the two spectra are those of the original and K_bw has the other sign, digit for digit.
    A wall mode keeps eta and changes the sign of P_w, and with that flux its field is minus the original."""
    eq, window = ref.load(name)
    mirror, res = ref.mirror_image(eq), mist2.Resolution(**window, wall=0.5)
    a, b = wall_blocks(eq, res), wall_blocks(mirror, res)
    assert float(b.fold) > 0 and float(b.defect) < 2e-15  # 2.9e-16
    for key, sign in (("K_bw", -1.0), ("K_ww", 1.0), ("stiffness", 1.0)):
        np.testing.assert_array_equal(sign * np.asarray(getattr(b, key)), np.asarray(getattr(a, key)), err_msg=key)
    ra, rb = resistive_wall(eq, res), resistive_wall(mirror, res)
    assert (ra.unstable, ra.valid) == (rb.unstable, rb.valid)
    for key in ("rates", "ideal_wall", "no_wall"):
        np.testing.assert_array_equal(getattr(rb, key), getattr(ra, key), err_msg=key)
    pair = lambda rw: np.outer(rw.eta[:, 0], rw.flux[:, 0].imag)  # does not depend on the sign of the mode
    np.testing.assert_array_equal(pair(rb), -pair(ra))
    fa = mode_fields(eq, res, ra.eta[:, 0], wall_flux=ra.flux[:, 0])
    fb = mode_fields(mirror, res, ra.eta[:, 0], wall_flux=-ra.flux[:, 0])
    for f, g in zip(fa, fb, strict=True):
        for x, y in zip(f[2:], g[2:]):
            np.testing.assert_array_equal(y, -x)


def surface_laplacian(eq, res):
    """Quadrature on the angular grid of da h^ab k_a k_b' exp[i ((m' - m) theta + (n' - n) zeta)] on the surface
    s = res.wall of the vacuum region, h the inverse of the metric of the surface and da its area element: the
    whole sum over a, b, and its part with a != b."""
    mn = res.labels(eq.nfp).astype(float)
    theta, zeta = geo.angle_grid(eq.nfp, res.grid)
    i = eq.regions - 1
    c, dc = geo.coefficients(eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), res.wall)
    t = np.asarray(geo.frame(eq, geo.wave(eq, theta, zeta), c, dc))[:, 1:]
    g = np.einsum("pai,pbi->pab", t, t)
    weight = np.sqrt(np.linalg.det(g))[:, None, None] * np.linalg.inv(g) / len(g)
    phase = np.exp(1j * (np.outer(theta, mn[:, 0]) + np.outer(zeta, mn[:, 1])))
    part = lambda a, b: np.einsum("p,pl,pk->lk", weight[:, a, b], phase.conj() * mn[:, a], phase * mn[:, b])
    cross = part(0, 1) + part(1, 0)
    return part(0, 0) + part(1, 1) + cross, cross


def test_wall_stiffness_is_the_surface_laplacian_on_oblique_angles():
    """W7-X with the wall at s = 0.5, where the angles are not orthogonal on the wall as they are on the cylinder
    and the tokamak: ``wall_blocks(...).stiffness`` against ``surface_laplacian`` (measured: 6.7e-16 of the largest
    entry; the part of h^(theta zeta) is 4.9e-2 of it)."""
    eq, window = ref.load("w7x_vacuum")
    res = mist2.Resolution(**window, wall=0.5)
    exact, cross = surface_laplacian(eq, res)
    scale = np.abs(exact).max()
    assert np.abs(exact.imag).max() < 1e-14 * scale
    assert np.abs(np.asarray(wall_blocks(eq, res).stiffness) - exact.real).max() < 5e-15 * scale
    assert np.abs(cross).max() > 1e-3 * scale


# Wall equation with the default (E, p) = (2, 6) and with order 8; field of a wall mode against MIST with 56 steps
# outside the axis region and on the two sides of the wall
WALL_MODES = {"tokamak": (7.5e-7, 3.4e-9, 2.7e-8, 1.1e-10), "w7x_vacuum": (3.2e-6, 1.7e-8, 1.7e-9, 1.7e-11)}


@pytest.mark.slow
@pytest.mark.parametrize("name", ["tokamak", "w7x_vacuum"])
def test_wall_mode_fields(name):
    """Default (E, p) = (2, 6), every (wall, outer) of ``PAIRS``: the flux conditions hold to rounding (measured
    1.8e-16) in any radial setting, the wall equation to the error of the tangential field on the wall, which
    falls with the order (``WALL_MODES``; ``CORE``: 1.6e-13).

    Then the field of the first mode with (0.2, 0.6) against ``mist.fields.mode_fields`` with 56 steps for the
    same eta and P_w, ``CORE``, in the plasma regions outside the axis region and on the two sides of the wall
    (``WALL_MODES``, the error of MIST)."""
    eq, window = ref.load(name)
    L = len(mist2.Resolution(**window).labels(eq.nfp))
    default, order8, plasma, vacuum = WALL_MODES[name]
    for wall, outer in PAIRS:
        got = wall_mode_fields(eq, window, mist2.Resolution(**window, wall=wall), outer, (0, 1, 2, L - 1))
        assert got["flux"] < 1.8e-15 and got["conductor"] == 0 and got["current"] < 1e-14, (wall, outer, got)
        assert got["equation"] < 5 * default, (wall, outer, got)
        got = wall_mode_fields(eq, window, mist2.Resolution(**window, wall=wall, order=8), outer, (0, 1, 2, L - 1))
        assert got["equation"] < 5 * order8, (wall, outer, got)
    res = mist2.Resolution(**window, **CORE, wall=0.2)
    rw = resistive_wall(eq, res, 0.6)
    fm = mist_fields(eq, mx.Resolution(**window, steps=56, cut=1e-4, wall=0.2), rw.eta[:, 0], wall_flux=rw.flux[:, 0],
                     outer=0.6)
    f2 = on_elements(eq, res, rw.eta[:, 0], wall_flux=rw.flux[:, 0], outer=0.6, radii=[f.r for f in fm])
    assert [f.region for f in fm] == [f.region for f in f2]
    d = np.array([[np.abs(x - y).max() / np.abs(y).max() for x, y in zip(a[2:], b[2:])] for a, b in zip(f2, fm)])
    assert d[1:-2].max() < 5 * plasma and d[-2:].max() < 5 * vacuum, d
    # the same mode by the default solve of the default radial setting of H
    fd = mode_fields(eq, mist2.Resolution(**window, wall=0.2), rw.eta[:, 0], wall_flux=rw.flux[:, 0], outer=0.6,
                     radii=[f.r for f in fm])
    d = np.array([[np.abs(x - y).max() / np.abs(y).max() for x, y in zip(a[2:], b[2:])] for a, b in zip(fd, fm)])
    assert d[1:-2].max() < 5 * plasma and d[-2:].max() < 5 * vacuum, d


def test_guards_and_one_program_for_n0_wall_and_outer():
    """The argument checks of ``mist.wall.resistive_wall``, and n0, wall and outer as numbers of one compiled
    program."""
    eq, window = torus(1e4)
    res = mist2.Resolution(**window, wall=0.5)
    fixed = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, 1e4, 10000)
    for call in (resistive_wall, wall_blocks):
        with pytest.raises(ValueError, match="vacuum behind it"):
            call(eq, replace(res, wall=1.0))
        with pytest.raises(ValueError, match="vacuum behind it"):
            call(eq, res, outer=0.4)
        with pytest.raises(ValueError, match="free-boundary"):
            call(fixed, replace(res, wall=1.0))
    with pytest.raises(ValueError, match="vacuum behind it"):
        wall_blocks(eq, res, outer=0.8, wall=0.9)

    base = wall_blocks(eq, res)
    programs = w2._wall_blocks_jit._cache_size()
    moved = wall_blocks(eq, res, outer=0.9, n0=3000, wall=0.3)
    same = wall_blocks(eq, replace(res, n0=3000, wall=0.3), outer=0.9)
    assert w2._wall_blocks_jit._cache_size() == programs
    for a, b, c in zip(moved[:3], same[:3], base[:3]):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        assert ref.rel(np.asarray(a), np.asarray(c)) > 1e-2


@pytest.mark.slow
def test_wall_blocks_are_differentiable_in_wall_and_outer():
    """Derivatives of K_bw and K_ww in the wall position and in the outer conductor by forward mode against
    central differences with step 1e-5, relative to the largest entry of the derivative: measured 9.8e-10, and
    100 times more with step 1e-4 (the error of the difference quotient). K_bw does not depend on the outer
    conductor."""
    eq, window = torus(1e4)
    res = mist2.Resolution(**window, wall=0.5)
    blocks = lambda wall, outer: wall_blocks(eq, res, outer, wall=wall)[:2]
    at = np.array([0.4, 0.9])
    jac = jax.jacfwd(blocks, argnums=(0, 1))(*jnp.asarray(at))  # [block][argument]
    assert not np.asarray(jac[0][1]).any()
    h = 1e-5
    for j, k in ((0, 0), (1, 0), (1, 1)):
        step = h * (np.arange(2) == k)
        fd = (np.asarray(blocks(*(at + step))[j]) - np.asarray(blocks(*(at - step))[j])) / (2 * h)
        error = np.abs(np.asarray(jac[j][k]) - fd).max() / np.abs(fd).max()
        assert error < 5e-9, (j, k, error)
