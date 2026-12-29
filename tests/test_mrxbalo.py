"""MRxBalo driver: inertia norm, tridiagonal solver, Richardson extrapolation, file formats."""
import jax.numpy as jnp
import numpy as np

import mist  # noqa: F401  (enables float64)
from mist import ballooning as bl
from mist import mrxbalo


def _constant(n=400, Lz=5.0, m=12.0, g=2.0, bm=1.1, bp=0.9, D=0.0):
    z = jnp.linspace(0, Lz, n + 1)
    one = jnp.ones(n + 1)
    return bl.LineCoefficients(z, 0 * z, one, g * one, 0 * one, bm * one, bp * one, D * one), (Lz, m, g, bm, bp, D)


def test_inertia_norm_gives_the_surface_alfven_wave():
    """Uniform fields on both sides, aligned, no drive: omega^2 = [(k.B_-)^2 + (k.B_+)^2] / (rho_- + rho_+),
    the surface Alfven wave, with k.B = B^zeta k_zeta and k_zeta = pi / L for the lowest envelope."""
    c, (Lz, m, _, bm, bp, _) = _constant()
    r = bl.solve(None, 1, m, coefficients=c, neighbours="far", mass="inertia")
    np.testing.assert_allclose(float(r.values[0]), (bm**2 + bp**2) / 2 * (np.pi / Lz) ** 2, rtol=1e-4)


def test_inertia_norm_with_a_drive_is_rayleigh_taylor_like():
    """A constant normal drive D adds D m |grad alpha| / 2 to omega^2 (gamma^2 = g k / 2 per unit jump)."""
    c, (Lz, m, g, bm, bp, D) = _constant(D=-0.4)
    r = bl.solve(None, 1, m, coefficients=c, neighbours="far", mass="inertia")
    exact = (bm**2 + bp**2) / 2 * (np.pi / Lz) ** 2 + D * m * g / 2
    np.testing.assert_allclose(float(r.values[0]), exact, rtol=1e-4)


def test_tridiagonal_solver_matches_the_dense_one():
    n = 300
    z = jnp.linspace(0, 6.0, n + 1)
    one = jnp.ones(n + 1)
    c = bl.LineCoefficients(z, 0 * z, 1 + 0.3 * jnp.cos(z), (2 + jnp.sin(2 * z)) * one, 0.05 * jnp.sin(z),
                            1.1 + 0.2 * jnp.cos(3 * z), 0.9 * one, -0.3 * jnp.cos(z), 1.2 * one, -1.0 * one, -0.7, 0.4,
                            0.02 * one, 0.03 * one, 0.8 * jnp.sin(z), -1.5 * one)
    for mass in ("area", "inertia"):
        dense = np.asarray(bl.solve(None, 1, 9.0, coefficients=c, mass=mass).values[:3])
        d, e, w = bl.line_bands(c, 9.0, mass=mass)
        band = [mrxbalo._lowest(d, e, w, k) for k in (1, 2, 3)]
        np.testing.assert_allclose(band, dense, rtol=1e-9, atol=1e-11)


def test_neville_extrapolation():
    f = lambda x: 2.0 - 0.7 * x + 0.3 * x**2
    val, err = mrxbalo._neville([1.0, 0.25, 0.0625], [f(1.0), f(0.25), f(0.0625)])
    assert abs(val - 2.0) < 1e-12 and err < 0.1


def test_input_and_grate_files_round_trip(tmp_path):
    inp = mrxbalo.MRxBaloInput("eq.h5", 8, 2, [16.0, 32.0], True, False, [0.0, 60.0], [0.0, 90.0, 180.0], [1, 3])
    mrxbalo.write_input(tmp_path / "in_mrxbalo.x", inp)
    assert mrxbalo.read_input(tmp_path / "in_mrxbalo.x") == inp
    # a block in the output format: (1p,2e10.3,i5) and (i4,1p,2e16.8)
    (tmp_path / "mrxbalo_grate.x").write_text(f"{60.0:10.3E}{90.0:10.3E}{2:5d}\n{1:4d}{0.25:16.8E}{-1.5e-2:16.8E}\n"
                                            f"{3:4d}{0.75:16.8E}{2.5e-1:16.8E}\n")
    rows = mrxbalo.read_grate(tmp_path / "mrxbalo_grate.x")
    assert rows[1] == dict(zeta0=60.0, theta0=90.0, surface=3, s=0.75, grate=0.25)


def test_mrxbalo_run_on_the_benchmark(bench, tmp_path, monkeypatch):
    """End to end on the reference equilibrium: converged Richardson iteration, file written and readable,
    growth-rate sign equal to minus the sign of the stiffness."""
    monkeypatch.setattr(mrxbalo, "load_equilibrium", lambda path: bench)
    inp = mrxbalo.MRxBaloInput("bench.h5", k_w=2, kth=1, m=[8.0], zeta0=[0.0], theta0=[0.0, 90.0], surfaces=[1, 2])
    res = mrxbalo.run(inp, outdir=tmp_path, screen=False, ext="bench")
    rows = mrxbalo.read_grate(res["file"])
    assert len(rows) == 4 and all(r["ok"] for r in res["rows"])
    for r in res["rows"]:
        assert np.sign(r["grate"]) == -np.sign(r["omega2"])
        assert np.sign(r["omega2"]) == np.sign(r["stiffness"]) or abs(r["stiffness"]) < 1e-8
