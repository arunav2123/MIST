"""Terms of the interface ballooning functional: discrete operator and the surface divergence."""
import jax.numpy as jnp
import numpy as np

import mist  # noqa: F401  (enables float64)
from mist import ballooning as bl


def test_line_operator_all_terms_constant_coefficients():
    """With constant coefficients E = P|A'|^2 + Q|A|^2 + C Im(A*A') + S Re(A*A'); the S term integrates to
    zero, so the eigenvalues are P (k pi / L)^2 + Q - C^2 / (4P)."""
    n, Lz = 800, 7.0
    z = jnp.linspace(0, Lz, n + 1)
    one = jnp.ones(n + 1)
    m, g, gam, bm, bp, D = 20.0, 3.0, 0.05, 1.1, 0.9, -0.3
    tm, tp, mum, mup, dm, dp, sm, sp = 1.2, -1.0, -0.7, 0.4, 0.02, 0.03, 0.8, -1.5
    c = bl.LineCoefficients(z, 0 * z, one, g * one, gam * one, bm * one, bp * one, D * one, tm * one, tp * one,
                            mum, mup, dm * one, dp * one, sm * one, sp * one)
    for beltrami in (False, True):
        for neighbours in ("far", "fixed"):
            for divergence in (False, True):
                cm, cp = (1 / np.tanh(m * g * dm), 1 / np.tanh(m * g * dp)) if neighbours == "fixed" else (1.0, 1.0)
                W = 1 / (m * g)
                P = W * (cm * bm**2 + cp * bp**2)
                Q = cp * m * gam**2 / g + D + divergence * W * (cm * sm**2 + cp * sp**2) + beltrami * mup * tp * gam / g
                C = cp * 2 * gam * bp / g + beltrami * (mup * tp * bp - mum * tm * bm) * W
                exact = np.array([P * (k * np.pi / Lz) ** 2 + Q - C**2 / (4 * P) for k in (1, 2, 3)])
                r = bl.solve(None, 1, m, coefficients=c, beltrami=beltrami, neighbours=neighbours, divergence=divergence)
                np.testing.assert_allclose(np.asarray(r.values[:3]), exact, rtol=2e-4)


def test_surface_divergence_along_a_field_line(bench):
    """On a minus-side line div_s(A B_-) = (w B_-^zeta A)'/w, hence s_- = (w B_-^zeta)'/w: this ties the
    autodiff surface divergence to the traced line (weight w = da dtheta/dalpha and B^zeta)."""
    c = bl.line_coefficients(bench, 2, 0.3, 0.0, 4.0, 256)
    z, f = np.asarray(c.zeta), np.asarray(c.w * c.bz_minus)
    fd = np.gradient(f, z, edge_order=2) / np.asarray(c.w)
    s = np.asarray(c.div_minus)
    assert np.abs(s).max() > 1e-3  # not trivially zero in a shaped equilibrium
    np.testing.assert_allclose(fd[2:-2], s[2:-2], atol=2e-3 * np.abs(s).max())
