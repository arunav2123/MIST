"""Uniform radial displacements (m = 0, k = 0) of a cylindrical stepped-pressure equilibrium (test reference).

NumPy and SciPy only. The interfaces of the cylinder are moved to new radii and every region is solved again, as a
nonlinear problem, for the quantities that a motion conserves:

    plasma region    toroidal flux, poloidal flux (annulus), helicity, p V^gamma;
    vacuum region    toroidal and poloidal flux, mu = 0.

    B_z' = -mu B_theta,   (r B_theta)' = mu r B_z,   A_theta = (1 / r) int B_z r dr,   A_z = -int B_theta dr.

Helicity int A.B dV with A_z = 0 on the outer face of the axis region: the loop integral of A along the ideal interface
is conserved, that along the axis is not. In an annulus the constants of A_theta and A_z multiply conserved fluxes.
The matrix h[a, b] = d [[p + B^2 / 2]]_a / d r_b is a central difference of fourth order.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root


def field(mu, Bz, I, r_in, r_out):
    """Integrate from r_in, where B_z = Bz and r B_theta = I, to r_out: (B_z, r B_theta, toroidal flux, -A_z,
    helicity with A = 0 on the inner face), all per unit length and per radian."""

    def rhs(r, y):
        bz, i, a, c, _ = y
        bt = i / r if r > 0 else 0.0
        return [-mu * bt, mu * r * bz, r * bz, bt, a * bt - c * r * bz]

    return solve_ivp(rhs, (r_in, r_out), [Bz, I, 0.0, 0.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]


class Cell:
    """One region: its conserved quantities at the reference radii, and p + B^2 / 2 on its faces at others."""

    def __init__(self, mu, Bz, I, pressure, r_in, r_out, kind):
        self.kind, self.p0, self.V0 = kind, pressure, r_out**2 - r_in**2
        self.x0 = {"axis": [mu, Bz], "annulus": [mu, Bz, I], "vacuum": [Bz, I]}[kind]
        self.target = self.conserved(self.x0, r_in, r_out)

    def unpack(self, x):
        """(mu, B_z, r B_theta) on the inner face."""
        return {"axis": (*x, 0.0), "annulus": tuple(x), "vacuum": (0.0, *x)}[self.kind]

    def conserved(self, x, r_in, r_out):
        _, _, flux, c, K = field(*self.unpack(x), r_in, r_out)
        return np.array({"axis": [flux, K + c * flux], "annulus": [flux, c, K], "vacuum": [flux, c]}[self.kind])

    def faces(self, r_in, r_out, gamma):
        """p + B^2 / 2 on the inner and the outer face, and mu."""
        s = root(lambda x: self.conserved(x, r_in, r_out) - self.target, self.x0, tol=1e-14)
        assert np.abs(s.fun).max() < 1e-12
        mu, Bz, I = self.unpack(s.x)
        bz, i = field(mu, Bz, I, r_in, r_out)[:2]
        p = self.p0 * (self.V0 / (r_out**2 - r_in**2)) ** gamma
        inner = np.nan if r_in == 0 else p + (Bz**2 + (I / r_in) ** 2) / 2
        return inner, p + (bz**2 + (i / r_out) ** 2) / 2, mu


def uniform_matrix(radii, regions, pressure, gamma, free=False, h=2e-3):
    """(h, dmu): h (N, N) as in ``tests.cylinder.exact_matrix`` for m = k = 0, and d mu_i / d r_b (N + 1, N).

    radii: the N interface radii followed by the wall radius; regions: objects with mu, Bz(r), Bth(r)."""
    N = len(radii) - 1
    rr = np.concatenate([[0.0], radii])
    kinds = ["axis"] + ["annulus"] * (N - 1) + ["vacuum" if free else "annulus"]
    cells = [Cell(g.mu, float(g.Bz(a)) if a else g.c1, a * float(g.Bth(a)) if a else 0.0, p, a, b, kind)
             for g, p, a, b, kind in zip(regions, pressure, rr[:-1], rr[1:], kinds)]

    def state(moved):
        r = rr.copy()
        r[1:-1] += moved
        f = np.array([c.faces(r[i], r[i + 1], gamma) for i, c in enumerate(cells)])
        return np.concatenate([f[1:, 0] - f[:-1, 1], f[:, 2]])

    out = np.zeros((2 * N + 1, N))
    for b in range(N):
        e = np.eye(N)[b]
        out[:, b] = (8 * (state(h * e) - state(-h * e)) - (state(2 * h * e) - state(-2 * h * e))) / (12 * h)
    assert np.abs(state(0 * radii[:-1])[:N]).max() < 1e-11  # force balance of the reference state
    return out[:N], out[N:]
