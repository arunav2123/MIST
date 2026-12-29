"""References for the tests of the E x B mass matrix of mist2 (``mist2.exb``): helpers, no tests.

Exact cylinder, uniform axial field (mu = 0, B = B_z). Right-handed (r, theta, z), one harmonic
exp[i(m theta + k z)], energies per unit length and per 2 pi in theta. The static response of a region to the
normal displacements of its faces is a = grad phi x B + gradient, with phi = f(r) exp[i(m theta + k z)] the potential
of the potential flow (laplace phi = 0, f' = eta on the faces): grad phi x B is perpendicular to B and divergence
free, so psi = 0 minimises and

    M_exb = int |grad_perp phi|^2 r dr = int |grad phi|^2 r dr - k^2 int f^2 r dr,

the first term the kinetic block ``mist2_reference.cylinder_kinetic`` and the second one by Lommel's integral,
int f g r dr = [(r^2 / 2) ((1 + m^2 / (k r)^2) f g - f' g' / k^2)] for two solutions of the same modified Bessel
equation: ``cylinder_exb``. B does not enter: |xi_perp|^2 = |grad_perp phi|^2 whatever its strength.

Beltrami regions (curl B = mu B, B = (0, Bth(r), Bz(r))): ``Radial1D``, a solver in one dimension that shares
nothing with mist2: other unknowns (a_r = i u, V = r a_theta, w = a_z, psi = i s), another gauge (w prescribed
between its face values), another discretisation (Lagrange elements on Gauss-Lobatto points, u a free value at
every Gauss point), NumPy alone.

    b_r = i (m w - k V) / r,   b_theta = -(k u + w'),   b_z = (V' + m u) / r,
    2 W = int (|b|^2 - mu a* . b) r dr   stationary for V = -r Bz eta, w = Bth eta on the faces (a = eta n x B),
    M = min over s (s = 0 on the faces; on the axis s = 0 for m != 0) of int (c_r^2 + c_e^2) / B^2 r dr,
    c_r = u + s',   c_theta = (V - m s) / r,   c_z = w - k s,   c_e = (c_theta Bz - c_z Bth) / B.

On the torus of major radius R0 that stands for the cylinder (tests/cylinder.torus_equilibrium) the harmonic
exp[i(m theta + n zeta)] is the harmonic (m, k = -n / R0) of the cylinder, (m, n / R0) for the mirror image, and a
block of the matrix is R0 times the block per unit length, up to the toroidicity, of order R0^-2.

Fields. ``CylinderField`` is the interior field of that torus in closed form; ``PositionField`` builds J B^i of
any coordinates of mist.geometry from the cylindrical components of B at the position, J B^i = B . (e_j x e_k).

Rigid shift. xi = e_x + i e_y of a free-boundary plasma is a displacement of every relaxed region whose potential
is xi x B + gradient (the shifted field is a Beltrami field of the same mu), so that the E x B matrix is bounded by
int |xi_perp|^2 dV = int (2 - (B_R^2 + B_phi^2) / B^2) dV: ``perpendicular_shift``.

Ideal MHD of the smooth cylinder. The stepped equilibria of the physics tests come from a force-free cylinder
with a smooth lam(r) = j.B / B^2 (``force_free``, ``smooth_field``), cut into Beltrami regions with the mean of lam
and a continuous field (``stepped``). Its ideal growth rate at zero pressure is the reference that no relaxed
model enters: ``ideal_growth_rate`` shoots the radial Euler equation of ``ideal_coefficients`` from the axis to the
wall. Two closed forms test it (tests/test_mist2_exb.py): in a uniform axial field the solution at any growth
rate is X = I_m'(kappa r), kappa^2 = k^2 + gamma^2 / B^2 (the displacement is grad_perp phi with
laplace_perp phi = kappa^2 phi), and in the field of uniform lam = mu (Bz = J_0(mu r), Bth = J_1(mu r)) the
marginal solution is X = b_r / (i F) of the Beltrami perturbation of tests/cylinder.py. ``IDEAL`` holds the cases
with their ideal growth rate and the growth rates of the two static matrices in the limit of infinitely many
regions, which ``ideal_limits`` computes from Newcomb's form (the test compares). ``stepped_pencil`` is the stepped
problem in one dimension, H from Bessel functions and M from ``Radial1D``.
"""
import jax.numpy as jnp
import numpy as np
from scipy import integrate, linalg, optimize, special

from mist import geometry as geo
from mist2 import exb
from mist2.fourier import angles
from tests import cylinder as cyl
from tests import mist2_reference as ref


class CylinderField:
    """Interior field of tests/cylinder.torus_equilibrium(radii, regions, R0, nfp, mirror): covariant B_theta =
    rho Bth(rho), B_zeta = -sgn R0 Bz(rho) on circular surfaces of minor radius rho, B^r = 0, sgn = -1 for the
    mirror image. With R = R0 + rho cos(theta) and J = -sgn R rho rho': J B^theta = -sgn R rho' Bth,
    J B^zeta = rho rho' R0 Bz / R; both vanish on the axis."""

    def __init__(self, radii, regions, R0, mirror=False):
        self.rr = np.concatenate([[0.0], np.asarray(radii, dtype=float)])
        self.regions, self.R0, self.sgn = regions, float(R0), -1.0 if mirror else 1.0

    def JB(self, i, r, theta, zeta):
        a, b = self.rr[i], self.rr[i + 1]
        rho = (a + np.atleast_1d(r) * (b - a))[:, None]
        R = self.R0 + rho * np.cos(np.asarray(theta))
        g, off = self.regions[i], np.where(rho > 0, rho, 1.0)  # the profiles are not evaluated at rho = 0
        return np.stack([np.zeros_like(R), -self.sgn * R * (b - a) * g.Bth(off) * (rho > 0),
                         rho * (b - a) * self.R0 * g.Bz(off) / R], axis=1)


class PositionField:
    """J B^i = B . (e_j x e_k) in the coordinates of ``eq`` from the cylindrical components of the field at a
    position, ``B(i, R, Z) -> (B_R, B_phi, B_Z)`` in region i."""

    def __init__(self, eq, B):
        self.eq, self.B = eq, B

    def JB(self, i, r, theta, zeta):
        eq = self.eq
        w = geo.wave(eq, theta, zeta)
        power = geo.radial_power(eq, min(i, 1))
        out = []
        for rr in np.atleast_1d(r):
            c, dc = geo.coefficients(eq.rz[i], eq.rz[i + 1], power, rr)
            f = np.asarray(geo.frame(eq, w, c, dc))
            position = np.real(np.asarray(w) @ np.asarray(c[:, [0, 2]] - 1j * c[:, [1, 3]]))  # R, Z
            B = np.stack(self.B(i, position[:, 0], position[:, 1]), axis=-1)
            out.append([np.einsum("px,px->p", B, np.cross(f[:, a], f[:, b])) for a, b in ((1, 2), (2, 0), (0, 1))])
        return np.array(out)


def cylinder_components(regions, R0, mirror=False):
    """``B(i, R, Z)`` of ``PositionField`` for the field of ``CylinderField``: Bth along the polar angle of
    (R - R0, sgn Z), B_phi = -sgn R0 Bz / R."""
    sgn = -1.0 if mirror else 1.0

    def B(i, R, Z):
        X = R - R0
        rho = np.hypot(X, Z)
        Bth = regions[i].Bth(rho)
        return -sgn * Bth * Z / rho, -sgn * R0 * regions[i].Bz(rho) / R, sgn * Bth * X / rho

    return B


class Changed:
    """Another field changed by ``change(JB, r) -> JB`` on its values (K, 3, npts) at the radii r (K,): a control
    (a component removed or scaled, values that are not finite, a field that is right on the faces alone)."""

    def __init__(self, field, change):
        self.field, self.change = field, change

    def JB(self, i, r, theta, zeta):
        return self.change(np.array(self.field.JB(i, r, theta, zeta)), np.atleast_1d(r))


def scaled(field, *factors):
    """``field`` with its three contravariant components multiplied by ``factors``."""
    return Changed(field, lambda JB, r: JB * np.array(factors, dtype=float)[:, None])


def divergence(field, i, r, theta, zeta, h=1e-5):
    """d_r (J B^r) + d_theta (J B^theta) + d_zeta (J B^zeta) of ``field`` in region i at the radii r (K,) and the
    points theta, zeta by central differences of step h, and the three terms: (K, npts), (3, K, npts)."""
    r, theta, zeta = (np.asarray(x, dtype=float) for x in (r, theta, zeta))
    at = lambda dr, dt, dz, c: field.JB(i, r + dr, theta + dt, zeta + dz)[:, c]
    terms = np.array([(at(h, 0, 0, 0) - at(-h, 0, 0, 0)), (at(0, h, 0, 1) - at(0, -h, 0, 1)),
                      (at(0, 0, h, 2) - at(0, 0, -h, 2))]) / (2 * h)
    return terms.sum(0), terms


def physical_harmonic(m, n, R0, mirror):
    """(m, k) of the cylinder for the harmonic exp[i(m theta + n zeta)] of the torus (module docstring)."""
    return int(m), (n / R0 if mirror else -n / R0)


def cylinder_exb(m, k, r_in, r_out):
    """Exact E x B block (2, 2) [face, eta] of the harmonic exp[i(m theta + k z)] in a uniform axial field, per
    unit length: int |grad_perp phi|^2 r dr of the potential flow (module docstring). r_in = 0: the axis region,
    entry [1, 1] alone."""
    am, q = abs(m), abs(k)
    lommel = lambda r, f, df: (r * r / 2) * ((1 + am**2 / (q * r) ** 2) * np.outer(f, f) - np.outer(df, df) / q**2)
    K = ref.cylinder_kinetic(m, k, r_in, r_out)
    if r_in == 0:
        x = q * r_out
        f, df = special.iv(am, x) / (q * special.ivp(am, x)), 1.0
        return K - q**2 * np.diag([0.0, float(lommel(r_out, [f], [df])[0, 0])])
    F, A, _, _ = ref.cylinder_potential(m, k, r_in, r_out)
    C = np.linalg.inv(A)  # [solution, eta]: coefficients of the two solutions for f' = eta on the faces
    par = lommel(r_out, F[1] @ C, A[1] @ C) - lommel(r_in, F[0] @ C, A[0] @ C)
    return K - q**2 * (par + par.T) / 2


def _lobatto_points(p):
    inner = np.polynomial.legendre.Legendre.basis(p).deriv().roots()
    return np.concatenate([[-1.0], np.sort(inner.real), [1.0]])


def _lagrange(p, x):
    """Values and derivatives (x.size, p + 1) of the Lagrange basis on the Gauss-Lobatto points, at x."""
    nodes = _lobatto_points(p)
    C = np.linalg.inv(np.polynomial.legendre.legvander(nodes, p))  # column j: Legendre coefficients of basis j
    val = np.polynomial.legendre.legvander(x, p) @ C
    legendre = np.polynomial.legendre
    der = np.stack([legendre.legval(x, legendre.legder(C[:, j])) for j in range(p + 1)], 1)
    return nodes, val, der


class Radial1D:
    """Static response and E x B mass of one harmonic exp[i(m theta + k z)] in the Beltrami region ``reg``
    (tests/cylinder.Region) between r_in and r_out (r_in = 0: the axis region), module docstring.

    Ne elements of degree p with p + 2 Gauss points. gauge: 0, w(r) linear between its face values (axis region:
    w(a) (r / a)^|m|); another number c adds c k G(r), G = (r - r_in)(r_out - r)(r / r_out)^|m|, the gradient of a
    function that vanishes on the faces: the mass does not change.
    """

    def __init__(self, m, k, reg, r_in, r_out, Ne=24, p=4, gauge=0.0):
        self.m, self.axis = int(m), r_in == 0
        nq = p + 2
        edges = np.linspace(r_in, r_out, Ne + 1)
        x, wx = np.polynomial.legendre.leggauss(nq)
        nodes, val, der = _lagrange(p, x)
        nc, Q = Ne * p + 1, Ne * nq
        P, D = np.zeros((Q, nc)), np.zeros((Q, nc))
        rq, wq, rn = np.zeros(Q), np.zeros(Q), np.zeros(nc)
        for e in range(Ne):
            a, h = edges[e], edges[e + 1] - edges[e]
            rows, cols = slice(e * nq, (e + 1) * nq), slice(e * p, e * p + p + 1)
            P[rows, cols], D[rows, cols] = val, der * (2 / h)
            rq[rows], wq[rows] = a + h * (x + 1) / 2, wx * h / 2
            rn[cols] = a + h * (nodes + 1) / 2
        n = Q + 3 * nc  # the unknowns: u (Q), V (nc), w (nc), s (nc)
        sl = dict(u=slice(0, Q), V=slice(Q, Q + nc), w=slice(Q + nc, Q + 2 * nc), s=slice(Q + 2 * nc, n))
        op = lambda name, mat: np.concatenate([mat if key == name else np.zeros((Q, sl[key].stop - sl[key].start))
                                               for key in ("u", "V", "w", "s")], axis=1)
        U, PV, DV, Pw, Dw, Ps, Ds = (op("u", np.eye(Q)), op("V", P), op("V", D), op("w", P), op("w", D), op("s", P),
                                     op("s", D))
        ir, R = (1 / rq)[:, None], (wq * rq)[:, None]
        b = [(m * Pw - k * PV) * ir, -k * U - Dw, (DV + m * U) * ir]  # b_r / i, b_theta, b_z
        Kb = sum(f.T @ (R * f) for f in b)
        Kab = sum(f.T @ (R * g) for f, g in zip([U, PV * ir, Pw], b))
        Kw = Kb - reg.mu * (Kab + Kab.T) / 2
        Bt, Bz = reg.Bth(rq)[:, None], reg.Bz(rq)[:, None]
        B2 = Bt**2 + Bz**2
        cr, ct, cz = U + Ds, (PV - m * Ps) * ir, Pw - k * Ps
        ce = (ct * Bz - cz * Bt) / np.sqrt(B2)
        self.K = cr.T @ (R / B2 * cr) + ce.T @ (R / B2 * ce)
        X = np.zeros((n, 2))  # unit eta on the inner (column 0) and on the outer face (column 1)
        G = (rn - r_in) * (r_out - rn) * (rn / r_out) ** abs(m)
        for e, rf in ((0, r_in), (1, r_out)):
            if rf == 0:
                continue
            X[sl["V"].start + (0 if e == 0 else nc - 1), e] = -rf * reg.Bz(rf)
            if self.axis:
                profile = (rn / r_out) ** abs(m)
            else:
                profile = (rn - r_in) / (r_out - r_in) if e == 1 else (r_out - rn) / (r_out - r_in)
            X[sl["w"], e] = reg.Bth(rf) * profile - gauge * k * G
        known = np.zeros(n, dtype=bool)
        known[sl["w"]] = known[sl["s"]] = True
        known[[sl["V"].start, sl["V"].stop - 1]] = True
        free = ~known
        X[free] = -np.linalg.solve(Kw[np.ix_(free, free)], Kw[np.ix_(free, known)] @ X[known])
        self.X, self.Kw, self.s = X, Kw, sl["s"]
        self.cols = (1,) if self.axis else (0, 1)

    def energy(self):
        """2 W [eta, eta] of the static response: the block of H per unit length."""
        return (self.X.T @ self.Kw @ self.X)[np.ix_(self.cols, self.cols)]

    def mass(self):
        """The E x B block [eta, eta] per unit length."""
        free = np.zeros(self.X.shape[0], dtype=bool)
        free[self.s] = True
        free[self.s.stop - 1] = False
        if not self.axis or self.m != 0:
            free[self.s.start] = False
        Y = self.X.copy()
        Y[free] = -np.linalg.solve(self.K[np.ix_(free, free)], self.K[np.ix_(free, ~free)] @ self.X[~free])
        return (Y.T @ self.K @ Y)[np.ix_(self.cols, self.cols)]


# Smooth force-free cylinders lam(r) = lam0 (1 - r^alpha) with a conducting wall at r = 1, zero pressure, one
# harmonic exp[i(m theta + k z)]; units mu0 = rho = 1, Bz = 1 on the axis, the wall radius as length.
#   gamma      growth rate of ideal MHD, ``ideal_growth_rate`` (the test computes it again; 0: stable)
#   static     growth rate of H on the static E x B matrix for infinitely many regions: least
#              W[X] / K[X], W Newcomb's form (``ideal_coefficients`` at g2 = 0) and 2 K = int (X^2 + y0^2) r dr with
#              y0 = -(r (k Bth - m Bz / r) X' - (k Bth + m Bz / r) X) / (r B (k^2 + m^2 / r^2)), the displacement in
#              the surface that makes W least at given X (its static value; ideal MHD takes the y of least
#              W + gamma^2 K, hence static <= gamma)
#   potential  the same for the kinetic matrix: 2 K = int (X^2 + ((r X)')^2 / (m^2 + k^2 r^2)) r dr, the potential
#              flow of thin regions
# static and potential: finite elements of degree 5 on 1200 elements in r, graded at the resonant surface (NumPy;
# the values do not change in the digits given from degree 4 on 600). ``ideal_limits`` gives them again on a
# uniform mesh (2e-9, the digits stored), and the extrapolation of mist2 from 64, 128 and 256 regions and from
# R0 = 1e2, 1e3, 1e4 gives them to 4e-8 (at R0 = 1e3 alone: 1.1e-6, the toroidicity).
IDEAL = {
    "kink": dict(lam0=3.0, alpha=2, m=1, k=-1.4, gamma=0.159710226, static=0.158780319, potential=0.178347443,
                 bracket=(0.1, 0.25)),  # no resonant surface in the plasma
    "internal": dict(lam0=2.0, alpha=2, m=1, k=-0.8, gamma=0.083542284, static=0.083403831, potential=0.088193293,
                     bracket=(0.05, 0.15)),  # m = 1 internal kink, resonant surface at r = 0.8468
    "stable": dict(lam0=1.0, alpha=2, m=2, k=-0.8, gamma=0.0),  # m = 2, resonant surface at mid radius
}


def force_free(lam0, alpha):
    """lam(r) = lam0 (1 - r^alpha) of the smooth force-free cylinders of ``IDEAL``."""
    return lambda r: lam0 * (1 - np.asarray(r, dtype=float) ** alpha)


def smooth_field(lam, r, r0=1e-8):
    """(Bth, Bz) at the radii r (increasing, above r0) of the force-free cylinder curl B = lam(r) B with
    Bz(0) = 1: Psi = r Bth and Bz from Psi' = lam r Bz, Bz' = -lam Psi / r, started at r0 with the series
    Psi = lam(0) r^2 / 2, Bz = 1."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    rhs = lambda x, y: [lam(x) * x * y[1], -lam(x) * y[0] / x]
    sol = integrate.solve_ivp(rhs, (r0, r[-1]), [float(lam(0.0)) * r0**2 / 2, 1.0], t_eval=r, method="DOP853",
                              rtol=1e-12, atol=1e-16)
    return sol.y[0] / r, sol.y[1]


def stepped(lam, edges):
    """The smooth cylinder stepped into Beltrami regions between ``edges`` (0 first, the wall last): mu of a
    region is the mean of lam over its width, the field is continuous on every interface (no current sheet, no
    pressure jump) and Bz = 1 on the axis. Returns the regions (tests/cylinder.Region) and their mu."""
    edges = np.asarray(edges, dtype=float)
    mus = [integrate.fixed_quad(lam, a, b, n=24)[0] / (b - a) for a, b in zip(edges[:-1], edges[1:])]
    regions = [cyl.Region(mus[0], 1.0, 0.0)]
    for mu, r in zip(mus[1:], edges[1:-1]):
        a, s = abs(mu), np.sign(mu)
        A = np.array([[special.jv(0, a * r), special.yv(0, a * r)],
                      [s * special.jv(1, a * r), s * special.yv(1, a * r)]])
        regions.append(cyl.Region(mu, *np.linalg.solve(A, [regions[-1].Bz(r), regions[-1].Bth(r)])))
    return regions, np.array(mus)


def resonant_radius(lam, m, k):
    """The radius in (0, 1) at which F = m Bth / r + k Bz of the smooth cylinder vanishes (the first one)."""
    def F(r):
        bth, bz = smooth_field(lam, r)
        return m * bth / r + k * bz

    r = np.linspace(1e-3, 1.0, 401)
    i = int(np.nonzero(np.diff(np.sign(F(r))))[0][0])
    return optimize.brentq(lambda x: F([x])[0], r[i], r[i + 1], xtol=1e-13)


def centred_edges(N, r_s):
    """Edges of N regions between the axis and the wall at 1, of equal width on each side of the region that
    holds r_s at its middle."""
    j = min(int(N * r_s), N - 1)
    return np.concatenate([r_s * np.arange(j + 1) / (j + 0.5), r_s + (1 - r_s) * (np.arange(j + 1, N + 1) - j - 0.5)
                           / (N - j - 0.5)])


def ideal_coefficients(m, k, g2, r, bth, bz, lam):
    """(P, Q, R) of the radial form of ideal MHD at zero pressure, harmonic exp[i(m theta + k z)], growth rate
    squared g2: with xi = X r_hat + i y (B x r_hat) / B (no displacement along B: it costs inertia and changes no
    field), a = xi x B and y eliminated pointwise,

        2 (W + g2 K) = int (P X'^2 + 2 Q X X' + R X^2) dr,     2 K = int (X^2 + y^2) r dr,
        P = r B^2 (F^2 + g2) / D,   Q = (B^2 F G + g2 (Bz^2 - Bth^2)) / D,
        R = r (F^2 + g2) - 2 lam Bth Bz + B^2 (G^2 + g2) / (r D),
        F = m Bth / r + k Bz,   G = k Bz - m Bth / r,   D = B^2 (k^2 + m^2 / r^2) + g2,

    which at g2 = 0 is Newcomb's form of the force-free screw pinch."""
    B2 = bth**2 + bz**2
    F, G = m * bth / r + k * bz, k * bz - m * bth / r
    D = B2 * (k * k + m * m / r**2) + g2
    return (r * B2 * (F**2 + g2) / D, (B2 * F * G + g2 * (bz**2 - bth**2)) / D,
            r * (F**2 + g2) - 2 * lam * bth * bz + B2 * (G**2 + g2) / (r * D))


def ideal_shoot(lam, m, k, g2, r, r0=1e-3):
    """X at the radii r (increasing, above r0) of the solution of the Euler equation of ``ideal_coefficients``
    that is regular on the axis: X' = (T - Q X) / P, T' = Q X' + R X (T = P X' + Q X needs no derivative of a
    coefficient), integrated together with the equilibrium from r0, where X = r^(|m| - 1). The part of the
    singular solution that the start admits falls as (r0 / r)^(|m| + 1)."""
    r = np.atleast_1d(np.asarray(r, dtype=float))
    am = abs(m)

    def rhs(x, s):
        P, Q, R = ideal_coefficients(m, k, g2, x, s[0] / x, s[1], lam(x))
        dX = (s[3] - Q * s[2]) / P
        return [lam(x) * x * s[1], -lam(x) * s[0] / x, dX, Q * dX + R * s[2]]

    bth, bz = smooth_field(lam, [r0])
    P, Q, _ = ideal_coefficients(m, k, g2, r0, bth[0], bz[0], lam(r0))
    X = r0 ** (am - 1)
    start = [r0 * bth[0], bz[0], X, P * (am - 1) * X / r0 + Q * X]
    return integrate.solve_ivp(rhs, (r0, r[-1]), start, t_eval=r, method="DOP853", rtol=1e-11, atol=1e-30).y[2]


def ideal_growth_rate(lam, m, k, bracket, wall=1.0):
    """Growth rate of ideal MHD at zero pressure in the smooth cylinder with a conducting wall: the gamma in
    ``bracket`` at which the regular solution vanishes on the wall. In units mu0 = rho = 1 with Bz = 1 on the
    axis and the wall radius as length."""
    f = lambda g: ideal_shoot(lam, m, k, g * g, [wall])[0]
    return optimize.brentq(f, *bracket, xtol=1e-13, rtol=1e-12)


def ideal_limits(lam, m, k, elements=150, p=4):
    """Lowest eigenvalue of Newcomb's form W[X] (``ideal_coefficients`` at g2 = 0) of the smooth cylinder on the two
    kinetic energies that the static matrices have for infinitely many regions (``IDEAL``: static, potential), by
    Lagrange elements of degree p on a uniform mesh, X = 0 on the wall and, for |m| != 1, on the axis. Returns
    (static, potential); the growth rate is sqrt(-eigenvalue) where it is negative. A positive eigenvalue on the
    static energy is W > 0 for every X: the cylinder is stable in ideal MHD."""
    x, wx = np.polynomial.legendre.leggauss(p + 2)
    _, val, der = _lagrange(p, x)
    h, n = 1.0 / elements, elements * p + 1
    r = (h * (np.arange(elements)[:, None] + (x + 1) / 2)).reshape(-1)
    w = np.tile(wx * h / 2, elements)
    V, D = np.zeros((r.size, n)), np.zeros((r.size, n))
    for e in range(elements):
        rows, cols = slice(e * (p + 2), (e + 1) * (p + 2)), slice(e * p, e * p + p + 1)
        V[rows, cols], D[rows, cols] = val, der * (2 / h)
    bth, bz = smooth_field(lam, r)
    P, Q, R = ideal_coefficients(m, k, 0.0, r, bth, bz, lam(r))
    form = lambda A, c, B: A.T @ ((w * c)[:, None] * B)
    W = form(D, P, D) + form(D, Q, V) + form(V, Q, D) + form(V, R, V)
    B, q2 = np.hypot(bth, bz), k * k + m * m / r**2
    Y = (-(k * bth - m * bz / r) / (B * q2))[:, None] * D + ((k * bth + m * bz / r) / (r * B * q2))[:, None] * V
    Z = V + r[:, None] * D
    static = form(V, r, V) + form(Y, r, Y)
    potential = form(V, r, V) + form(Z, r / (m * m + (k * r) ** 2), Z)
    keep = slice(0 if abs(m) == 1 else 1, n - 1)
    return tuple(float(linalg.eigh(W[keep, keep], K[keep, keep], eigvals_only=True, subset_by_index=[0, 0])[0])
                 for K in (static, potential))


def stepped_pencil(m, k, edges, regions):
    """(H, M) per unit length on the N - 1 interfaces of the stepped cylinder, without mist2: H from the Bessel
    functions of tests/cylinder.exact_matrix (times the radius: per unit length), M the static E x B matrix, the
    sum of the region blocks of ``Radial1D``."""
    radii = np.asarray(edges, dtype=float)[1:]
    N = len(radii) - 1
    h = np.diag(radii[:-1]) @ cyl.exact_matrix(m, k, radii, regions)[0]
    M = np.zeros((N, N))
    for i, reg in enumerate(regions):
        s = Radial1D(m, k, reg, edges[i], edges[i + 1])
        faces = [j for j in (i - 1, i) if 0 <= j < N]
        block = s.mass() if i == 0 else s.mass()[np.ix_([f - i + 1 for f in faces], [f - i + 1 for f in faces])]
        M[np.ix_(faces, faces)] += block
    return (h + h.T) / 2, M


def regions_of(eq, res, field, change=None, defects=False):
    """The E x B matrices (C, C) of the plasma regions of ``mist2.exb.mass_matrix``, region by region, in the
    columns of ``exb.Region`` (the displacements of the inner face, then of the outer face; axis region: of the
    outer face). change(i, region, psi) -> region: a change of the response before the minimisation. defects:
    the discarded parts of the weights of the regions in place of the matrices."""
    psi = exb.discretisation(res, eq)
    n0 = jnp.asarray(float(res.n0))
    theta, zeta = (np.asarray(x) for x in angles(eq, res)[:2])
    out = []
    for i, region in enumerate(exb.potential(eq, res, psi, n0, res.wall)):
        JB = tuple(None if r is None else field.JB(i, r.reshape(-1), theta, zeta).reshape(r.shape + (3, -1))
                   for r in region.r)
        out.append(exb.region_mass(eq, res, psi, n0, i, region if change is None else change(i, region, psi),
                                   JB)[int(defects)])
    return out


def gradient_added(eq, res, rng, spanned=False, move=True):
    """A ``change`` of ``regions_of``: a -> a + grad(i G) and s -> s - G on the faces, the same displacement in
    another gauge. G = g_l(r) c[l, column] in the window of psi, c random of 0.3 times the largest component of the
    response; g_l = r^|m| (c_0 + c_1 r^2) in the axis region (regular on the axis and in the span of the functions
    of psi of a Zernike element of radius 1), c_0 cos(2 r) + c_1 r^3 elsewhere (the first term is not in the span;
    ``spanned`` drops it). move = False leaves the data of psi as they are: another displacement."""

    def change(i, region, psi):
        mn = psi.window.labels(eq.nfp)
        m, n = mn[:, 0][:, None], (mn[:, 1] + res.n0)[:, None]
        c = 0.3 * max(np.abs(a).max() for a in region.a if a is not None) * rng.standard_normal(
            (2, len(mn), region.data.shape[-1]))
        if spanned and i > 0:
            c[0] = 0.0

        def G(r):
            r = np.asarray(r, dtype=float)[..., None, None]
            if i == 0:
                am = np.abs(m)
                poly = c[0] + c[1] * r**2
                return r**am * poly, am * r ** np.maximum(am - 1, 0) * poly + r**am * 2 * c[1] * r
            return c[0] * np.cos(2 * r) + c[1] * r**3, -2 * c[0] * np.sin(2 * r) + 3 * c[1] * r**2

        a = []
        for r, ar in zip(region.r, region.a):
            if r is None:
                a.append(None)
                continue
            g, dg = G(r)
            a.append(ar + np.stack([dg, -m * g, -n * g], axis=-3))
        faces = (1.0,) if i == 0 else (0.0, 1.0)
        data = region.data - np.stack([G(f)[0] for f in faces]) if move else region.data
        return region._replace(a=tuple(a), data=data)

    return change


def by_harmonic(block, L):
    """(L, f, f) [face, eta] of every harmonic out of a region matrix (f L, f L), and the norm of the entries
    that couple two harmonics over the norm of the matrix."""
    f = block.shape[0] // L
    b = block.reshape(f, L, f, L)
    d = np.arange(L)
    rest = b.copy()
    rest[:, d, :, d] = 0.0
    return b[:, d, :, d], float(np.linalg.norm(rest) / np.linalg.norm(b))


def rigid_shift(eq, res, grid=96):
    """The shift xi = e_x + i e_y of every interface: eta = n.xi = exp(i zeta) (n_R + i n_phi) as coefficients
    (N, L) in the window of ``res`` (n0 = 1)."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    mn = res.labels(eq.nfp)
    basis = np.exp(-1j * (np.outer(np.asarray(theta), mn[:, 0]) + np.outer(np.asarray(zeta), mn[:, 1])))
    v = []
    for a in range(eq.regions - 1):  # interface a is the outer face of region a
        normal = np.asarray(geo.face(eq, a, 1, theta, zeta).normal)
        v.append((np.exp(1j * np.asarray(zeta)) * (normal[:, 0] + 1j * normal[:, 1])) @ basis / len(basis))
    return np.array(v)


def perpendicular_shift(eq, field, grid=64, nodes=24):
    """(int |xi_perp|^2 dV, int |xi|^2 dV) / (2 pi)^2 over the plasma regions for the shift xi = e_x + i e_y:
    |xi|^2 = 2 and |xi . B|^2 = B_R^2 + B_phi^2, with B = (J B^i) e_i / J of ``field``. Gauss rule of ``nodes``
    points in r (in r^2 in the axis region), the angular grid of ``grid`` points."""
    if eq.axisymmetric:
        theta, zeta = 2 * np.pi * np.arange(grid) / grid, np.zeros(grid)
    else:
        theta, zeta = (np.asarray(t) for t in geo.angle_grid(eq.nfp, grid))
    w = geo.wave(eq, theta, zeta)
    x, wx = np.polynomial.legendre.leggauss(nodes)
    perp = total = 0.0
    for i in range(eq.plasma_regions):
        t = (x + 1) / 2
        r, wr = (np.sqrt(t), wx / 4 / np.sqrt(t)) if i == 0 else (t, wx / 2)
        JB = field.JB(i, r, theta, zeta)
        power = geo.radial_power(eq, min(i, 1))
        for k in range(nodes):
            f = np.asarray(geo.frame(eq, w, *geo.coefficients(eq.rz[i], eq.rz[i + 1], power, r[k])))
            J = np.abs(np.asarray(geo.det3(f)))
            B = np.einsum("ip,pix->px", JB[k], f)  # J B in cylindrical components
            total += wr[k] * np.mean(2 * J)
            perp += wr[k] * np.mean(J * (2 - (B[:, 0] ** 2 + B[:, 1] ** 2) / np.sum(B**2, axis=1)))
    return float(perp), float(total)
