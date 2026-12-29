"""Exact linear response of a multi-region cylindrical stepped-pressure equilibrium (test reference).

Nothing here uses MIST except ``from_arrays`` to hand the equilibrium to the code under test.

Right-handed (r, theta, z), mu0 = 1. Region i is Beltrami, curl B = mu B:
    mu != 0:  B_z = c1 J0(|mu| r) + c2 Y0(|mu| r),  B_theta = sign(mu) (c1 J1 + c2 Y1)
    mu  = 0:  B_z = c1,                              B_theta = c2 / r.
Perturbation exp[i(m theta + k z)] (Chandrasekhar-Kendall): b = mu curl(psi z) + curl curl(psi z) with
(lap + mu^2) psi = 0, psi = f(r) exp[i(m theta + k z)]:
    b_r = i (mu m f / r + k f'),  b_theta = -mu f' - (m k / r) f,  b_z = (mu^2 - k^2) f,
    f = I_m, K_m (q r) for q^2 = k^2 - mu^2 > 0, else J_m, Y_m (sqrt(-q^2) r).
Interface condition b_r = i F eta, F = m B_theta / r + k B_z; wall: b_r = 0.
Energy Hessian per unit area:  h eta = [[B.b]] + [[n.(B.grad)B]] eta,  n.(B.grad)B = -B_theta^2 / r,
[[f]] = outer - inner; lambda < 0 is unstable.

Torus embedding R = R0 + r cos(theta), Z = +-r sin(theta), phi = zeta. For Z = +r sin(theta) the
coordinates (r, theta, zeta) are left-handed (Jacobian < 0), z = -R0 zeta and k = -n / R0 for
exp[i(m theta + n zeta)]; for Z = -r sin(theta) (``mirror``, the orientation of the NCSX SPECTRE runs)
the Jacobian is positive, z = +R0 zeta and k = +n / R0.
"""
import numpy as np
from scipy import optimize
from scipy import special as sp

from mist.io import from_arrays


class Region:
    def __init__(self, mu, c1, c2=0.0):
        self.mu, self.c1, self.c2 = float(mu), float(c1), float(c2)

    def Bth(self, r):
        if self.mu == 0:
            return self.c2 / r
        a = abs(self.mu)
        return np.sign(self.mu) * (self.c1 * sp.jv(1, a * r) + self.c2 * sp.yv(1, a * r))

    def Bz(self, r):
        if self.mu == 0:
            return self.c1 + 0 * r
        a = abs(self.mu)
        return self.c1 * sp.jv(0, a * r) + self.c2 * sp.yv(0, a * r)


def _basis(m, k, mu):
    """Two radial solutions (f, f') of f'' + f'/r - m^2 f/r^2 + (mu^2 - k^2) f = 0; the first is regular."""
    q2 = k * k - mu * mu
    am = abs(m)
    if q2 > 0:
        q = np.sqrt(q2)
        return [(lambda r: sp.iv(am, q * r), lambda r: q * sp.ivp(am, q * r)),
                (lambda r: sp.kv(am, q * r), lambda r: q * sp.kvp(am, q * r))]
    b = np.sqrt(-q2)
    return [(lambda r: sp.jv(am, b * r), lambda r: b * sp.jvp(am, b * r)),
            (lambda r: sp.yv(am, b * r), lambda r: b * sp.yvp(am, b * r))]


def region_response(m, k, reg, r_in, r_out, axis):
    """T[face, eta]: B.b on face (0 inner, 1 outer) per unit normal displacement of (inner, outer) face."""
    mu = reg.mu
    fs = _basis(m, k, mu)
    G = lambda f, r: mu * m * f[0](r) / r + k * f[1](r)  # b_r = i G
    Bb = lambda f, r: reg.Bth(r) * (-mu * f[1](r) - m * k / r * f[0](r)) + reg.Bz(r) * (mu * mu - k * k) * f[0](r)
    F = lambda r: m * reg.Bth(r) / r + k * reg.Bz(r)
    T = np.zeros((2, 2))
    if axis:
        T[1, 1] = F(r_out) / G(fs[0], r_out) * Bb(fs[0], r_out)
        return T
    A = np.array([[G(fs[0], r_in), G(fs[1], r_in)], [G(fs[0], r_out), G(fs[1], r_out)]])
    C = np.linalg.solve(A, np.diag([F(r_in), F(r_out)]))  # columns: eta_in, eta_out
    for face, r in enumerate((r_in, r_out)):
        T[face] = Bb(fs[0], r) * C[0] + Bb(fs[1], r) * C[1]
    return T


def exact_matrix(m, k, radii, regions):
    """(h, D): N x N Hessian per unit area (row = interface where the traction is taken) and its drive.

    radii: the N interface radii followed by the wall radius; regions: the N + 1 regions, axis first.
    """
    N = len(radii) - 1
    rr = np.concatenate([[0.0], radii])
    h = np.zeros((N, N))
    D = np.zeros(N)
    for i, reg in enumerate(regions):
        T = region_response(m, k, reg, rr[i], rr[i + 1], axis=(i == 0))
        faces = (i - 1, i)  # interface index (0-based) of the inner and outer face; -1 axis, N wall
        for a, fa in enumerate(faces):
            if not 0 <= fa < N:
                continue
            for b, fb in enumerate(faces):
                if 0 <= fb < N:
                    h[fa, fb] += (1.0 if a == 0 else -1.0) * T[a, b]  # inner face of a region is the + side
    for j in range(N):
        a = radii[j]
        D[j] = -(regions[j + 1].Bth(a) ** 2 - regions[j].Bth(a) ** 2) / a
    return h + np.diag(D), D


def resistive_wall_rate(m, k, radii, regions, r_w):
    """gamma mu0 sigma d of the wall mode exp[i(m theta + k z)] for a thin resistive wall at r = r_w.

    radii: the N interface radii (the last is the plasma boundary) and the radius b of a perfectly
    conducting wall; regions: N + 1 regions, the last one vacuum (mu = 0); radii[N - 1] < r_w < b.
    In vacuum b = grad(phi), phi = i k f. With b_r(r_w) = i g the thin-wall condition (Ohm and Faraday)
    is gamma b_r = (m^2 / r_w^2 + k^2) [[phi]] / (sigma d), and the plasma is in quasi-static balance,
    h eta + t g = 0 with h the Hessian for a perfectly conducting wall at r_w.
    """
    N = len(radii) - 1
    a, b = radii[N - 1], radii[N]
    vac = regions[N]
    assert vac.mu == 0 and a < r_w < b
    fs = _basis(m, k, 0.0)
    G = lambda f, r: k * f[1](r)  # b_r = i G
    Bb = lambda f, r: vac.Bth(r) * (-m * k / r * f[0](r)) - vac.Bz(r) * k * k * f[0](r)
    F = m * vac.Bth(a) / a + k * vac.Bz(a)
    A = np.array([[G(fs[0], a), G(fs[1], a)], [G(fs[0], r_w), G(fs[1], r_w)]])
    C = np.linalg.solve(A, np.diag([F, 1.0]))  # columns: eta_N, g
    phi_in = fs[0][0](r_w) * C[0] + fs[1][0](r_w) * C[1]  # phi / (i k) just inside the wall
    t = Bb(fs[0], a) * C[0, 1] + Bb(fs[1], a) * C[1, 1]  # B.b on the plasma boundary per unit g
    A = np.array([[G(fs[0], r_w), G(fs[1], r_w)], [G(fs[0], b), G(fs[1], b)]])
    c = np.linalg.solve(A, np.array([1.0, 0.0]))
    phi_out = fs[0][0](r_w) * c[0] + fs[1][0](r_w) * c[1]
    h = exact_matrix(m, k, np.concatenate([radii[:N], [r_w]]), regions)[0]
    eta_N = -np.linalg.inv(h)[N - 1, N - 1] * t  # displacement of the plasma boundary per unit g
    return (m * m / r_w**2 + k * k) * k * (phi_out - phi_in[1] - phi_in[0] * eta_N)


def minimum_over_k(m, radii, regions, interface=None, samples=4000):
    """Lowest stiffness over the axial wavenumber k at fixed m.

    interface = j (0-based): interface j alone, the others and the wall held fixed (diagonal element).
    interface = None: all interfaces free (lowest eigenvalue of the coupled matrix).
    """

    def f(k):
        with np.errstate(all="ignore"):
            try:
                h = exact_matrix(m, k, radii, regions)[0]
                v = np.linalg.eigvals(h).real.min() if interface is None else h[interface, interface]
            except np.linalg.LinAlgError:
                return np.inf
        return float(v) if np.isfinite(v) else np.inf

    ks = np.linspace(-0.9 * m - 3, 0.9 * m + 3, samples)
    vals = np.array([f(k) for k in ks])
    i = int(vals.argmin())
    r = optimize.minimize_scalar(f, bounds=(ks[max(i - 1, 0)], ks[min(i + 1, len(ks) - 1)]), method="bounded",
                                 options=dict(xatol=1e-10))
    return min(float(r.fun), float(vals.min()))


def torus_equilibrium(radii, regions, R0, nfp, mirror=False, free=False):
    """The cylinder as a torus of major radius R0 (aspect ratio R0 / radii[-1]) in the MIST layout.

    free=True marks the outermost region (which must have mu = 0) as the vacuum region of a free-boundary
    equilibrium and radii[-1] as its computational boundary.
    """
    sgn = -1.0 if mirror else 1.0
    R = len(regions)
    rr = np.concatenate([[0.0], radii])
    rz = np.zeros((R + 1, 2, 4))
    rz[:, 0, 0] = R0
    rz[:, 1, 0] = rr  # Rbc(m=1): R = R0 + r cos(theta)
    rz[:, 1, 3] = sgn * rr  # Zbs(m=1): Z = +-r sin(theta)
    bc = np.zeros((R, 2, 2, 4))
    for i, reg in enumerate(regions):
        for side in (0, 1):
            r = max(rr[i + side], 1e-3 * rr[1])
            bc[i, side, 0, 0] = r * reg.Bth(r)  # covariant B_theta = B.e_theta
            bc[i, side, 0, 2] = -sgn * R0 * reg.Bz(r)  # covariant B_zeta = R B_phi, B_phi = -+B_z
    p = np.zeros(R)
    for i in range(R - 2, -1, -1):
        a = rr[i + 1]
        b2 = lambda g: g.Bth(a) ** 2 + g.Bz(a) ** 2
        p[i] = p[i + 1] + (b2(regions[i + 1]) - b2(regions[i])) / 2
    return from_arrays(rz, bc, [g.mu for g in regions], p, nfp, (0, 1), (0, 0), free=free)
