"""MRxBalo: growth-rate driver for the interface ballooning equation.

For every requested interface and every starting point (zeta_0, theta_0) of a field line, MRxBalo solves
the interface ballooning equation of ``mist.ballooning`` and writes one growth rate per interface:

    in_mrxbalo.<ext>     input, nine lines (see ``read_input``)
    mrxbalo_grate.<ext>  output, for every (theta_0, zeta_0):  zeta_0, theta_0, nsurf   (1p,2e10.3,i5)
                         then one line per interface:          index, s, growth rate    (i4,1p,2e16.8)

Conventions
  * starting points in degrees; the line is centred on the starting point;
  * the line covers +-xmax in zeta with xmax = pi (2 k_w - 1) / (2 Nfp |iota|), k_w "helical wells";
  * kth selects the mode (1: most unstable);
  * the eigenvalue is extrapolated to zero step by Richardson's scheme (step halved until three successive
    grids agree to ``tole``); IT, POINTS and OK? in the screen table report it;
  * growth rate: +sqrt(-omega^2 tau_A^2) if unstable, -sqrt(omega^2 tau_A^2) if stable, with
    tau_A = R0 sqrt(mu0 rho) / B0. A positive number means unstable;
  * a "surface" is an internal interface (1 ... Nvol-1); s is its normalized toroidal flux;
  * the mode is a surface mode of finite poloidal mode number m (third and following numbers on line 2,
    default 32; with several, the most unstable is reported). On a sharp interface the growth rate keeps
    its m dependence (gamma^2 ~ m |D| when the normal drive D < 0 wins), so m has to be chosen;
  * inertia: incompressible fluid of uniform density rho on both sides of the interface, kinetic energy
    (rho/2) omega^2 int w (c_- + c_+) |A|^2 / (m |grad alpha|); MRxMHD itself has no density, so the growth
    rate is a diagnostic in units of 1/tau_A, while its sign is the sign of the energy;
  * R0 = (Rmax + Rmin)/2 of the plasma boundary, B0 = rms |B| on the innermost interface;
  * the last columns of the screen table are the pressure jump [[p]], the most negative normal drive D on
    the line, m, and lambda, the lowest stiffness per unit area (the eigenvalue used elsewhere in MIST).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eigh_tridiagonal

from . import geometry as geo
from .ballooning import line_bands, line_coefficients
from .io import EquilibriumData, load_equilibrium

TOLE = 1e-3  # relative Richardson error
LMAX = 7  # maximum number of grids
KRICH = 3  # grids used in the extrapolation
RULE = "-" * 136


@dataclass
class MRxBaloInput:
    equilibrium: str  # line 1: equilibrium file
    k_w: int = 10  # line 2: number of helical wells in the integration domain
    kth: int = 1  # line 2: mode label (1: most unstable)
    m: list = field(default_factory=lambda: [32.0])  # line 2, after kth: poloidal mode number(s)
    l_geom_input: bool = True  # line 3
    l_tokamak_input: bool = False  # line 3
    zeta0: list = field(default_factory=lambda: [0.0])  # line 5 (degrees)
    theta0: list = field(default_factory=lambda: [0.0])  # line 7 (degrees)
    surfaces: list = field(default_factory=list)  # line 9: interfaces (empty: all)


def _items(line: str) -> list:
    return line.split("!")[0].replace(",", " ").split()


def read_input(path) -> MRxBaloInput:
    """Read an ``in_mrxbalo`` file. Text after ``!`` is a comment.

        'eq.h5'          equilibrium file, relative to the input file
        10 1 32          k_w, kth, then m (one or more)
        T F              l_geom_input, l_tokamak_input (only T F is implemented)
        2                number of starting toroidal angles
        0.0 60.0         zeta_0 in degrees
        3                number of starting poloidal angles
        0.0 90.0 180.0   theta_0 in degrees
        5                number of surfaces
        1 2 3 4 5        interfaces
    """
    lines = [l for l in Path(path).read_text().splitlines() if _items(l)]
    if len(lines) < 9:
        raise ValueError(f"{path}: an in_mrxbalo file has nine lines")
    flag = lambda t: t.strip(".").upper().startswith("T")
    second = _items(lines[1])
    geom = [flag(t) for t in _items(lines[2])]
    nz, nt, ns = (int(_items(lines[k])[0]) for k in (3, 5, 7))
    return MRxBaloInput(
        equilibrium=_items(lines[0])[0].strip("'\""),
        k_w=int(second[0]),
        kth=int(second[1]),
        m=[float(t) for t in second[2:]] or [32.0],
        l_geom_input=geom[0],
        l_tokamak_input=geom[1] if len(geom) > 1 else False,
        zeta0=[float(t) for t in _items(lines[4])[:nz]],
        theta0=[float(t) for t in _items(lines[6])[:nt]],
        surfaces=[int(t) for t in _items(lines[8])[:ns]],
    )


def write_input(path, inp: MRxBaloInput):
    """Write ``inp`` as an ``in_mrxbalo`` file."""
    tf = lambda b: "T" if b else "F"
    num = lambda v: " ".join(f"{x:g}" for x in v)
    Path(path).write_text(
        f"'{inp.equilibrium}'\n{inp.k_w} {inp.kth} {num(inp.m)}\n{tf(inp.l_geom_input)} {tf(inp.l_tokamak_input)}\n"
        f"{len(inp.zeta0)}\n{num(inp.zeta0)}\n{len(inp.theta0)}\n{num(inp.theta0)}\n"
        f"{len(inp.surfaces)}\n{' '.join(str(s) for s in inp.surfaces)}\n"
    )


def rotational_transform(eq: EquilibriumData, interface: int, periods: float = 240.0) -> float:
    """iota = <d theta / d zeta> of the minus-side field on an interface: least-squares slope of theta(zeta)
    on one long field line (the periodic part of theta, which is not a straight-field-line angle, then
    contributes at second order in 1/length instead of first)."""
    c = line_coefficients(eq, interface, 0.0, 0.0, periods, 32)
    return float(np.polyfit(np.asarray(c.zeta), np.asarray(c.theta), 1)[0])


def normalization(eq: EquilibriumData, grid: int = 64):
    """(R0, B0): R0 = (Rmax + Rmin)/2 of the boundary, B0 = rms |B| on the innermost interface (area weighted)."""
    th, ze = geo.angle_grid(eq.nfp, grid)
    R = np.real(np.asarray(geo.wave(eq, th, ze) @ (eq.rz[-1][:, 0] - 1j * eq.rz[-1][:, 1])))
    f = geo.face(eq, 0, 1, th, ze)
    return float((R.max() + R.min()) / 2), float(np.sqrt(np.sum(f.da * f.B2) / np.sum(f.da)))


def _lowest(diag, upper, mass, kth):
    """kth lowest eigenvalue of the Hermitian tridiagonal pencil on the interior nodes (A = 0 at the ends).

    A diagonal unitary change of basis makes the off-diagonal real, so only its modulus enters."""
    d, e, n = np.asarray(diag)[1:-1], np.abs(np.asarray(upper))[1:-1], np.asarray(mass)[1:-1]
    r = 1 / np.sqrt(n)
    vals = eigh_tridiagonal(d * r * r, e * r[:-1] * r[1:], select="i", select_range=(0, kth - 1),
                            eigvals_only=True)
    return float(vals[kth - 1])


def _neville(x, y):
    """Polynomial extrapolation to x = 0 with the error estimate of Numerical Recipes' polint."""
    c, d = list(y), list(y)
    val = y[-1]
    err = 0.0
    ns = len(x) - 1
    for k in range(1, len(x)):
        for i in range(len(x) - k):
            w = (c[i + 1] - d[i]) / (x[i] - x[i + k])
            d[i], c[i] = x[i + k] * w, x[i] * w
        ns -= 1
        err = d[ns]
        val += err
    return val, abs(err)


@dataclass
class LineResult:
    grate: float  # +sqrt(-omega^2 tau_A^2) unstable, -sqrt(omega^2 tau_A^2) stable
    omega2: float  # omega^2 tau_A^2 (extrapolated)
    stiffness: float  # lowest lambda (stiffness per unit area, extrapolated)
    m: float
    iterations: int
    points: int  # nodes of the finest grid
    xmax: float  # half length of the line in zeta (radians)
    ok: bool
    drive_min: float  # most negative D = [[n.(B.grad)B]] on the line


class Runner:
    """Growth rates on field lines of one equilibrium (compiled line operators are reused between lines)."""

    def __init__(self, eq: EquilibriumData, k_w: int = 10, kth: int = 1, points0: int = 24, tole: float = TOLE,
                 lmax: int = LMAX, beltrami: bool = True, neighbours: str = "fixed", divergence: bool = True):
        self.eq, self.k_w, self.kth, self.points0, self.tole, self.lmax = eq, k_w, kth, points0, tole, lmax
        self.model = (beltrami, neighbours, divergence)
        self.R0, self.B0 = normalization(eq)
        self.scale = (self.R0 / self.B0) ** 2  # tau_A^2 for mu0 = rho = 1
        self._iota, self._fn = {}, {}

    def iota(self, interface: int) -> float:
        if interface not in self._iota:
            self._iota[interface] = rotational_transform(self.eq, interface)
        return self._iota[interface]

    def xmax(self, interface: int) -> float:
        return math.pi * (2 * self.k_w - 1) / (2 * self.eq.nfp * abs(self.iota(interface)))

    def _bands(self, interface: int, level: int):
        key = (interface, level)
        if key not in self._fn:
            periods = 2 * self.xmax(interface) / (2 * math.pi / self.eq.nfp)
            ppp = self.points0 * 2**level

            def f(theta0, zeta0, m):
                c = line_coefficients(self.eq, interface, theta0, zeta0, periods, ppp)
                d, e, inertia = line_bands(c, m, *self.model, mass="inertia")
                _, _, area = line_bands(c, m, *self.model, mass="area")
                return d, e, inertia, area, jnp.min(c.drive)

            self._fn[key] = jax.jit(f)
        return self._fn[key]

    def line(self, interface: int, m: float, theta0_deg: float, zeta0_deg: float) -> LineResult:
        """Richardson-extrapolated growth rate on the line through (theta0, zeta0) (degrees) for one m."""
        th, ze = math.radians(theta0_deg), math.radians(zeta0_deg)
        hv, om, st = [], [], []
        ok, it, npts, dmin = False, 0, 0, 0.0
        o2 = s2 = float("nan")
        for level in range(self.lmax):
            d, e, inertia, area, dmin = self._bands(interface, level)(th, ze, float(m))
            hv.append(0.25**level)  # second-order discretization: the error is a series in h^2
            om.append(_lowest(d, e, inertia, self.kth) * self.scale)
            st.append(_lowest(d, e, area, self.kth))
            it, npts = level + 1, int(d.shape[0])
            o2, s2 = om[-1], st[-1]
            if it >= KRICH:
                o2, err = _neville(hv[-KRICH:], om[-KRICH:])
                s2, _ = _neville(hv[-KRICH:], st[-KRICH:])
                # relative error test; the floor keeps a marginal mode (omega^2 -> 0) from never converging
                if err < self.tole * max(abs(o2), 1e-4):
                    ok = True
                    break
        grate = math.sqrt(-o2) if o2 < 0 else -math.sqrt(o2)
        return LineResult(grate, o2, s2, float(m), it, npts, self.xmax(interface), ok, float(dmin))

    def best(self, interface: int, ms, theta0_deg: float, zeta0_deg: float) -> LineResult:
        """Most unstable of the requested m on one line."""
        return max((self.line(interface, m, theta0_deg, zeta0_deg) for m in ms), key=lambda r: r.grate)


def flux_label(eq: EquilibriumData, interface: int) -> float:
    """Normalized toroidal flux enclosed by an interface."""
    tf = eq.meta.get("tflux")
    edge = eq.plasma_regions  # normalize by the toroidal flux inside the plasma boundary
    if tf is None or len(tf) < edge:
        return interface / edge
    return float(tf[interface - 1] / tf[edge - 1])


def run(inp: MRxBaloInput | str, outdir=".", screen: bool = True, base=None, ext: str | None = None, **model) -> dict:
    """Run an MRxBalo scan; writes ``mrxbalo_grate.<ext>`` in ``outdir`` and returns all results.

    inp: a ``MRxBaloInput`` or the path of an ``in_mrxbalo`` file. base: directory the equilibrium path is
    relative to (default: the directory of the input file). model: ``beltrami``, ``neighbours``,
    ``divergence``, ``points0``, ``tole``, ``lmax`` passed to ``Runner``.
    """
    if not isinstance(inp, MRxBaloInput):
        base = base or Path(inp).resolve().parent
        ext = ext or (Path(inp).name.split(".", 1)[1] if "." in Path(inp).name else None)
        inp = read_input(inp)
    if not inp.l_geom_input:
        raise NotImplementedError("only geometric starting points (l_geom_input = T) are implemented")
    path = Path(inp.equilibrium)
    if not path.is_absolute():
        path = Path(base or ".") / path
    eq = load_equilibrium(str(path))
    ext = ext or path.stem
    surfaces = [j for j in (inp.surfaces or range(1, eq.regions)) if 1 <= j < eq.regions]
    r = Runner(eq, inp.k_w, inp.kth, **model)
    p = np.asarray(eq.pressure)
    semi = 180.0 / eq.nfp
    say = print if screen else (lambda *a, **k: None)
    say(f"MRXBALO: INTERFACE BALLOONING GROWTH RATES    equilibrium: {path}")
    say(f"Nfp = {eq.nfp}  interfaces = {eq.regions - 1}  k_w = {inp.k_w}  kth = {inp.kth}  m = {inp.m}  "
        f"R0 = {r.R0:.5f}  B0 = {r.B0:.5f}  tau_A = R0/B0 = {r.R0 / r.B0:.5f}  (mu0 = rho = 1)")
    out = Path(outdir) / f"mrxbalo_grate.{ext}"
    rows = []
    with open(out, "w") as fh:
        for t0 in inp.theta0:
            for z0 in inp.zeta0:
                z0m, t0m = z0 % 360.0, t0 % 360.0
                tsymm = 0 if (t0m == 0 and z0m % semi == 0) else 1  # 0: the line starts on a symmetry point
                say(RULE)
                say("   NS     FLUX-s      ZT_0        TH_0       GR. RATE    IT  POINTS       XMAX   OK?  SYMM"
                    "     [[P]]       D_MIN         M      LAMBDA")
                say(RULE)
                fh.write(f"{z0m:10.3E}{t0m:10.3E}{len(surfaces):5d}\n")
                for j in surfaces:
                    b = r.best(j, inp.m, t0m, z0m)
                    s = flux_label(eq, j)
                    fh.write(f"{j:4d}{s:16.8E}{b.grate:16.8E}\n")
                    say(f"{j:5d}  {s:10.2E}{z0m:10.2E}  {t0m:10.2E}  {b.grate:12.4E}   {b.iterations:2d}  "
                        f"{b.points:6d}   {b.xmax:10.2E}  {'T' if b.ok else 'F'}   {tsymm:2d}  "
                        f"{p[j] - p[j - 1]:10.2E}  {b.drive_min:10.2E}  {b.m:8g}  {b.stiffness:10.2E}")
                    rows.append(dict(interface=j, s=s, zeta0=z0m, theta0=t0m, tsymm=tsymm,
                                     pressure_jump=float(p[j] - p[j - 1]), **b.__dict__))
    say(RULE)
    say(f"wrote {out}")
    return dict(file=str(out), R0=r.R0, B0=r.B0, iota={j: r.iota(j) for j in surfaces}, rows=rows)


def read_grate(path) -> list:
    """Read a ``mrxbalo_grate`` file: list of dict(zeta0, theta0, surface, s, grate)."""
    tok = Path(path).read_text().split()
    out, k = [], 0
    while k < len(tok):
        z0, t0, n = float(tok[k]), float(tok[k + 1]), int(tok[k + 2])
        k += 3
        for _ in range(n):
            out.append(dict(zeta0=z0, theta0=t0, surface=int(tok[k]), s=float(tok[k + 1]), grate=float(tok[k + 2])))
            k += 3
    return out
