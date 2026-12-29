"""Mode structure of the free-boundary cases: plasma, vacuum region and wall (GPU job).

    python examples/free_boundary/plot_mode_structure.py [--rwm] [cases]

For the lowest mode of each case (conducting wall on the computational boundary), in figures/; with --rwm
for the wall mode of largest rate with a thin resistive wall at RESISTIVE_WALL of the vacuum region
(files <case>_rwm_*.pdf):

  <case>_radial.pdf    harmonics of the interface displacement eta_mn against the interface, and of the
                       perturbed normal flux (J b^r)_mn through every region out to the wall;
  <case>_bnormal.pdf   perturbed normal field b.n over the poloidal cross-section at two toroidal angles;
  <case>_poincare.pdf  Poincare plot of B and of B + eps b (SPECTRE cases; the equilibrium field inside
                       the regions is evaluated with SPECTRE's post-processing from the vector potential).

The eigenvector holds only the normal displacement of the interfaces. Between the interfaces the mode is
the perturbed field b, computed by mist.fields.mode_fields.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline

import mist as mx
from mist import geometry as geo
from mist.fields import mode_fields
from mist.wall import resistive_wall

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from examples.free_boundary.rwm_scan import CASES, load  # noqa: E402

# Serif publication styling: large legible labels, light grid, boxed legends.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 10.5,
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 10.0,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#e2e2e2",
    "grid.linewidth": 0.65,
    "grid.linestyle": "-",
    "lines.linewidth": 1.65,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.top": False,
    "ytick.right": False,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#444444",
    "legend.framealpha": 1.0,
    "legend.fancybox": False,
})
GREEN, NAVY, PURPLE, GOLD, ORANGE, CORAL, CRIMSON = "#1e8449", "#1f618d", "#7d3c98", "#d97706", "#e67e22", "#e74c3c", "#a93226"
GREY, ZERO_LINE, WALL = "#666666", "#555555", "#111111"
HARMONIC_COLORS = [CRIMSON, NAVY, GREEN, ORANGE, PURPLE, GREY]
HARMONIC_STYLES = ["-", "--", "-.", (0, (4, 1.5, 1, 1.5)), ":", (0, (1, 1))]
REGION_COLORS = [NAVY, ORANGE, GREEN, CRIMSON, PURPLE, GOLD, GREY, CORAL, "#117a65", "#2e4053"]
CAPTIONS = {}


def style_axes(ax, grid=True):
    ax.set_axisbelow(True)
    ax.tick_params(length=3.5, width=0.8)
    ax.grid(grid)


def tag(ax, letter):
    ax.text(0.0, 1.025, letter, transform=ax.transAxes, fontweight="bold", fontsize=12.0, va="bottom", ha="left")


def legend(ax, **kw):
    leg = ax.legend(handlelength=1.6, labelspacing=0.22, borderpad=0.35, columnspacing=0.8, **kw)
    leg.get_frame().set_linewidth(0.75)
    return leg


def save(fig, name, caption):
    fig.savefig(FIG / f"{name}.pdf", dpi=300)
    plt.close(fig)
    CAPTIONS[name] = caption


def write_captions():
    """Merge the captions of this run into figures/captions.txt: one entry per figure, whatever was run."""
    path = FIG / "captions.txt"
    entries = {}
    if path.exists():
        for block in path.read_text().split("\n\n"):
            name, sep, text = block.strip().partition(": ")
            if sep:
                entries[name] = text
    entries.update({name: text.replace("$", "") for name, text in CAPTIONS.items()})
    path.write_text("".join(f"{name}: {text}\n\n" for name, text in entries.items()))


WINDOW = {"cylinder": 0, "w7x_vacuum": 0, "tokamak": 0}  # index into CASES[case]
EPS = {"w7x_vacuum": 1e-2, "tokamak": 1e-2}  # max |eps b^r / B^zeta| of the Poincare plot (r per radian)
TURNS = {"w7x_vacuum": 300, "tokamak": 400}
NHARM = 6
RESISTIVE_WALL = 0.5
FIG = HERE / "figures"


def surface_pts(eq, i, r, theta, zeta):
    """R, Z at points (r, theta, zeta) of region i (arrays of one shape)."""
    r, theta, zeta = (np.asarray(a, float).ravel() for a in np.broadcast_arrays(r, theta, zeta))
    power = np.asarray(geo.radial_power(eq, i))
    inner, outer = np.asarray(eq.rz[i]), np.asarray(eq.rz[i + 1])
    c = inner[None] + (r[:, None] ** power[None, :])[..., None] * (outer - inner)[None]
    arg = theta[:, None] * eq.m_np[None, :] - zeta[:, None] * eq.n_np[None, :]
    cs, sn = np.cos(arg), np.sin(arg)
    return (c[..., 0] * cs + c[..., 1] * sn).sum(1), (c[..., 2] * cs + c[..., 3] * sn).sum(1)


def outline(ax, eq, zeta0, wall=1.0, rwall=None):
    th = np.linspace(0, 2 * np.pi, 400)
    N = eq.interfaces
    style_axes(ax, grid=False)
    if rwall is not None:
        R, Z = surface_pts(eq, N, rwall, th, zeta0)
        ax.plot(R, Z, color=ORANGE, lw=1.8, ls="--")
    for j in range(1, N + 1):
        R, Z = surface_pts(eq, j - 1, 1.0, th, zeta0)
        ax.plot(R, Z, color=WALL, lw=1.1 if j == N else 0.4)
    R, Z = surface_pts(eq, N, wall, th, zeta0)
    ax.plot(R, Z, color=WALL, lw=2.2)
    ax.set_aspect("equal"), ax.set_xlabel(r"$R$"), ax.set_ylabel(r"$Z$")


def harmonic_label(mn, l):
    return f"({mn[l, 0]}, {mn[l, 1]})"


def plot_radial(case, eq, mn, eta, fields, label, tag_="", rwall=None):
    N, L = eq.interfaces, len(mn)
    e = eta.reshape(N, L)
    e = e * np.exp(-1j * np.angle(e.ravel()[np.argmax(np.abs(e))]))  # the displacement is 90 degrees from the wall flux
    e = e / np.abs(e).max()
    top = np.argsort(-np.abs(e).max(0))[:NHARM]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    style_axes(a), style_axes(b)
    x = np.arange(0, N + 2)
    a.axhline(0, color=ZERO_LINE, lw=0.75, zorder=1)
    a.axvline(N, color="#888888", ls=":", lw=0.75, zorder=1), a.axvline(N + 1, color=WALL, lw=2.0)
    for k, l in enumerate(top):
        a.plot(x, np.r_[0, np.real(e[:, l]), 0], marker="o", ms=3.8, ls=HARMONIC_STYLES[k], color=HARMONIC_COLORS[k],
               label=harmonic_label(mn, l), zorder=4)
    step = max(1, (N + 1) // 6)
    ticks = [j for j in range(0, N, step)] + [N, N + 1]
    a.set_xticks(ticks), a.set_xticklabels(["axis" if j == 0 else "PB" if j == N else "wall" if j == N + 1 else str(j) for j in ticks])
    a.set_xlabel("interface"), a.set_ylabel(r"$\eta_{mn} / \max|\eta|$")
    legend(a, loc="best", title=r"$(m, n)$", title_fontsize=8.6)
    tag(a, "(a)")
    scale = max(np.abs(f.P[:, top]).max() for f in fields)
    seen = set()
    for k, l in enumerate(top):
        for f in fields:
            b.plot(f.region + f.r, np.abs(f.P[:, l]) / scale, ls=HARMONIC_STYLES[k], color=HARMONIC_COLORS[k],
                   label=None if l in seen else harmonic_label(mn, l), zorder=4)
            seen.add(l)
    for j in range(1, N + 1):
        b.axvline(j, color="#888888", ls=":", lw=1.1 if j == N else 0.6, zorder=1)
    b.axvline(fields[-1].region + fields[-1].r[-1], color=WALL, lw=2.0)
    if rwall is not None:
        b.axvline(N + rwall, color=ORANGE, lw=1.8, ls="--")
    b.set_yscale("log"), b.set_ylim(1e-4, 2.0)
    b.set_xlabel(r"region index $+\ s$"), b.set_ylabel(r"$|(J b^s)_{mn}|$ / max")
    tag(b, "(b)")
    save(fig, f"{case}{tag_}_radial", f"{case}: {label}. (a) Harmonics (m, n) of the normal displacement of the interfaces "
         "(PB: plasma boundary). (b) Harmonics of the perturbed normal flux through the regions and the vacuum; dotted: "
         "interfaces, black: conducting wall" + (", orange dashed: resistive wall." if rwall is not None else "."))


def normal_field(eq, f, mn, theta, zeta0):
    """b.n on the (node, theta) mesh of one region, with its R, Z."""
    ze = np.full_like(theta, zeta0)
    w = geo.wave(eq, theta, ze)
    phase = np.exp(1j * (np.outer(theta, mn[:, 0]) + zeta0 * mn[None, :, 1]))
    inner, outer, power = eq.rz[f.region], eq.rz[f.region + 1], geo.radial_power(eq, f.region)
    R, Z, val = [], [], []
    for k, r in enumerate(f.r):
        c, dc = geo.coefficients(inner, outer, power, float(r))
        fr = np.asarray(geo.frame(eq, w, c, dc))
        da = np.linalg.norm(np.cross(fr[:, 1], fr[:, 2]), axis=1)
        sJ = np.sign(np.asarray(geo.det3(jnp.asarray(fr))))
        Rk, Zk = surface_pts(eq, f.region, r, theta, zeta0)
        R.append(Rk), Z.append(Zk), val.append(sJ * np.real(phase @ f.P[k]) / da)
    return np.array(R), np.array(Z), np.array(val)


def plot_bnormal(case, eq, mn, fields, label, tag_="", rwall=None):
    th = np.linspace(0, 2 * np.pi, 241)
    zetas = (0.0, np.pi / eq.nfp)
    data = [[normal_field(eq, f, mn, th, z) for f in fields] for z in zetas]
    vmax = np.percentile(np.abs(np.concatenate([d[2].ravel() for row in data for d in row])), 99.5)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), constrained_layout=True)
    for ax, z, row, letter in zip(axs, zetas, data, ("(a)", "(b)")):
        for R, Z, v in row:
            im = ax.pcolormesh(R, Z, v / vmax, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        outline(ax, eq, z, rwall=rwall)
        ax.set_title(r"$\zeta = 0$" if z == 0 else r"$\zeta = \pi / N_{\mathrm{fp}}$")
        tag(ax, letter)
    cb = fig.colorbar(im, ax=axs, location="bottom", shrink=0.6, aspect=32, pad=0.03)
    cb.set_label(r"$\mathbf{b}\cdot\mathbf{n}$ / max")
    cb.ax.tick_params(length=3.0, width=0.8)
    save(fig, f"{case}{tag_}_bnormal", f"{case}: {label}. Perturbed normal field over the poloidal cross-section at two "
         "toroidal angles; thin lines: interfaces, medium: plasma boundary, thick: conducting wall"
         + (", orange dashed: resistive wall." if rwall is not None else "."))


def equilibrium_harmonics(path, eq, i, rf, T, Zn, Mk, Nk):
    """Harmonics exp[i(m theta + n zeta)] of J B^r, J B^theta, J B^zeta (J for the coordinate r) on rf."""
    from spectre.postprocess import SPECTREout

    out = SPECTREout(str(path))
    th = 2 * np.pi * np.arange(T) / T
    ze = 2 * np.pi * np.arange(Zn) / (Zn * eq.nfp)
    s = 2 * rf - 1
    G = out.get_field_contrav(i, s, th, ze) * out.get_jacobian(i, s, th, ze)[None]
    G = G * np.array([1.0, 2.0, 2.0])[:, None, None, None]  # J_r = 2 J_s, B^r = B^s / 2
    F = np.fft.fft2(G, axes=(2, 3)) / (T * Zn)
    m = np.arange(-Mk, Mk + 1)
    n = np.arange(-Nk, Nk + 1)
    mm, nn = (a.ravel() for a in np.meshgrid(m, n, indexing="ij"))
    return F[:, :, mm % T, nn % Zn].transpose(1, 0, 2), mm, nn * eq.nfp  # (K, 3, Me)


def poincare(case, eq, path, mn, fields, label, res, tag_="", rwall=None):
    Kf, T = 49, 64
    ntor = int(np.abs(eq.n_np).max() // eq.nfp)
    Nk = 0 if ntor == 0 else 2 * ntor + 2
    Zn = 1 if ntor == 0 else 4 * Nk
    Mk = 24
    R = eq.regions
    lo = np.array([res.cut] + [0.0] * (R - 1))
    hi = np.ones(R)
    eqc, pc = [], []
    for reg in range(R):
        segs = [f for f in fields if f.region == reg]  # two for a vacuum region split by a resistive wall
        rf = np.linspace(lo[reg], hi[reg], Kf)
        c, me, ne = equilibrium_harmonics(path, eq, reg, rf, T, Zn, Mk, Nk)
        eqc.append(c)
        pert = np.zeros((Kf, 3, len(mn)), complex)
        for f in segs:
            sel = (rf >= f.r[0] - 1e-12) & (rf <= f.r[-1] + 1e-12)
            pert[sel] = np.stack([CubicSpline(f.r, a)(rf[sel]) for a in (f.P, f.Jbt, f.Jbz)], axis=1)
        pc.append(pert)
    eqc, pc = jnp.asarray(np.array(eqc)), jnp.asarray(np.array(pc))
    bz = float(np.median(np.abs(np.asarray(eqc)[:, :, 2, :]).max(-1)))
    eps_full = EPS[case] * bz / float(np.abs(np.asarray(pc)[:, :, 0, :]).sum(-1).max())
    me, ne = jnp.asarray(me, float), jnp.asarray(ne, float)
    mp, npt = jnp.asarray(mn[:, 0], float), jnp.asarray(mn[:, 1], float)
    lo_j, hi_j = jnp.asarray(lo), jnp.asarray(hi)

    def rhs(r, th, ze, reg, eps):
        t = (r - lo_j[reg]) / (hi_j[reg] - lo_j[reg]) * (Kf - 1)
        k = jnp.clip(jnp.floor(t), 0, Kf - 2).astype(int)
        a = t - k
        E = jnp.real(((1 - a) * eqc[reg, k] + a * eqc[reg, k + 1]) @ jnp.exp(1j * (me * th + ne * ze)))
        P = jnp.real(((1 - a) * pc[reg, k] + a * pc[reg, k + 1]) @ jnp.exp(1j * (mp * th + npt * ze)))
        den = E[2] + eps * P[2]
        return (E[0] + eps * P[0]) / den, (E[1] + eps * P[1]) / den

    steps = max(48, int(np.ceil(96 / eq.nfp))) * eq.nfp  # per toroidal turn
    h = 2 * np.pi / steps

    def trace_one(r0, th0, reg, eps):
        def step(carry, i):
            r, th, alive = carry
            ze = i * h
            k1 = rhs(r, th, ze, reg, eps)
            k2 = rhs(r + h / 2 * k1[0], th + h / 2 * k1[1], ze + h / 2, reg, eps)
            k3 = rhs(r + h / 2 * k2[0], th + h / 2 * k2[1], ze + h / 2, reg, eps)
            k4 = rhs(r + h * k3[0], th + h * k3[1], ze + h, reg, eps)
            rn = r + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            tn = th + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            ok = alive & (rn > lo_j[reg]) & (rn < hi_j[reg])
            return (jnp.where(ok, rn, r), jnp.where(ok, tn, th), ok), None

        def turn(carry, j):
            carry, _ = jax.lax.scan(step, carry, j * steps + jnp.arange(steps))
            return carry, carry

        _, (r, th, alive) = jax.lax.scan(turn, (r0, th0, jnp.asarray(True)), jnp.arange(TURNS[case]))
        return r, th, alive

    starts = []
    for reg in range(R):
        for frac in np.linspace(0.05, 0.95, 13):
            starts.append((lo[reg] + frac * (hi[reg] - lo[reg]), 0.0, reg))
        for frac in np.linspace(0.15, 0.85, 5):
            starts.append((lo[reg] + frac * (hi[reg] - lo[reg]), np.pi, reg))
    r0, t0, rg = (jnp.asarray(a) for a in zip(*starts))
    tracer = jax.jit(jax.vmap(trace_one, in_axes=(0, 0, 0, None)))
    fig, axs2 = plt.subplots(2, 2, figsize=(7.2, 7.6), constrained_layout=True)
    axs = axs2[0]
    for col, (ax, eps, title) in enumerate(zip(axs, (0.0, eps_full), (r"$\mathbf{B}$", r"$\mathbf{B} + \epsilon\,\mathbf{b}$"))):
        r, th, alive = (np.asarray(a) for a in tracer(r0, t0, rg, eps))
        if eps == 0.0:
            # rotational transform of every line and the harmonics of the window resonant in each region
            iota = (th[:, -1] - np.asarray(t0)) / (2 * np.pi * TURNS[case])
            for reg in range(R):
                sel = (np.asarray(rg) == reg) & alive[:, -1]
                if not sel.any():
                    print(f"  region {reg}: no field line stays inside")
                    continue
                a, b = iota[sel].min(), iota[sel].max()
                reson = sorted({(int(m), int(n)) for m, n in mn if m != 0 and a <= -n / m <= b})
                print(f"  region {reg}: iota {a:+.4f} .. {b:+.4f}; resonant (m, n) in the window: {reson or 'none'}")
            r_ref = r
        else:
            both = alive[:, -1]
            print(f"  radial excursion of the lines: unperturbed {np.ptp(r_ref[both], axis=1).max():.3f}, "
                  f"perturbed {np.ptp(r[both], axis=1).max():.3f} (region widths are 1); "
                  f"lines lost: {int((~alive[:, -1]).sum())} of {len(alive)}")
        for i, reg in enumerate(np.asarray(rg)):
            ok = alive[i]
            Rp, Zp = surface_pts(eq, int(reg), r[i][ok], th[i][ok], 0.0)
            c = REGION_COLORS[int(reg) % len(REGION_COLORS)]
            ax.plot(Rp, Zp, ".", color=c, ms=0.8, mew=0, rasterized=True)
            axs2[1, col].plot(np.mod(th[i][ok], 2 * np.pi) / (2 * np.pi), int(reg) + r[i][ok], ".", color=c, ms=0.9,
                              mew=0, rasterized=True)
        lower = axs2[1, col]
        style_axes(lower, grid=False)
        for j in range(1, R):
            lower.axhline(j, color=WALL, lw=1.1 if j == R - 1 else 0.4)
        if rwall is not None:
            lower.axhline(R - 1 + rwall, color=ORANGE, lw=1.8, ls="--")
        lower.set_xlim(0, 1), lower.set_ylim(0, R)
        lower.set_xlabel(r"$\theta / 2\pi$"), lower.set_ylabel(r"region index $+\ s$")
        outline(ax, eq, 0.0, rwall=rwall)
        ax.set_title(title)
        tag(ax, "(a)" if col == 0 else "(b)"), tag(lower, "(c)" if col == 0 else "(d)")
    save(fig, f"{case}{tag_}_poincare", f"{case}: {label}. Poincare plot at zeta = 0, {TURNS[case]} toroidal turns, one colour "
         f"per region: (a, c) equilibrium field, (b, d) with the perturbed field added, max |eps b^s / B^zeta| = {EPS[case]:g}; "
         "(c, d) the same points in the coordinates of the equilibrium. Black: interfaces and conducting wall"
         + (", orange dashed: resistive wall." if rwall is not None else "."))


def run(case, rwm=False):
    eq, _ = load(case)
    if eq is None:
        return
    kw = CASES[case][WINDOW[case]]
    FIG.mkdir(exist_ok=True)
    if rwm:
        res = mx.Resolution(wall=RESISTIVE_WALL, **kw)
        rw = resistive_wall(eq, res)
        mn = np.asarray(rw.mn)
        ph = np.exp(-1j * np.angle(rw.flux[np.argmax(np.abs(rw.flux[:, 0])), 0]))
        v, flux = rw.eta[:, 0] * ph, rw.flux[:, 0] * ph
        kind = "growing" if rw.rates[0] > 0 else "slowest decaying"
        label = (f"resistive wall at {RESISTIVE_WALL} of the vacuum region, {kind} wall mode, "
                 f"gamma mu0 sigma d = {rw.rates[0]:+.3e}" + ("" if rw.valid else " (unstable with the wall conducting)"))
        fields = mode_fields(eq, res, v, wall_flux=flux, outer=1.0)
        tag, rwall = "_rwm", RESISTIVE_WALL
        # the flux through the wall must be the one prescribed, on both sides
        inner_seg, outer_seg = fields[-2], fields[-1]
        print(f"{case}: rate = {rw.rates[0]:+.4e}, valid = {rw.valid}; wall flux reproduced to "
              f"{np.abs(inner_seg.P[-1] - flux).max() / np.abs(flux).max():.1e} / {np.abs(outer_seg.P[0] - flux).max() / np.abs(flux).max():.1e}, "
              f"flux at the conducting wall {np.abs(outer_seg.P[-1]).max() / np.abs(flux).max():.1e}")
    else:
        res = mx.Resolution(wall=1.0, **kw)
        op = mx.assemble(eq, res)
        sp = mx.spectrum(op.H, op.M)
        mn = np.asarray(op.mn)
        v = np.asarray(sp.vectors[:, 0])
        v = v * np.exp(-1j * np.angle(v[np.argmax(np.abs(v))]))
        label = f"conducting wall, lowest mode, lambda = {float(sp.values[0]):+.3e}"
        fields = mode_fields(eq, res, v)
        tag, rwall = "", None
        print(f"{case}: lambda = {float(sp.values[0]):+.4e}, {len(mn)} harmonics")
    plot_radial(case, eq, mn, v, fields, label, tag, rwall)
    plot_bnormal(case, eq, mn, fields, label, tag, rwall)
    if case in EPS:
        poincare(case, eq, HERE / case / f"{case}_opt.h5", mn, fields, label, res, tag, rwall)
    print(f"  wrote {FIG}/{case}{tag}_*.pdf")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--rwm"]
    for c in args or list(CASES):
        run(c, rwm="--rwm" in sys.argv)
    write_captions()
