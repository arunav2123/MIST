"""Figures of the MIST paper from stored results (no stability computation).

galerkin_results.json: the spectral-Galerkin runs of the paper (cylinder wall scan, NCSX pressure scan);
ballooning_cylinder.json: interface ballooning equation and the exact cylinder (audit/paper/balloon_cylinder.py);
examples/mist2/convergence.json: radial convergence of the Galerkin and the finite-difference operator;
examples/ncsx_finite_beta/results.json: local beta; ncsx_ballooning.json: interface ballooning equation of the scan with
768 points per field period (audit/paper/balloon_ncsx.py);
mode_fields.npz: wall modes of the tokamak and of the W7-X-like field (audit/paper/mode_data.py);
ncsx_wide.json: NCSX scan in the window m -12..56, n -22..53 (audit/paper/ncsx_windows.py, ncsx_modes.py);
mode_fields_ncsx.npz: NCSX mode at full pressure in the window m 0..44, n -7..38 (audit/paper/ncsx_mode_wide.py);
examples/vmec_desc_equilibria/terpsichore_converged.npz and spectre_runs/p{1,1.5,2}_n12c_L2/converged.json: benchmark with TERPSICHORE;
examples/vmec_desc_equilibria/spectre_runs/p*_n12v_L2, p*_n24v_L2: QAS3 from beta = 0 at zero net current, modes.npz
(mist_modes.py) and boozer_cuts.npz (surface_boozer.py); the beta scan is the figure of plot_beta_scan.py --scan vac.

    python docs/paper/make_figures.py [convergence cylinder ballooning ncsx modes benchmark qas3]     (default: all)
"""
import importlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
G = json.load(open(HERE / "galerkin_results.json"))
BLUE, ORANGE, GREEN, INK, GREY = "#0072B2", "#D55E00", "#009E73", "#222222", "#888888"
STYLE = {"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
         "axes.linewidth": 0.6, "lines.linewidth": 1.3, "legend.frameon": False,
         "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
         "legend.fontsize": 8, "axes.titlesize": 9}
plt.rcParams.update(STYLE)
W = 7.0  # text width of the two-column page (figures span both columns), inches


def convergence():
    d = json.load(open(ROOT / "examples/mist2/convergence.json"))
    d["ncsx"] = json.load(open(HERE / "convergence_ncsx.json"))  # m 12..44, n 5..32 (audit/paper/convergence_wide.py)
    panels = [("w7x_fixed", "(a) W7-X-like vacuum field, 65 unknowns", (1, 2, 4), [5, 10, 20, 50, 100, 200], (5, 250)),
              ("ncsx", r"(b) NCSX at $\beta=4.3\%$, 1650 unknowns", (2, 4, 8), [100, 200, 500, 1000], (60, 1700))]
    style = {1: (GREEN, "^"), 2: (BLUE, "o"), 4: (ORANGE, "s"), 8: ("#CC79A7", "D")}
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for a, (key, title, elements, ticks, xlim) in zip(ax, panels):
        e = d[key]
        fd = sorted((r for r in e["mist"] if r["cut"] == 1e-5), key=lambda r: r["steps"])
        a.loglog([r["assemble_ms"] for r in fd], [r["error"] for r in fd], "o--", color=GREY, ms=4, mfc="white",
                 mec=INK, mew=0.7, lw=0.9, label="finite difference")
        for E in elements:
            c, mk = style[E]
            sg = sorted((r for r in e["mist2"] if r["axis"] == "disc 0.1 + 3 elements" and r["elements"] == E),
                        key=lambda r: r["order"])
            a.loglog([r["assemble_ms"] for r in sg], [r["error"] for r in sg], "-", marker=mk, color=c, ms=3.8,
                     mec="white", mew=0.5, label=f"Galerkin, $E={E}$")
        lo = a.get_ylim()[0]
        a.axhspan(lo, e["floor"], color="0.88", lw=0)
        a.set_ylim(bottom=lo)
        a.set_xticks(ticks)
        a.set_xlim(*xlim), a.set_ylim(top=2e-3)
        a.set_xticks([], minor=True)
        a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        a.set_ylabel(r"relative error of $\lambda_{\min}$")
        a.set_title(title, loc="left")
        a.legend(loc="upper right", handlelength=2.2, labelspacing=0.2)
        print(key, "floor", e["floor"])
    for a in ax:
        a.set_xlabel("time of one assembly (ms)")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "convergence.pdf")


def cylinder():
    c = G["cylinder"]["10000"]
    rows = c["walls"]
    w = np.array([r["wall"] for r in rows])
    code = np.array([r["rates"][0] for r in rows])
    exact = np.array([r["exact"] for r in rows])
    wi = np.array([r["wall"] for r in c["ideal"]["walls"]])
    ideal = np.array([r["lowest"][0] for r in c["ideal"]["walls"]])
    nowall = rows[0]["no_wall"]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.5))
    ax[0].semilogy(w, exact, color=INK, lw=1.0, label="Bessel solution")
    ax[0].semilogy(w, code, "o", color=BLUE, ms=4.5, mec="white", mew=0.6, label="MIST")
    ax[0].set_ylabel(r"$\gamma\,\sigma d$  (1/boundary radius)")
    ax[0].legend(loc="upper left")
    ax[0].set_title("(a) growth rate of the wall mode", loc="left")
    ax[1].axhline(0, color=GREY, lw=0.6)
    k = np.argsort(wi)
    ax[1].plot(wi[k], 1e2 * ideal[k], "o-", color=BLUE, ms=3.5, mec="white", mew=0.6)
    ax[1].axhline(1e2 * nowall, color=ORANGE, ls="--")
    ax[1].text(0.12, 1e2 * ideal.max() - 1.0, "wall ideal at $w$", color=INK)
    ax[1].text(0.12, 1e2 * nowall + 0.17, "wall removed", color=INK)
    for a in ax:
        a.set_xlabel("wall position $w$")
        a.set_xlim(0.05, 1.03)
    ax[1].set_ylabel(r"lowest $\lambda$  ($10^{-2}$)")
    ax[1].set_title("(b) energy with and without the wall", loc="left")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "cylinder_rwm.pdf")
    print("cylinder: max relative error", np.abs(code / exact - 1).max())


def ballooning():
    d = json.load(open(HERE / "ballooning_cylinder.json"))
    cases = sorted(d["cases"].values(), key=lambda e: e["angle"])
    m, last = np.array(d["m"]), len(d["runs"]) - 1  # last run: finest grid
    colors = (BLUE, "#CC79A7", GREEN, ORANGE)
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for i, (e, c, mk) in enumerate(zip(cases, colors, "osD^")):
        exact, code = np.array(e["exact"]), np.array(e["mist"][last])
        ax[0].semilogx(m, exact, color=c, lw=1.0)
        ax[0].semilogx(m, code, mk, color=c, ms=4, mec="white", mew=0.5, label=rf"${e['angle']:.1f}^\circ$")
        ax[1].loglog(m, np.abs(code - exact), "-", marker=mk, color=c, ms=4, mec="white", mew=0.5)
        print(f"ballooning case {i + 1}: angle {e['angle']:.1f}, largest difference {np.abs(code - exact).max():.1e}, "
              f"relative at m = 64 {code[-1] / exact[-1] - 1:+.3f}")
    ax[0].axhline(0, color=GREY, lw=0.6)
    ax[0].set_ylabel(r"$\lambda_m$")
    ax[0].legend(loc="upper left", handlelength=1.0, labelspacing=0.2, title="angle", title_fontsize=8)
    ax[0].set_ylim(-0.1, 0.6)
    ax[0].set_title("(a) MIST (symbols) and exact (lines)", loc="left")
    ax[1].set_ylabel(r"$|\lambda_m-\lambda_\mathrm{exact}|$")
    ax[1].set_title("(b) difference", loc="left")
    for a in ax:
        a.set_xlabel("poloidal mode number $m$")
        a.set_xticks([2, 4, 8, 16, 32, 64])
        a.set_xticks([], minor=True)
        a.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "ballooning_cylinder.pdf")


def ncsx():
    scan = json.load(open(HERE / "ncsx_wide.json"))["scan"]  # window m -12..56, n -22..53 (audit/paper/ncsx_windows.py)
    keys = sorted(scan, key=float)
    beta = np.array([100 * scan[k]["beta_volume"] for k in keys])  # 2 int p dV / int B^2 dV (audit/paper/ncsx_current.py)
    al = [scan[k]["split"] for k in keys]
    tot, bend, curv = (np.array([a[q] for a in al]) for q in ("total", "bending", "curvature"))
    bj = json.load(open(HERE / "ncsx_ballooning.json"))  # converged in the points per period
    bs = bj["scan"]
    bal = np.array([[np.min(l) for l in bs[k]] for k in keys])
    at32 = np.array([np.min(np.array(bs[k][4])[:, bj["m"].index(32)]) for k in keys])  # outermost interface, m = 32
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    for a in ax:
        a.axhline(0, color=GREY, lw=0.6)
    for y, c, mk, lab in ((bend, BLUE, "s-", r"bending $H_\mathrm{bend}$"), (curv, ORANGE, "^-", r"curvature $H_\mathrm{curv}$"),
                          (tot, INK, "o-", r"total $\lambda$")):
        ax[0].plot(beta, 1e2 * y, mk, color=c, ms=3.5)
        ax[0].text(beta[-1] + 0.07, 1e2 * y[-1], lab, color=INK, va="center", fontsize=8)
    ax[0].set_ylabel(r"$\lambda$  ($10^{-2}$)")
    ax[0].set_title("(a) lowest global mode", loc="left")
    flux = np.sqrt(np.arange(1, bal.shape[1] + 1) / (bal.shape[1] + 1))  # s = sqrt(toroidal flux inside interface j / that of the plasma)
    shades = plt.cm.Blues(np.linspace(0.3, 1.0, len(keys)))  # one hue, light to dark with beta
    limit = np.array([[r["limit"] for r in scan[k]["balloon_limit"]] for k in keys])  # m -> infinity (audit/highn/limit.py)
    for i, c in enumerate(shades):
        ax[1].plot(flux, 1e2 * limit[i], "o-", color=c, ms=3.5, label=f"{beta[i]:.1f}")
    ax[1].legend(loc="lower left", title=r"$\beta$ (%)", title_fontsize=8, fontsize=7.5, ncol=2, handlelength=1.6, labelspacing=0.2,
                 columnspacing=1.0)
    ax[0].set_xlim(-0.2, beta[-1] + 1.5)
    ax[0].set_xlabel(r"volume-averaged $\beta$ (%)")
    ax[1].axvline(1.0, color=INK, lw=1.6)  # the fixed boundary: not displaced
    ax[1].text(0.985, 1e2 * limit.min() * 0.3, "fixed boundary", color=INK, fontsize=7.5, rotation=90, ha="right", va="center")
    ax[1].set_xlim(0, 1.005)
    ax[1].set_xlabel(r"$s=\sqrt{\psi_j/\psi_b}$")
    ax[1].set_ylabel(r"$\lambda_\infty$  ($10^{-2}$)")
    ax[1].set_title(r"(b) interface ballooning, $m,n\to\infty$", loc="left")
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "ncsx_beta.pdf")
    for k, b, t, x, y, bl in zip(keys, beta, tot, bend, curv, bal):
        print(k, f"beta {b:.2f}% total {t:.3e} bend {x:.3e} curv {y:.3e} balloon", np.array2string(bl, precision=2))
    print("interface 5 at m = 32 / global", np.round(at32[1:] / tot[1:], 3))


# ---- modes of the free-boundary equilibria and of NCSX (mode_fields.npz, audit/paper/mode_data.py) -------------------
STYLES = ((BLUE, "-", "o"), (ORANGE, "--", "s"), (GREEN, "-.", "^"), ("#CC79A7", ":", "D"), ("#8c6d1f", (0, (5, 1, 1, 1, 1, 1)), "v"))


def cross_section(a, z, tag, c, vmax, title):
    for k in range(int(z[f"{tag}_segments"])):
        im = a.pcolormesh(z[f"{tag}_{c}_{k}_R"], z[f"{tag}_{c}_{k}_Z"], z[f"{tag}_{c}_{k}_V"] / vmax, cmap="RdBu_r", vmin=-1, vmax=1,
                          shading="gouraud", rasterized=True)
    N, lines = int(z[f"{tag}_interfaces"]), z[f"{tag}_{c}_lines"]
    for j, (R, Z) in enumerate(lines, 1):
        resistive = j == N + 2
        a.plot(R, Z, "--" if resistive else "-", color=ORANGE if resistive else INK, lw=1.4 if resistive else 0.35 if j < N or len(lines) == N else 0.9 if j == N else 1.6)
    if len(lines) == N:  # fixed boundary: the outer face of the last region
        last = f"{tag}_{c}_{int(z[f'{tag}_segments']) - 1}"
        a.plot(z[f"{last}_R"][-1], z[f"{last}_Z"][-1], color=INK, lw=1.6)
    a.set_aspect("equal"), a.set_xlabel("$R$ (m)"), a.set_ylabel("$Z$ (m)")
    a.set_title(title, loc="left")
    return im


def colour_scale(z, tag):
    return np.percentile(np.abs(np.concatenate([z[f"{tag}_{c}_{k}_V"].ravel() for c in (0, 1) for k in range(int(z[f"{tag}_segments"]))])), 99.5)


def wall_modes():
    import h5py
    z = np.load(HERE / "mode_fields.npz")
    for tag, nfp in (("tokamak", 1), ("w7x_vacuum", 5)):
        N, eta, mn = int(z[f"{tag}_interfaces"]), z[f"{tag}_eta"], z[f"{tag}_mn"]
        with h5py.File(ROOT / f"examples/free_boundary/{tag}/{tag}_opt.h5", "r") as h:
            tflux = np.asarray(h["output/tflux"], dtype=float)  # inside the interfaces and inside the conducting wall
        S = np.r_[0.0, np.sqrt(tflux / tflux[-2])]  # s of the axis, the N interfaces (1 on the plasma boundary) and the wall
        assert len(S) == N + 2
        to_s = lambda x: np.interp(x, np.arange(N + 2), S)  # linear in the radial coordinate of a region between its faces
        fig, ax = plt.subplots(2, 2, figsize=(W, 4.05), gridspec_kw=dict(height_ratios=[1, 1.3]))
        a, b = ax[0]
        a.axhline(0, color=GREY, lw=0.5)
        for k, (c, ls, mk) in enumerate(STYLES):
            a.plot(S, np.r_[0, eta[:, k], 0], ls=ls, marker=mk, color=c, ms=3.6, mec="white", mew=0.4, label=f"$({mn[k, 0]},{mn[k, 1]})$")
            for i in range(int(z[f"{tag}_segments"])):
                P = z[f"{tag}_P{i}"][:, k] / max(z[f"{tag}_P{q}"].max() for q in range(int(z[f"{tag}_segments"])))
                b.plot(to_s(z[f"{tag}_x{i}"]), P, ls=ls, color=c, lw=1.1)
        for q in (a, b):
            for j in range(1, N + 1):
                q.axvline(S[j], color=GREY, ls=":", lw=1.0 if j == N else 0.5)
            q.axvline(to_s(N + 0.5), color=ORANGE, lw=1.4, ls="--"), q.axvline(S[-1], color=INK, lw=1.6)
            q.set_xlim(0, S[-1] * 1.004), q.set_xlabel(r"$s=\sqrt{\psi/\psi_b}$")
        a.set_ylim(None, 1.22)
        a.text(S[N], 1.2, "$S_b$", ha="center", va="top", fontsize=8), a.text(S[-1] * 0.995, 1.2, "wall", ha="right", va="top", fontsize=8)
        a.set_ylabel(r"$\eta_{m\ell}$ / max")
        a.set_title("(a) normal displacement", loc="left")
        b.set_yscale("log"), b.set_ylim(1e-4, 2)
        b.set_ylabel(r"$|Jb^s_{m\ell}|$ / max")
        b.set_title("(b) normal flux", loc="left")
        b.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), title="$(m,n)$", title_fontsize=8, handlelength=2.0, labelspacing=0.25,
                 handles=a.get_legend_handles_labels()[0])
        vmax = colour_scale(z, tag)
        im = [cross_section(ax[1, c], z, tag, c, vmax, f"({'cd'[c]}) $\\zeta={t}$") for c, t in enumerate(("0", "\\pi" if nfp == 1 else "\\pi/N_\\mathrm{fp}"))][0]
        fig.tight_layout(pad=0.4, w_pad=1.5, h_pad=0.8, rect=(0, 0, 0.885, 1))
        cax = fig.add_axes([0.9, 0.1, 0.012, 0.4])
        fig.colorbar(im, cax=cax).set_label(r"$\mathbf{b}\cdot\mathbf{n}$ / max")
        fig.savefig(OUT / f"{tag}_rwm.pdf", dpi=300)
        print(tag, "rate", float(z[f"{tag}_rate"]), "s of the interfaces", np.round(S[1:], 3), "resistive wall at", round(float(to_s(N + 0.5)), 3))
    z = np.load(HERE / "mode_fields_ncsx.npz")  # window m 0..44, n -7..38 (audit/paper/ncsx_mode_wide.py)
    fig, ax = plt.subplots(1, 2, figsize=(W * 0.8, 2.75), gridspec_kw=dict(width_ratios=[0.55, 1]))
    vmax = colour_scale(z, "ncsx")
    im = [cross_section(ax[c], z, "ncsx", c, vmax, f"({'ab'[c]}) $\\zeta={t}$") for c, t in enumerate(("0", "\\pi/N_\\mathrm{fp}"))][0]
    fig.tight_layout(pad=0.4, w_pad=2.0, rect=(0, 0, 0.86, 1))
    fig.colorbar(im, cax=fig.add_axes([0.875, 0.17, 0.014, 0.72])).set_label(r"$\mathbf{b}\cdot\mathbf{n}$ / max")
    fig.savefig(OUT / "ncsx_bnormal.pdf", dpi=300)


# ---- QAS3 from beta = 0 at zero net current, family nu = 1 (examples/vmec_desc_equilibria) -------------------------
PURPLE = "#CC79A7"
BY_N = {1: BLUE, 2: ORANGE, 4: GREEN, 5: PURPLE}  # colour of a harmonic (m, n) by its toroidal mode number


def qas3_modules():
    """The plotting functions of the QAS3 example; their module sets its own style, which is replaced by that of the paper.
    The modes are drawn on nodes in s that include every interface, where MIST has the displacement."""
    sys.path.insert(0, str(ROOT / "examples/vmec_desc_equilibria"))
    import islands
    import plot_mist_modes as pm
    import plot_terps_modes as pt
    pm.nodes = lambda n: np.linspace(0, 1, 8 * n + 1)
    plt.rcdefaults()
    plt.rcParams.update(STYLE)
    return islands, pm, pt


def benchmark():
    """Lowest free-boundary mode of nu = 1 of the QAS3 benchmark equilibria: stored TERPSICHORE runs (terpsichore_converged.npz) and MIST
    (converged.json of mist_vs_converged.py). TERPSICHORE itself is not run."""
    _, _, pt = qas3_modules()
    shown = (((2, 1), BLUE, "o"), ((3, 1), ORANGE, "s"), ((7, 4), GREEN, "^"), ((4, 2), PURPLE, "D"))
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.45), sharey=True)
    for c, p in enumerate((1.0, 1.5, 2.0)):
        d = json.loads((pt.HERE / f"spectre_runs/p{p:g}_n12c_L2/converged.json").read_text())
        r, q = d["results"]["N1_free"]["terpsichore"]["0.001"][0], pt.converged_mode(p, "N1", "free")
        s, top = np.arange(1, d["regions"] + 1) / d["regions"], [tuple(h) for h in r["top"]]
        line = {h: q["xi"][np.where((q["m"] == h[0]) & (q["n"] == h[1]))[0][0]] for h, _, _ in shown}
        y = np.array(r["amplitude"])[:, [top.index(h) for h, _, _ in shown]]
        at = np.array([np.interp(s, q["s"], line[h]) for h, _, _ in shown]).T
        y = y * (at * y).sum() / (y * y).sum()  # the amplitude of a mode is free
        ax[c].axhline(0, color=GREY, lw=0.5)
        for k, (h, col, mk) in enumerate(shown):
            ax[c].plot(q["s"], line[h], color=col, lw=1.2)
            ax[c].plot(s, y[:, k], mk, color=col, ms=3.8, mec="white", mew=0.4, clip_on=False, zorder=3, label=f"$({h[0]},{h[1]})$")
        ax[c].set_title(rf"({'abc'[c]}) $\beta={100 * d['beta']:.1f}\%$", loc="left")
        ax[c].set_xlabel("$s$"), ax[c].set_xlim(0, 1.02), ax[c].set_ylim(-0.5, 1.12)
        ax[c].set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        print(f"benchmark x{p:g}: overlap {r['share']:.2f}, with all unstable modes {r['unstable_share']:.2f}")
    ax[0].set_ylabel(r"$\xi^s_{mn}$ / max")
    ax[0].legend(loc="upper left", handlelength=1.0, labelspacing=0.2)
    ax[1].legend(handles=[plt.Line2D([], [], color=INK, lw=1.2, label="TERPSICHORE"), plt.Line2D([], [], color=INK, marker="o", ls="none", ms=3.8, label="MIST")],
                 loc="upper left", handlelength=1.4, labelspacing=0.2)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "terpsichore.pdf")


def qas3_scan():
    """The figure of plot_beta_scan.py --scan vac as it is drawn there, with the symbol nu of the paper for the mode families and
    with the fonts of this file. The figure is 11 in wide and is included at the text width, 0.644 of its size: the sizes below
    print as those of the other figures (9 pt and 8 pt at 0.936, as ncsx_bnormal.pdf)."""
    qas3_modules()
    import plot_beta_scan as pb
    pb.FAMILIES = tuple((f, b, l.replace("$N=", r"$\nu="), *rest) for f, b, l, *rest in pb.FAMILIES)
    shrink = 7.08 / 11.0
    big, small = 9 * 0.936 / shrink, 8 * 0.936 / shrink

    def save(fig, name, png):
        for ax in fig.axes:
            for t in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()):
                t.set_fontsize(big)
            for t in (*ax.texts, *(ax.get_legend().get_texts() if ax.get_legend() else ())):
                t.set_fontsize(small)
        a, _, c = fig.axes[:3]
        a.set_ylabel(a.get_ylabel().replace(" (bar", "\n(bar"))  # at this size the label is longer than the axis
        for line in c.get_lines():  # the transform against s = sqrt(toroidal flux inside the interface / that of the plasma)
            if len(line.get_xdata()) > 2:
                line.set_xdata(np.sqrt(np.asarray(line.get_xdata(), dtype=float)))
        c.set_xlabel(r"$s=\sqrt{\psi_j/\psi_b}$", fontsize=big), c.set_xlim(0, 1.03)
        for t in c.texts:  # the labels of the rational values, clear of the curves
            t.set_x(0.56), t.set_ha("left")
        c.legend(*c.get_legend_handles_labels(), fontsize=small, loc="upper left", labelspacing=0.3)  # clear of the curves
        fig.savefig(OUT / f"{name}.pdf")

    pb.save = save
    argv, sys.argv = sys.argv, ["plot_beta_scan.py", "--scan", "vac"]
    with plt.rc_context():
        importlib.reload(sys.modules["plot_terps_modes"])  # the style of the figure of the example ...
        plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm"})  # ... the fonts of the paper
        pb.main()
    sys.argv = argv


def qas3_modes():
    isl, pm, pt = qas3_modules()
    cols = (("vac", "0.5", "(a) boundary mode, 12 regions"), ("vac", "1", "(b) internal mode, 12 regions"),
            ("vac24", "1", "(c) internal mode, 24 regions"))
    fig, ax = plt.subplots(2, 3, figsize=(W, 5.0), gridspec_kw=dict(height_ratios=[1.0, 1.55]))
    for c, (scan, p, title) in enumerate(cols):
        folder = isl.folders(scan)[p]
        z = np.load(folder / "modes.npz")
        N, a, h = int(z["regions"]), z["N1_free_amplitude"][0].astype(float), z["N1_free_table"]
        a = a / a.flat[np.abs(a).argmax()]
        s = np.arange(1, N + 1) / N
        size = np.abs(a).max(0)
        for l in np.argsort(size):
            if size[l] > 0.05:
                big = size[l] > 0.25
                ax[0, c].plot(s, a[:, l], "o-" if big else "-", color=BY_N.get(int(h[l, 1]), GREY) if big else GREY, lw=1.1 if big else 0.5,
                              ms=2.4, mec="white", mew=0.3, zorder=3 if big else 2)
        ax[0, c].axhline(0, color=GREY, lw=0.5)
        top = np.argsort(-size)[:3]
        ax[0, c].text(0.03, 0.04, ", ".join(f"({h[l, 0]},{h[l, 1]})" for l in top), transform=ax[0, c].transAxes, fontsize=7.5, color=INK)
        ax[0, c].text(0.03, 0.92, rf"$\beta={100 * float(z['beta']):.1f}\%$, $\lambda={float(z['N1_free_lam'][0]) * 1e6:.2f}\times10^{{-6}}$",
                      transform=ax[0, c].transAxes, fontsize=7.5, color=INK)
        ax[0, c].set_xlim(0, 1.02), ax[0, c].set_ylim(-1.25, 1.3)
        ax[0, c].set_xlabel("$s$")
        ax[0, c].set_title(title, loc="left")
        mode = pm.displacement_of(z, "N1_free")
        _, cuts = pm.cuts_of(z, folder)
        R, Z, thb, phb = cuts[0]
        f = pt.displacement(mode, thb, phb)
        f = f / np.abs(f).max()
        im = ax[1, c].pcolormesh(R, Z, f, cmap=pt.DIVERGING, vmin=-1, vmax=1, shading="gouraud", rasterized=True)
        RI, ZI = z["N1_free_R"][0].astype(float), z["N1_free_Z"][0].astype(float)
        for i in range(N - 1):
            ax[1, c].plot(RI[i, -1], ZI[i, -1], color="#9a9a9a", lw=0.25 * min(1, 12 / N))
        ax[1, c].plot(R[-1], Z[-1], color=INK, lw=0.9)
        ax[1, c].set_aspect("equal")
        ax[1, c].set_xlabel("$R$ (m)")
        print(f"QAS3 {scan} x{p}: lambda {float(z['N1_free_lam'][0]):.3e}, leading", [tuple(int(x) for x in h[l]) for l in top])
    ax[0, 0].set_ylabel(r"$\xi^s_{mn}$ / max")
    ax[1, 0].set_ylabel(r"$Z$ (m)")
    handles = [plt.Line2D([], [], color=c, lw=1.6, label=f"$n={n}$") for n, c in BY_N.items()] + [plt.Line2D([], [], color=GREY, lw=1.6, label="other $n$")]
    fig.legend(handles=handles, loc="lower center", ncols=5, bbox_to_anchor=(0.45, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.04, 0.93, 1))
    cb = fig.colorbar(im, ax=ax[1, :], shrink=0.8, aspect=25, pad=0.015)
    cb.set_label(r"$\xi^s$ / max at $\zeta=0$")
    fig.savefig(OUT / "qas3_modes.pdf", dpi=300)


def qas3_islands():
    isl, pm, _ = qas3_modules()
    runs = isl.folders("vac")
    fig, ax = plt.subplots(2, 3, figsize=(W, 4.9), gridspec_kw=dict(height_ratios=[1.5, 1.0]))
    for c, p in enumerate(("0.5", "0.75", "1")):
        z = np.load(runs[p] / "modes.npz")
        pm.unrolled(ax[0, c], z, "N1_free", isl.chains(z, "B"))
        ax[0, c].set_title(rf"({'abc'[c]}) $\beta={100 * float(z['beta']):.1f}\%$", loc="left")
        pm.iota_panel(ax[1, c], z, "N1_free", base="B")
        lo, hi = -z["B_iota"].max() - 0.004, -z["B_iota"].min() + 0.004
        ax[1, c].set_ylim(lo, hi)
        pm.rationals(ax[1, c], lo, hi, "N1")
        for m, n in ((11, 3), (10, 3)):  # resonances of the equilibrium, multiples of N_fp
            ax[1, c].axhline(n / m, color=pm.BLUE, lw=0.6, ls="--")
            ax[1, c].text(1.01, n / m, f"{n}/{m}", transform=ax[1, c].get_yaxis_transform(), fontsize=7.6, va="center", color=pm.BLUE)
        for a in ax[:, c]:
            a.spines["top"].set_visible(True), a.spines["right"].set_visible(True)
    ax[0, 0].set_ylabel("$s$"), ax[1, 0].set_ylabel(r"$\iota$")
    fig.tight_layout(pad=0.4, w_pad=1.6)
    fig.savefig(OUT / "qas3_islands.pdf", dpi=300)


def qas3():
    qas3_scan()
    qas3_modes()
    qas3_islands()


FIGURES = {"convergence": convergence, "cylinder": cylinder, "ballooning": ballooning, "ncsx": ncsx, "modes": wall_modes, "benchmark": benchmark, "qas3": qas3, "qas3_scan": qas3_scan}
for name in sys.argv[1:] or FIGURES:
    FIGURES[name]()
