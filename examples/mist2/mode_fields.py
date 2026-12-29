"""Radial structure of the lowest mode of the free-boundary tokamak: the field of mist2 on the nodes of MIST (GPU job).

    python examples/mist2/mode_fields.py

The eigenvector is the normal displacement of the interfaces; inside the regions and in the vacuum the mode is the
perturbed field b with which every region answers the motion of its faces. For the lowest mode of the tokamak of
examples/free_boundary (first window of stability_freeb.py, conducting wall on the computational boundary), computed
by mist2 at its default, the harmonics of the normal flux P = J b^r are evaluated

  by ``mist2.mode_fields`` from the spectral-element solution, at any radius (lines);
  by ``mist.fields.mode_fields`` for the same displacement, on the radial nodes of the collocation (markers, every
  second node: MIST at its default of 14 steps and a conducting core of radius 1e-2 at the axis).

Writes figures/mode_fields.pdf: (a) the ``HARMONICS`` largest harmonics of |P| against the region index plus the
radial coordinate of the region, on the scale of the largest; (b) the largest difference over the harmonics of
the two codes on the nodes of MIST, on the same scale, for MIST at its default and at 112 steps with the core at
1e-4. Prints the differences of P, J b^theta and J b^zeta in every region. Near the coordinate axis the two codes
solve different problems: MIST has P = 0 on its conducting core, the Zernike element of mist2 is regular, and the
difference there is that of the two closures, not an error of either.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import mist as mx
import mist2
from mist.fields import mode_fields as mist_fields

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from examples.free_boundary import stability_freeb as freeb  # noqa: E402

CASE = "tokamak"
MIST = {"14 steps, core $10^{-2}$": dict(steps=14, cut=1e-2), "112 steps, core $10^{-4}$": dict(steps=112, cut=1e-4)}
HARMONICS = 5
AWAY = 0.1  # MIST closes the axis region with a conducting core: the fields are compared at r >= AWAY there
MARKS = (("o", "none", 3.2, 1), ("s", "k", 2.2, 4))  # panel (b), per setting of MIST: marker, fill, size, node step
COLORS = ["#a93226", "#1f618d", "#1e8449", "#e67e22", "#7d3c98"]
STYLES = ["-", "--", "-.", (0, (4, 1.5, 1, 1.5)), ":"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10.5,
                     "legend.fontsize": 8.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.linewidth": 0.8})


def main():
    path = freeb.find(CASE)
    if path is None:
        print(f"{CASE}: no equilibrium in examples/free_boundary/{CASE}, skipped")
        return
    eq = mx.load_equilibrium(str(path))
    n0, mr, jr = freeb.CASES[CASE][0]
    window = dict(n0=n0, m_range=mr, j_range=jr, grid=64)
    res = mist2.Resolution(**window)
    op = mist2.assemble(eq, res)
    values, vectors = mist2.generalized_eigh(op.H, op.M)
    eta = np.asarray(vectors[:, 0])
    mn, N = np.asarray(op.mn), eq.interfaces
    lines = mist2.mode_fields(eq, res, eta)
    scale = max(np.abs(f.P).max() for f in lines)
    top = np.argsort(-np.max([np.abs(f.P).max(axis=0) for f in lines], axis=0))[:HARMONICS]
    print(f"{CASE}: {path.name}, n0 = {n0}, m {mr[0]}..{mr[1]}, {len(mn)} harmonics, {N} interfaces; lowest eigenvalue "
          f"{float(values[0]):+.6e}")
    print("largest harmonics (m, n) of P and their largest value / max |P|: "
          + ", ".join(f"({mn[l, 0]}, {mn[l, 1]}) {max(np.abs(f.P[:, l]).max() for f in lines) / scale:.3f}"
                      for l in top))

    nodes, differences = {}, {}
    for label, radial in MIST.items():
        theirs = mist_fields(eq, mx.Resolution(**window, **radial), eta)
        ours = mist2.mode_fields(eq, res, eta, radii=[f.r for f in theirs])
        nodes[label] = theirs
        # largest difference over the harmonics at every node, on the scale of the largest |P| of the mode
        differences[label] = [np.abs(a.P - b.P).max(axis=1) / scale for a, b in zip(ours, theirs)]
        keep = [f.r >= (AWAY if f.region == 0 else 0.0) for f in theirs]
        worst = np.array([[np.abs(x - y)[k].max() / np.abs(y).max() for x, y in zip(a[2:], b[2:])]
                          for a, b, k in zip(ours, theirs, keep)])
        text = label.replace("$", "").replace("^{", "^").replace("}", "")
        print(f"MIST with {text}: largest difference over the nodes of a region (axis region: those at r >= {AWAY}), "
              "relative to the largest value of the component in the region")
        print("  region      P        J b^theta  J b^zeta")
        for f, row in zip(theirs, worst):
            print(f"  {f.region:4d}    " + "  ".join(f"{v:.2e}" for v in row))
        core = [np.abs(x - y)[0].max() / np.abs(y).max() for x, y in zip(ours[0][2:], theirs[0][2:])]
        print(f"  largest: P {worst[:, 0].max():.1e}, J b^theta {worst[:, 1].max():.1e}, J b^zeta "
              f"{worst[:, 2].max():.1e}; of P on the scale of the mode: "
              f"{max(d[k].max() for d, k in zip(differences[label], keep)):.1e}")
        print(f"  on the conducting core of MIST, where mist2 is regular: P {core[0]:.1e}, J b^theta {core[1]:.1e}, "
              f"J b^zeta {core[2]:.1e}; of P on the scale of the mode: {differences[label][0].max():.1e}")

    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, layout="constrained", height_ratios=(1.5, 1))
    default = next(iter(MIST))
    for k, l in enumerate(top):
        for f in lines:
            a.plot(f.region + f.r, np.abs(f.P[:, l]) / scale, ls=STYLES[k], lw=1.5, color=COLORS[k], zorder=3)
        for f in nodes[default]:
            a.plot(f.region + f.r[::2], np.abs(f.P[::2, l]) / scale, ls="none", marker="o", ms=3.6, mfc="none", mew=0.8,
                   color=COLORS[k], zorder=4)
    for (label, diff), (marker, fill, size, every) in zip(differences.items(), MARKS):
        for f, d in zip(nodes[label], diff):
            b.plot(f.region + f.r[::every], d[::every], ls="none", marker=marker, ms=size, mfc=fill, mec="k", mew=0.7)
    for ax in (a, b):
        for j in range(1, N + 1):
            ax.axvline(j, color="0.55", ls=":", lw=1.2 if j == N else 0.7, zorder=1)
        ax.axvline(N + 1, color="k", lw=2.0)
        ax.set_yscale("log"), ax.set_xlim(0, N + 1.02)
        ax.tick_params(length=3.5, width=0.8)
    a.set_ylim(1e-4, 5.0), a.set_ylabel(r"$|(J b^s)_{mn}|$ / max")
    b.set_ylim(1e-14, 1e-2), b.set_yticks(10.0 ** np.arange(-14, -1, 3))
    b.set_ylabel(r"$\max_{mn}|\Delta (J b^s)_{mn}|$ / max"), b.set_xlabel(r"region index $+\ s$")
    b.set_xticks(range(N + 2))
    handles = [Line2D([], [], ls=STYLES[k], lw=1.5, color=COLORS[k], label=f"({mn[l, 0]}, {mn[l, 1]})")
               for k, l in enumerate(top)]
    handles.append(Line2D([], [], ls="none", marker="o", ms=3.6, mfc="none", mec="k", mew=0.8, label="MIST nodes"))
    a.legend(handles=handles, title=r"$(m, n)$, mist2", loc="upper left", ncol=2, handlelength=2.4, framealpha=1.0,
             edgecolor="0.3", fancybox=False)
    b.legend(handles=[Line2D([], [], ls="none", marker=m, ms=size, mfc=f, mec="k", mew=0.7, label=f"MIST, {label}")
                      for label, (m, f, size, _) in zip(MIST, MARKS)], loc="upper right", ncol=2, framealpha=1.0,
             edgecolor="0.3", fancybox=False)
    for ax, letter in ((a, "(a)"), (b, "(b)")):
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "mode_fields.pdf")
    print("wrote", HERE / "figures" / "mode_fields.pdf")


if __name__ == "__main__":
    main()
