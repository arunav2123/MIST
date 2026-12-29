"""Error of the lowest eigenvalue against the time of a call, for the radial settings of mist2 and of MIST (GPU job).

    python examples/mist2/convergence.py [w7x_fixed ncsx]
    python examples/mist2/convergence.py --plot        (the figure from convergence.json; no GPU)

Two cases (``CASES``): the W7-X vacuum field of examples/free_boundary with the plasma boundary held fixed, sector
n0 = 2, and the NCSX equilibrium at full pressure of examples/ncsx_finite_beta in the centred window of its
analysis. In each, lambda_min of H on M is computed with

  MIST   ``STEPS`` radial steps per region x conducting core of radius ``CUTS`` at the axis (collocation of fourth
         order in 1 / steps; the core leaves an error that falls with its radius);
  mist2  ``ELEMENTS`` elements per annular region x polynomial order ``ORDERS``, with each axis setting of ``AXIS``:
         the Zernike element on the whole axis region, of the order that follows the window or of order 12, or a
         Zernike element of order 6 on r <= 0.1 or 0.03 with annular elements outside it.

The error is |lambda_min / reference - 1| with the reference of mist2 at ``REFERENCE`` (order 12, a Zernike element
on r <= 0.01 and 8 annular elements in the axis region). MIST at its finest setting (448 steps, core 1e-5) is an
independent check of that reference: their difference is stored as ``floor`` and drawn as the grey band, inside
which an error is not confirmed by the other code. The time is that of a repeated call of ``assemble`` (shortest
of ``REPEAT``, compilation excluded).

Writes convergence.json and figures/convergence.pdf: error against time, one panel per case; open circles joined
by dashed lines are MIST (one line per core radius, steps growing to the right), filled markers mist2 (one shape
per axis setting), the solid line the fastest mist2 setting of every error. A case whose equilibrium is not present
is skipped; cases named on the command line replace their entries of an existing convergence.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CASES = {
    "w7x_fixed": dict(path="examples/free_boundary/w7x_vacuum/w7x_vacuum_opt.h5", fixed=True,
                      window=dict(n0=2, m_range=(-6, 6), j_range=(-2, 2), grid=64)),
    "ncsx": dict(path="examples/ncsx_finite_beta/runs/p1.00/ncsx_p1.00_refined.h5", fixed=False,
                 window=dict(n0=-1, m_range=(-8, 8), j_range=(-2, 2), grid=48)),
}
STEPS = (14, 28, 56, 112, 224, 448)
CUTS = (1e-2, 1e-3, 1e-4, 1e-5)
ELEMENTS = (1, 2, 4)
ORDERS = (4, 6, 8, 10, 12)
AXIS = {  # label: keywords of mist2.Resolution for the axis region
    "Zernike, default order": dict(),
    "Zernike, order 12": dict(axis_order=12),
    "disc 0.1 + 3 elements": dict(axis_order=6, axis_radius=0.1, axis_elements=3),
    "disc 0.03 + 4 elements": dict(axis_order=6, axis_radius=0.03, axis_elements=4),
    "disc 0.03 + 6 elements": dict(axis_order=6, axis_radius=0.03, axis_elements=6),
}
REFERENCE = dict(order=12, elements=4, axis_radius=0.01, axis_elements=8)
REPEAT = 5
MARKERS = dict(zip(AXIS, ("o", "^", "s", "D", "v")))
PANELS = {"w7x_fixed": "(a)", "ncsx": "(b)"}


def measure(name):
    """One entry of convergence.json, or None with a message if the equilibrium is not present."""
    import jax

    import mist as mx
    import mist2

    case = CASES[name]
    path = ROOT / case["path"]
    if not path.exists():
        print(f"{name}: {case['path']} not present, skipped")
        return None
    eq = mx.load_equilibrium(str(path))
    if case["fixed"]:
        eq = eq.fixed_boundary()
    window = case["window"]

    def lowest(code, **radial):
        """lambda_min and the time in ms of a repeated call of assemble (the first call compiles)."""
        res = code.Resolution(**window, **radial)
        res.check(eq)
        op = code.assemble(eq, res)
        value = float(mx.generalized_eigh(op.H, op.M)[0][0])
        best = np.inf
        for _ in range(REPEAT):
            t = time.perf_counter()
            op = code.assemble(eq, res)
            jax.block_until_ready((op.H, op.M))
            best = min(best, time.perf_counter() - t)
        return value, 1e3 * best

    ref, ref_ms = lowest(mist2, **REFERENCE)
    error = lambda value: abs(value / ref - 1)
    rows = dict(mist=[], mist2=[])
    for cut in CUTS:
        for steps in STEPS:
            value, ms = lowest(mx, steps=steps, cut=cut)
            rows["mist"].append(dict(steps=steps, cut=cut, lambda_min=value, error=error(value), assemble_ms=ms))
        print(f"{name}: MIST, core {cut:g}: errors "
              + " ".join(f"{r['error']:.1e}" for r in rows["mist"][-len(STEPS):]), flush=True)
    for axis, keywords in AXIS.items():
        for elements in ELEMENTS:
            for order in ORDERS:
                value, ms = lowest(mist2, order=order, elements=elements, **keywords)
                rows["mist2"].append(dict(axis=axis, elements=elements, order=order, lambda_min=value,
                                          error=error(value), assemble_ms=ms))
            print(f"{name}: mist2, {axis}, {elements} elements: errors "
                  + " ".join(f"{r['error']:.1e}" for r in rows["mist2"][-len(ORDERS):]), flush=True)
    finest = rows["mist"][-1]
    L = len(mx.Resolution(**window).labels(eq.nfp))
    return dict(equilibrium=case["path"], boundary="fixed", window=window, harmonics=L, unknowns=L * (eq.regions - 1),
                device=str(jax.devices()[0]),
                reference=dict(**REFERENCE, zernike_order=mist2.Resolution(**window, **REFERENCE).zernike_order,
                               lambda_min=ref, assemble_ms=ref_ms),
                floor=finest["error"], axis={k: dict(v, zernike_order=mist2.Resolution(**window, **v).zernike_order)
                                             for k, v in AXIS.items()}, **rows)


def front(rows):
    """The rows that no faster row beats in error, by growing time."""
    out = []
    for r in sorted(rows, key=lambda r: r["assemble_ms"]):
        if not out or r["error"] < out[-1]["error"]:
            out.append(r)
    return out


def summary(name, e):
    """Print, for the settings of the two fronts, time and error, and the default settings of both codes."""
    print(f"\n{name}: {e['harmonics']} harmonics, {e['unknowns']} unknowns; reference lambda_min = "
          f"{e['reference']['lambda_min']:+.12e} ({e['reference']['assemble_ms']:.1f} ms); MIST with 448 steps and "
          f"core 1e-5 differs by {e['floor']:.1e}")
    for code, describe in (("mist", lambda r: f"steps {r['steps']:3d}, core {r['cut']:g}"),
                           ("mist2", lambda r: f"{r['axis']}, {r['elements']} x order {r['order']}")):
        print(f"  {code}, fastest setting of every error:")
        for r in front(e[code]):
            print(f"    {r['assemble_ms']:8.2f} ms   {r['error']:.1e}   {describe(r)}")
    d1 = next(r for r in e["mist"] if (r["steps"], r["cut"]) == (14, 1e-2))
    d2 = next(r for r in e["mist2"] if (r["axis"], r["elements"], r["order"]) == (next(iter(AXIS)), 2, 6))
    print(f"  defaults: MIST {d1['assemble_ms']:.2f} ms, {d1['error']:.1e};  mist2 {d2['assemble_ms']:.2f} ms, "
          f"{d2['error']:.1e}")


def plot(data):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8.5, "axes.labelsize": 9,
                         "legend.fontsize": 7.2, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.7})
    names = [n for n in PANELS if n in data]
    fig, axes = plt.subplots(len(names), 1, figsize=(3.4, 2.75 * len(names) + 0.75), layout="constrained",
                             squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        e = data[name]
        errors = [r["error"] for r in e["mist"] + e["mist2"]]
        times = [r["assemble_ms"] for r in e["mist"] + e["mist2"]]
        bottom = min(errors) / 4
        ax.axhspan(bottom, e["floor"], color="0.85", lw=0)
        for cut in CUTS:
            rows = [r for r in e["mist"] if r["cut"] == cut]
            t, err = [r["assemble_ms"] for r in rows], [r["error"] for r in rows]
            ax.plot(t, err, ls="--", lw=0.8, color="0.35", marker="o", ms=3.6, mfc="white", mec="k", mew=0.7, zorder=3)
            ax.annotate(f"$10^{{{int(np.log10(cut))}}}$", (t[-1], err[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7)
        for axis, marker in MARKERS.items():
            rows = [r for r in e["mist2"] if r["axis"] == axis]
            ax.plot([r["assemble_ms"] for r in rows], [r["error"] for r in rows], ls="none", marker=marker, ms=3.2,
                    mfc="k", mec="k", mew=0.4, zorder=4)
        best = front(e["mist2"])
        ax.plot([r["assemble_ms"] for r in best], [r["error"] for r in best], "-", lw=1.1, color="k", zorder=2)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_ylim(bottom, 3 * max(errors)), ax.set_xlim(0.85 * min(times), 1.9 * max(times))
        ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 200]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(numticks=7))
        ax.set_ylabel(r"relative error of $\lambda_{\min}$")
        ax.text(0.03, 0.05, PANELS[name], transform=ax.transAxes, fontweight="bold", fontsize=9.5)
        ax.tick_params(length=3, width=0.6)
        ax.grid(True, which="major", color="0.9", lw=0.5), ax.set_axisbelow(True)
    axes[-1, 0].set_xlabel("time of a repeated call of assemble [ms]")
    handles = [Line2D([], [], ls="--", lw=0.8, color="0.35", marker="o", ms=3.6, mfc="white", mec="k", mew=0.7,
                      label="MIST (core radius at the line)")]
    handles += [Line2D([], [], ls="none", marker=m, ms=3.2, mfc="k", mec="k", label=f"mist2: {a}")
                for a, m in MARKERS.items()]
    handles.append(Line2D([], [], ls="-", lw=1.1, color="k", label="mist2: fastest of every error"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, handlelength=2.2, columnspacing=1.0,
               labelspacing=0.3)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "convergence.pdf")
    print("wrote", HERE / "figures" / "convergence.pdf")


if __name__ == "__main__":
    out = HERE / "convergence.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    if "--plot" not in sys.argv:
        for name in sys.argv[1:] or list(CASES):
            entry = measure(name)
            if entry is not None:
                data[name] = entry
        out.write_text(json.dumps(data, indent=1))
        print("wrote", out)
    for name, entry in data.items():
        summary(name, entry)
    if data:
        plot(data)
