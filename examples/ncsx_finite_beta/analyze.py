"""Interface stability of the finite-beta NCSX SPECTRE equilibria.

    python examples/ncsx_finite_beta/analyze.py [--fast] [--no-ift]

Run on a GPU. For every runs/p*/ncsx_p*_opt.toml:

1. refine the SPECTRE equilibrium (Gauss-Newton to J^T F = 0; dogbox runs stop at |J^T F| ~ 1e-1
   relative) and write it with SPECTRE's writer as ncsx_p*_refined.h5 (mist.implicit);
2. its implicit-function-theorem tangent d eq/d pscale -> tangent_ift.npz;
3. force balance, local beta, the spectrum of the interface operator in the window WIDE (mist2): every
   negative eigenvalue with its bending and curvature parts, its leading harmonic and the interface that
   carries it; the same in the larger window WIDER, which shows how far the result depends on the window
   (skipped with --fast); ballooning m-scans (on the refined equilibrium);
4. d lambda/d pscale at every pscale by one forward-mode pass along the IFT tangent, for the lowest
   eigenvalue of the window WIDE and the most unstable ballooning branch; where neighbours at +-0.1 exist,
   the difference of their eigenvalues is reported as a cross-check.
Writes results.json and ncsx_beta.pdf next to this script. --no-ift analyses the SPECTRE output as is.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import mist as mx
import mist2
from mist import ballooning, geometry, implicit, pressure, sensitivity, symbol

HERE = Path(__file__).resolve().parent
N0 = -1  # family n = N0 (mod 3), n = N0 + 3 j
# The stability result is that of WIDE (1794 harmonics, n = -22..53), which holds the harmonics aligned with
# the field (n ~ -iota m, iota = -0.44..-0.68) up to m = 56 and both signs of m. WIDER (2592 harmonics,
# n = -25..68) shows what is left of the dependence on the window.
WIDE = dict(m_range=(-12, 56), j_range=(-7, 18))
WIDER = dict(m_range=(-12, 68), j_range=(-8, 23))
# Small windows of the finite-difference operator. They are too narrow for a stability result: a window that
# cuts the mode gives eigenvalues that move with it. gauge_check.py, ift_check.py and examples/mist2/compare.py
# use them to compare codes, derivatives and equilibrium families at low cost.
BASE = mx.Resolution(n0=N0, steps=10, grid=48, m_range=(-8, 8), j_range=(-2, 2))
FINE = mx.Resolution(n0=N0, steps=10, grid=56, m_range=(-11, 11), j_range=(-2, 2))
ALIGNED = mx.Resolution(n0=N0, steps=10, grid=48, m_range=(14, 30), j_range=(3, 8))
MS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
STEP = 0.10  # pscale spacing of the neighbour runs used for the equilibrium tangent
THETA0 = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]  # launch angles at zeta = 0 (theta = 0 outboard)
VERSION = 2  # of the analysis kept in runs/p*/analysis.json; results of another version are recomputed


def local_analysis(eq, periods=20.0):
    """Short-wavelength diagnostics per interface: drive statistics and ballooning m-scans."""
    th, ze = geometry.angle_grid(eq.nfp, 64)
    out = []
    for j in range(1, eq.regions):
        D, _, kc, da = (np.asarray(x) for x in symbol.interchange_threshold(eq, j, th, ze))
        scans = [ballooning.m_scan(eq, j, MS, t0, 0.0, periods, 48)[0].tolist() for t0 in THETA0]
        lam = np.array(scans)
        k = np.unravel_index(lam.argmin(), lam.shape)
        out.append(dict(D_min=float(D.min()), D_mean=float(np.average(D, weights=da)),
                        D_negative_area=float(np.average(D < 0, weights=da)),
                        kc_median=float(np.median(kc[D < 0])) if (D < 0).any() else 0.0,
                        ballooning=scans, ballooning_min=float(lam.min()), ballooning_m=MS[k[1]],
                        ballooning_theta0=THETA0[k[0]]))
    return out


def runs():
    """{pscale: run directory} for every finished SPECTRE run (it wrote its minimized equilibrium)."""
    out = {}
    for d in sorted((HERE / "runs").glob("p*")):
        if (d / f"ncsx_{d.name}_opt.h5").exists() and (d / f"ncsx_{d.name}_opt.toml").exists():
            out[float(d.name[1:])] = d
    return out


def prepare(d: Path, ift: bool):
    """Equilibrium file to analyse and (with ift) the IFT tangent file; computed once per SPECTRE run."""
    opt = d / f"ncsx_{d.name}_opt.h5"
    if not ift:
        return opt, None, None
    pol, tan, log = d / f"ncsx_{d.name}_refined.h5", d / "tangent_ift.npz", d / "ift.json"
    if not (tan.exists() and pol.exists() and tan.stat().st_mtime > opt.stat().st_mtime):
        t = time.time()
        fam = implicit.Family(d / f"ncsx_{d.name}_opt.toml")
        sol = fam.refine()
        fam.write_h5(sol, pol)
        T = fam.tangent(sol)
        implicit.save_tangent(T, tan)
        info = dict(refine=sol.history, linear_residual=T.linear_residual, fd_error=T.fd_error,
                    seconds=time.time() - t)
        log.write_text(json.dumps(info, indent=1))
        h = sol.history
        print(f"{d.name}: refined rms F {h[0]['rms_F']:.3e} -> {h[-1]['rms_F']:.3e}, rel grad "
              f"{h[0]['grad']:.1e} -> {h[-1]['grad']:.1e}; tangent linear residual {T.linear_residual:.2e} "
              f"({info['seconds']:.0f}s)", flush=True)
    return pol, tan, json.loads(log.read_text())


def resolution(eq, m_range, j_range):
    """Galerkin resolution of a window: angular grid from its width, radial elements from ``Resolution.rule``."""
    grid = max(48, 2 * max(m_range[1] - m_range[0], j_range[1] - j_range[0]) + 16)
    return mist2.Resolution(n0=N0, grid=grid, m_range=m_range, j_range=j_range).rule(eq)


def analyze_window(eq, m_range, j_range, keep=12):
    """Spectrum of one window: the lowest eigenvalues, their number below zero and, for the ``keep`` lowest
    negative ones, the leading harmonic, the interface that carries the mode and the bending and curvature
    parts. ``border`` is the weight of the lowest mode on the harmonics at the border of the window."""
    res = resolution(eq, m_range, j_range)
    op = mist2.assemble(eq, res)
    sp = mist2.spectrum(op.H, op.M)
    w, V, mn = np.asarray(sp.values), np.asarray(sp.vectors), np.asarray(op.mn)
    N, L = eq.interfaces, len(mn)
    M, Hb, Hc = (np.asarray(x) for x in (op.M, op.H_bend, op.H_curv))
    Hb, Hc = (Hb + Hb.conj().T) / 2, (Hc + Hc.conj().T) / 2
    border = ((mn[:, 0] == mn[:, 0].min()) | (mn[:, 0] == mn[:, 0].max())
              | (mn[:, 1] == mn[:, 1].min()) | (mn[:, 1] == mn[:, 1].max()))
    modes = []
    for k in range(max(1, min(keep, int((w < 0).sum())))):
        v = V[:, k]
        norm = np.real(v.conj() @ M @ v)
        block = lambda q: slice(q * L, (q + 1) * L)
        wj = np.array([np.real(v[block(q)].conj() @ M[block(q), block(q)] @ v[block(q)]) for q in range(N)])
        e = (np.abs(v.reshape(N, L)) ** 2).sum(0)
        lead = int(e.argmax())
        modes.append(dict(value=float(w[k]), lead=mn[lead].tolist(), lead_weight=float(e[lead] / e.sum()),
                          interface=int(wj.argmax()) + 1, interface_weight=float(wj.max() / wj.sum()),
                          bending=float(np.real(v.conj() @ Hb @ v) / norm),
                          curvature=float(np.real(v.conj() @ Hc @ v) / norm),
                          border=float(e[border].sum() / e.sum())))
    return dict(m_range=list(m_range), n_range=[int(mn[:, 1].min()), int(mn[:, 1].max())], harmonics=L,
                grid=res.grid, elements=res.elements, lowest=w[:12].tolist(), negative=int((w < 0).sum()),
                modes=modes)


def most_unstable_branch(local):
    j = int(np.argmin([x["ballooning_min"] for x in local]))
    return j + 1, float(local[j]["ballooning_m"]), local[j]["ballooning_theta0"]


def ballooning_fn(j, m, t0):
    return lambda e: ballooning.solve(e, j, m, theta0=t0, periods=20.0, points_per_period=48).values[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip the larger window")
    ap.add_argument("--no-ift", dest="ift", action="store_false",
                    help="analyse the SPECTRE output as is (no refinement, no IFT derivatives)")
    a = ap.parse_args()
    found = runs()
    if not found:
        raise SystemExit("no finished runs in runs/")
    results, eqs = {}, {}
    for p, d in found.items():
        t = time.time()
        h5, tan, ift_info = prepare(d, a.ift)
        eq = mx.load_equilibrium(str(h5))
        eqs[p] = eq
        cache = d / ("analysis.json" if a.ift else "analysis_raw.json")
        if cache.exists():
            c = json.loads(cache.read_text())
            if (c.get("h5_mtime") == h5.stat().st_mtime and ("wider" in c or a.fast)
                    and (tan is None or "dlambda_dpscale" in c) and c.get("version") == VERSION):
                results[p] = c
                print(f"pscale={p:.2f}: cached")
                continue
        fb = pressure.force_balance(eq)
        r = dict(pscale=p, equilibrium=h5.name, force_err=eq.meta["force_err"], beta=pressure.interface_beta(eq).tolist(),
                 force_balance_rel_rms=fb.relative_rms.tolist(), pressure_jump=fb.pressure_jump.tolist(),
                 wide=analyze_window(eq, **WIDE), ift=ift_info)
        r["local"] = local_analysis(eq)
        if not a.fast:
            r["wider"] = analyze_window(eq, **WIDER, keep=4)
        if tan is not None:
            T = implicit.load_tangent(tan, eq)
            j, m, t0 = most_unstable_branch(r["local"])
            val, jvp = mist2.sensitivity.directional_derivative(eq, resolution(eq, **WIDE), T.eq)
            bal = dict(zip(("value", "jvp"), sensitivity.total_derivative(ballooning_fn(j, m, t0), eq, T.eq)))
            r["dlambda_dpscale"] = {"wide": dict(value=float(val), jvp=float(jvp)),
                                    "ballooning": dict(bal, interface=j, m=m, theta0=t0)}
        r["h5_mtime"] = h5.stat().st_mtime
        r["version"] = VERSION
        cache.write_text(json.dumps(r))
        results[p] = r
        low = r["wide"]["modes"][0]
        print(f"pscale={p:.2f} lambda_min={low['value']:.6g} ({r['wide']['negative']} negative) "
              f"lead {tuple(low['lead'])} on interface {low['interface']} "
              f"bending={low['bending']:.3g} curvature={low['curvature']:.3g}"
              f"{', larger window ' + format(r['wider']['lowest'][0], '.6g') if 'wider' in r else ''} "
              f"{time.time() - t:.0f}s")
        for k, v in r.get("dlambda_dpscale", {}).items():
            print(f"   d lambda/d pscale [{k}] = {v['jvp']:.6g}  (lambda = {v['value']:.6g})")
        for j, loc in enumerate(r["local"]):
            print(f"   interface {j + 1}: D_min={loc['D_min']:+.4f} <D>={loc['D_mean']:+.4f} "
                  f"ballooning min={loc['ballooning_min']:+.5f} at m={loc['ballooning_m']}")

    # Cross-check: difference of neighbouring runs (same branch definitions as at the centre point).
    for p in list(results):
        lo, hi = round(p - STEP, 2), round(p + STEP, 2)
        dd = results[p].get("dlambda_dpscale")
        if dd and lo in results and hi in results:
            b = dd["ballooning"]
            fn = ballooning_fn(b["interface"], b["m"], b["theta0"])
            fd = {"wide": (results[hi]["wide"]["lowest"][0] - results[lo]["wide"]["lowest"][0]) / (hi - lo),
                  "ballooning": (float(fn(eqs[hi])) - float(fn(eqs[lo]))) / (hi - lo)}
            for k, v in fd.items():
                dd[k]["neighbour_difference"] = v
                print(f"pscale={p:.2f} [{k}]: JVP(IFT)={dd[k]['jvp']:.6g}  neighbour difference={v:.6g}")

    (HERE / "results.json").write_text(json.dumps({f"{k:.2f}": v for k, v in results.items()}, indent=1))
    plot(results)


def plot(results):
    ps = sorted(results)
    low = {p: results[p]["wide"]["modes"][0] for p in ps}
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = ax.ravel()
    name = lambda w: "window ${}\\leq m\\leq {}$, ${}\\leq n\\leq {}$".format(*w["m_range"], *w["n_range"])
    ax[0].plot(ps, [low[p]["value"] for p in ps], "o-", c="C0", label=name(results[ps[0]]["wide"]))
    if all("wider" in results[p] for p in ps):
        ax[0].plot(ps, [results[p]["wider"]["lowest"][0] for p in ps], "x", c="C1", ms=8,
                   label=name(results[ps[0]]["wider"]))
    ax[0].plot(ps, [min(x["ballooning_min"] for x in results[p]["local"]) for p in ps], "v-", c="C3",
               label=f"ballooning equation, lowest of $m\\leq{MS[-1]}$ on all interfaces")
    ax[0].axhline(0, c="k", lw=0.7)
    ax[0].set(xlabel="pscale (multiplier of the pressure profile)", ylabel=r"$\lambda$",
              title=f"Lowest eigenvalue, family $n = {N0}$ (mod 3)")
    ax[0].legend(fontsize=8)
    for key, mark in [("bending", "o-"), ("curvature", "s-"), ("value", "k^--")]:
        ax[1].plot(ps, [low[p][key] for p in ps], mark, label="total" if key == "value" else key)
    ax[1].axhline(0, c="k", lw=0.7)
    ax[1].set(xlabel="pscale", ylabel="Rayleigh quotient", title="Lowest mode: bending and curvature parts")
    ax[1].legend(fontsize=8)
    for p in ps:
        b = [loc["ballooning_min"] for loc in results[p]["local"]]
        ax[2].plot(np.arange(1, len(b) + 1), b, "o-", label=f"pscale {p:.2f}")
    ax[2].axhline(0, c="k", lw=0.7)
    ax[2].set(xlabel="Interface", ylabel=r"lowest $\lambda$ of the scan",
              title=f"Interface ballooning equation, $m\\leq{MS[-1]}$, four field lines")
    ax[2].set_xticks(np.arange(1, len(b) + 1))
    ax[2].legend(fontsize=7)
    dp = [p for p in ps if "dlambda_dpscale" in results[p]]
    for k, (key, lab) in enumerate([("wide", "lowest eigenvalue"), ("ballooning", "ballooning branch")]):
        ax[3].plot(dp, [results[p]["dlambda_dpscale"][key]["jvp"] for p in dp], "o-", c=f"C{k}",
                   label=f"{lab}: forward pass along the IFT tangent")
        nd = [(p, results[p]["dlambda_dpscale"][key]["neighbour_difference"]) for p in dp
              if "neighbour_difference" in results[p]["dlambda_dpscale"][key]]
        if nd:
            ax[3].plot(*zip(*nd), "s", mfc="none", c=f"C{k}", ms=9, label=f"{lab}: difference of the neighbours")
    ax[3].axhline(0, c="k", lw=0.7)
    ax[3].set(xlabel="pscale", ylabel=r"d$\lambda$/d pscale", title="Derivative with respect to the pressure")
    ax[3].legend(fontsize=7)
    fig.savefig(HERE / "ncsx_beta.pdf")


if __name__ == "__main__":
    main()
