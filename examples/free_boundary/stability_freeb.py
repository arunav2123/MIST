"""Stability of the free-boundary SPECTRE equilibria with the vacuum region and a conducting wall (GPU job).

    python examples/free_boundary/stability_freeb.py

For each case: force balance on every interface including the plasma boundary, then the global spectrum
for several wall positions (radial coordinate of the vacuum region; 1 = computational boundary) and for
the plasma boundary held fixed. Checks printed with each table:

* the Hessian is Hermitian (skew small);
* moving the wall inwards never lowers an eigenvalue, and the fixed boundary is an upper bound;
* w7x_vacuum (no pressure, no current): no negative eigenvalue (a vacuum field is a minimum of the energy).

Then the same windows with a thin resistive wall at RESISTIVE_WALL of the vacuum region and the
computational boundary as the conducting wall behind it: rates gamma mu0 sigma d of the wall modes.
"""
import json
import sys
from pathlib import Path

import numpy as np

import mist as mx
from mist import pressure
from mist.eig import interface_weights
from mist.wall import resistive_wall

HERE = Path(__file__).resolve().parent
WALLS = (1.0, 0.75, 0.5, 0.25, 0.1)
RESISTIVE_WALL = 0.5
CASES = {
    # windows: (n0, m_range, j_range)
    "w7x_vacuum": [(1, (-6, 6), (-2, 2)), (2, (-6, 6), (-2, 2))],
    "tokamak": [(1, (-10, 10), (0, 0)), (2, (-10, 10), (0, 0)), (3, (-10, 10), (0, 0))],
}


def find(case):
    for name in (f"{case}_opt.h5", f"{case}_end.h5", f"{case}.h5"):
        if (HERE / case / name).exists():
            return HERE / case / name
    return None


def run(case):
    path = find(case)
    if path is None:
        print(f"{case}: no equilibrium (run run_freeb.py first)")
        return None
    eq = mx.load_equilibrium(str(path))
    N = eq.interfaces
    print(f"\n=== {case}: {path.name}  Nfp = {eq.nfp}  plasma regions = {eq.plasma_regions}  free = {eq.free}  "
          f"axisymmetric = {eq.axisymmetric}  ForceErr = {eq.meta['force_err']:.2e}")
    print("mu      ", " ".join(f"{v:+.4f}" for v in np.asarray(eq.mu)))
    print("pressure", " ".join(f"{v:.3e}" for v in np.asarray(eq.pressure)))
    fb = pressure.force_balance(eq)
    print("force balance [[p + B^2/2]], relative rms per interface (last = plasma boundary):")
    print("        ", " ".join(f"{v:.1e}" for v in fb.relative_rms))
    out = dict(equilibrium=str(path.relative_to(HERE.parents[1])), nfp=eq.nfp, plasma_regions=eq.plasma_regions, mu=np.asarray(eq.mu).tolist(),
               force_balance=fb.relative_rms.tolist(), windows=[])
    for n0, mr, jr in CASES[case]:
        kw = dict(n0=n0, m_range=mr, j_range=jr, steps=12, grid=64)
        res0 = mx.Resolution(**kw)
        res0.check(eq)
        rows, spectra = [], []
        for wall in WALLS:
            op = mx.assemble(eq, mx.Resolution(wall=wall, **kw))
            sp = mx.spectrum(op.H, op.M)
            lam = np.asarray(sp.values)
            w = np.asarray(interface_weights(sp.vectors[:, 0], op.M, N))
            rows.append(dict(wall=wall, lowest=lam[:4].tolist(), negative=int((lam < 0).sum()), skew=float(sp.skew),
                             boundary_weight=float(w[-1])))
            spectra.append(lam)
        fx = eq.fixed_boundary()
        opf = mx.assemble(fx, mx.Resolution(**kw))
        spf = mx.spectrum(opf.H, opf.M)
        lamf = np.asarray(spf.values)
        print(f"\nwindow n0 = {n0}, m {mr[0]}..{mr[1]}, j {jr[0]}..{jr[1]}: {len(spectra[0])} modes")
        print("  wall    lambda_min     2nd          3rd       negative   skew     weight on plasma boundary")
        for r in rows:
            l = r["lowest"]
            print(f"  {r['wall']:4.2f}  {l[0]:+.4e}  {l[1]:+.4e}  {l[2]:+.4e}   {r['negative']:4d}   {r['skew']:.1e}   "
                  f"{r['boundary_weight']:.2f}")
        print(f"  fixed {lamf[0]:+.4e}  {lamf[1]:+.4e}  {lamf[2]:+.4e}   {int((lamf < 0).sum()):4d}   {float(spf.skew):.1e}")
        # Monotonicity (Courant): every ordered eigenvalue rises as the wall moves in.
        tol = 1e-8 * np.abs(spectra[0]).max()
        mono = all(np.all(spectra[i + 1] - spectra[i] >= -tol) for i in range(len(spectra) - 1))
        # The fixed boundary constrains one interface (L unknowns fewer): interlacing bound on the lowest.
        bound = bool(lamf[0] >= spectra[-1][0] - tol)
        print(f"  every eigenvalue rises as the wall moves in: {mono};  fixed boundary is an upper bound: {bound}")
        rw = resistive_wall(eq, mx.Resolution(wall=RESISTIVE_WALL, **kw))
        i_wall = WALLS.index(RESISTIVE_WALL)
        # Consistency of the wall blocks: no wall flux = conducting wall there, wall flux eliminated =
        # conducting wall on the computational boundary.
        d_ideal = float(np.abs(rw.ideal_wall - spectra[i_wall]).max() / np.abs(spectra[i_wall]).max())
        d_open = float(np.abs(rw.no_wall - spectra[0]).max() / np.abs(spectra[0]).max())
        print(f"  resistive wall at {RESISTIVE_WALL}: lowest eigenvalue with it perfectly conducting "
              f"{rw.ideal_wall[0]:+.4e}, removed {rw.no_wall[0]:+.4e};  skew {rw.skew:.1e}")
        print(f"    spectra reproduced: conducting {d_ideal:.1e}, removed {d_open:.1e} (relative)")
        print(f"    wall-time ordering applies: {rw.valid};  growing wall modes: {rw.unstable};  "
              f"negative eigenvalues with the wall removed: {int((rw.no_wall < 0).sum())}")
        print("    gamma mu0 sigma d [1/m], largest:", " ".join(f"{v:+.4e}" for v in rw.rates[:4]),
              " smallest:", f"{rw.rates[-1]:+.4e}")
        out["windows"].append(dict(n0=n0, m_range=mr, j_range=jr, walls=rows, fixed=lamf[:4].tolist(),
                                   fixed_negative=int((lamf < 0).sum()), monotone=bool(mono), bounded=bound,
                                   resistive_wall=dict(wall=RESISTIVE_WALL, outer=1.0, valid=rw.valid,
                                                       growing=rw.unstable, rates=rw.rates[:6].tolist(),
                                                       slowest_decay=float(rw.rates[rw.rates < 0].max(initial=-np.inf)),
                                                       ideal_wall=rw.ideal_wall[:4].tolist(),
                                                       no_wall=rw.no_wall[:4].tolist(), skew=rw.skew,
                                                       reproduced=[d_ideal, d_open])))
    return out


if __name__ == "__main__":
    summary = {c: run(c) for c in (sys.argv[1:] or list(CASES))}
    (HERE / "freeb_stability.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", HERE / "freeb_stability.json")
