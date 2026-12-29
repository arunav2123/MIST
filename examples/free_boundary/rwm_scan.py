"""Resistive wall scan: growth rates of the wall modes against the position of the wall (GPU job).

    python examples/free_boundary/rwm_scan.py [cylinder w7x_vacuum tokamak]

A thin resistive wall is moved through the vacuum region (radial coordinate 0 = plasma boundary, 1 =
computational boundary, which stays perfectly conducting). For every position: the lowest eigenvalue with
the wall perfectly conducting and with it removed, whether the wall-time ordering applies, the number of
growing wall modes and the rates gamma mu0 sigma d.

cylinder: the benchmark of tests/test_cylinder.py (two plasma regions with current, vacuum, wall), which
has one resistive wall mode (m = 2); its exact growth rate is printed beside the computed one.
"""
import json
import sys
from pathlib import Path

import numpy as np

import mist as mx
from mist.wall import resistive_wall

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
WALLS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CASES = {
    # windows: dict of Resolution keywords
    "cylinder": [dict(n0=50, m_range=(2, 4), j_range=(-1, 1), steps=16, grid=32)],
    "w7x_vacuum": [dict(n0=1, m_range=(-6, 6), j_range=(-2, 2), steps=12, grid=64),
                   dict(n0=2, m_range=(-6, 6), j_range=(-2, 2), steps=12, grid=64)],
    "tokamak": [dict(n0=n, m_range=(-10, 10), j_range=(0, 0), steps=12, grid=64) for n in (1, 2, 3)],
}
CYL_RADII = np.array([0.7, 1.0, 1.6])
CYL_R0, CYL_NFP = 100.0, 100


def load(case):
    if case == "cylinder":
        from tests import cylinder as cyl

        regions = [cyl.Region(0.8, 1.0), cyl.Region(-0.6, 1.0, 0.2), cyl.Region(0, 0.95, 0.5)]
        eq = cyl.torus_equilibrium(CYL_RADII, regions, CYL_R0, CYL_NFP, free=True)

        def exact(mn, wall):
            r_w = CYL_RADII[1] + wall * (CYL_RADII[2] - CYL_RADII[1])
            return max(cyl.resistive_wall_rate(int(m), -n / CYL_R0, CYL_RADII, regions, r_w) for m, n in mn)

        return eq, exact
    path = HERE / case / f"{case}_opt.h5"
    if not path.exists():
        print(f"{case}: no equilibrium (run run_freeb.py first)")
        return None, None
    return mx.load_equilibrium(str(path)), None


def run(case):
    eq, exact = load(case)
    if eq is None:
        return None
    print(f"\n=== {case}: Nfp = {eq.nfp}, plasma regions = {eq.plasma_regions}, axisymmetric = {eq.axisymmetric}")
    out = []
    for kw in CASES[case]:
        print(f"\nwindow n0 = {kw['n0']}, m {kw['m_range'][0]}..{kw['m_range'][1]}, "
              f"j {kw['j_range'][0]}..{kw['j_range'][1]}")
        print("  wall  lambda_min: conducting   removed    applies  growing   gamma mu0 sigma d: largest, 2nd"
              + ("      exact largest" if exact else "") + "   dominant (m, n)")
        rows = []
        for wall in WALLS:
            rw = resistive_wall(eq, mx.Resolution(wall=wall, **kw))
            l = int(np.argmax(np.abs(rw.flux[:, 0])))
            row = dict(wall=wall, ideal_wall=float(rw.ideal_wall[0]), no_wall=float(rw.no_wall[0]), valid=rw.valid,
                       growing=rw.unstable, rates=rw.rates[:6].tolist(), slowest=float(rw.rates[-1]),
                       skew=rw.skew, dominant=[int(v) for v in rw.mn[l]],
                       negative_conducting=int((rw.ideal_wall < 0).sum()), negative_removed=int((rw.no_wall < 0).sum()))
            if exact:
                row["exact"] = float(exact(rw.mn, wall))
            rows.append(row)
            print(f"  {wall:4.2f}   {row['ideal_wall']:+.4e}  {row['no_wall']:+.4e}   {str(rw.valid):5s}   {rw.unstable:3d}     "
                  f"{rw.rates[0]:+.5e} {rw.rates[1]:+.5e}"
                  + (f"   {row['exact']:+.5e}" if exact else "") + f"   ({row['dominant'][0]}, {row['dominant'][1]})")
        out.append(dict(window={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}, walls=rows))
    return out


if __name__ == "__main__":
    summary = {c: run(c) for c in (sys.argv[1:] or list(CASES))}
    (HERE / "rwm_scan.json").write_text(json.dumps(summary, indent=1))
    print("\nwrote", HERE / "rwm_scan.json")
