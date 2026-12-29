"""MIST 2.0 against MIST on the equilibria of the repository: eigenvalues, the Hessian and the time of a call (GPU job).

    python examples/mist2/compare.py [g3v08 tokamak w7x_vacuum ncsx]

``mist2.assemble`` solves the region problem by Galerkin spectral elements, ``mist.assemble`` by collocation. Both
are run in the windows and with the walls of the existing studies:

  g3v08       tests/data/G3V08L3Fi_compare.h5 (fixed boundary) in the default window of ``mist.Resolution``;
  tokamak,    the free-boundary equilibria tests/data/tokamak_opt.h5 and w7x_vacuum_opt.h5 in the windows of ``FREE``
  w7x_vacuum  with each conducting wall of ``WALLS`` (radial coordinate of the vacuum region), and with the plasma
              boundary held fixed;
  ncsx        every equilibrium of the NCSX pressure scan, tests/data/ncsx_p*_refined.h5, in a window centred on
              m = 0 and in a field-aligned one (``NCSX``).

Four radial settings (``SETTINGS``): MIST at its default (14 steps, conducting core of radius 1e-2 at the axis) and
converged (112 steps, core 1e-4); mist2 at its default (two elements of order 6 in every region, a Zernike element
on the axis region whose order follows the window) and with a small Zernike element (order 6 on r <= 0.1, three
annular elements outside it). For every case and setting: the four lowest eigenvalues of H on M, the number of
negative eigenvalues, the time of a repeated call of ``assemble`` (shortest of ``REPEAT``, compilation excluded)
and the difference of H from converged MIST, |H - H_c| / |H_c| in the Frobenius norm. The H of MIST is not
Hermitian and its eigenvalues are those of the Hermitian part, which mist2 assembles directly: H_c is that part.
Where ``mist2.Resolution.rule`` asks for more elements than the default (windows with large poloidal mode numbers:
the field-aligned window of NCSX), that setting is a fifth one, ``RULE``.

Thin resistive wall (tokamak, w7x_vacuum): the rates gamma mu0 sigma d of ``resistive_wall`` of both codes with the
wall at ``RESISTIVE_WALL`` of the vacuum region and the conductor on the computational boundary, and their
largest relative difference from converged MIST.

Prints two tables and whether the four settings count the same number of negative eigenvalues in every case, and
writes compare.json. Equilibria that are not present are skipped; cases named on the command line replace their
entries of an existing compare.json.
"""
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

import mist as mx
import mist2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "tests" / "data"

SETTINGS = {  # label: (package, radial keywords of its Resolution)
    "mist": (mx, dict(steps=14, cut=1e-2)),
    "mist_converged": (mx, dict(steps=112, cut=1e-4)),
    "mist2": (mist2, dict()),
    "mist2_disc": (mist2, dict(axis_order=6, axis_radius=0.1, axis_elements=3)),
}
REFERENCE = "mist_converged"
RULE = "mist2_rule"  # mist2.Resolution(window).rule(eq), where it is not the default
RESISTIVE_WALL, OUTER = 0.5, 1.0
WALLS = (1.0, 0.75, 0.5, 0.25, 0.1)
FREE = {  # windows of the free-boundary cases: (n0, m_range, j_range)
    "w7x_vacuum": [(1, (-6, 6), (-2, 2)), (2, (-6, 6), (-2, 2))],
    "tokamak": [(1, (-10, 10), (0, 0)), (2, (-10, 10), (0, 0)), (3, (-10, 10), (0, 0))],
}
REPEAT = 5
G3V08 = dict(n0=-1, m_range=(3, 9), j_range=(-3, 3), grid=48)  # mist.Resolution(): m0 = 6, band = 3
NCSX = {"centred": dict(n0=-1, m_range=(-8, 8), j_range=(-2, 2), grid=48),
        "aligned": dict(n0=-1, m_range=(14, 30), j_range=(3, 8), grid=48)}


def load(path):
    """The equilibrium of a file of the repository, or None with a message if the file is not present."""
    if not path.exists():
        print(f"{path.relative_to(ROOT)}: not present, skipped")
        return None
    return mx.load_equilibrium(str(path))


def g3v08():
    path = ROOT / "tests/data/G3V08L3Fi_compare.h5"
    eq = load(path)
    return [] if eq is None else [dict(label="g3v08", path=path, eq=eq, window=G3V08, wall=None)]


def free_boundary(case):
    """The windows of ``FREE`` with each conducting wall of ``WALLS`` and with the plasma boundary fixed."""
    path = DATA / f"{case}_opt.h5"
    eq = load(path)
    out = []
    for n0, mr, jr in FREE[case] if eq is not None else []:
        window = dict(n0=n0, m_range=mr, j_range=jr, grid=64)
        out += [dict(label=f"{case} n0={n0} wall {wall:.2f}", path=path, eq=eq, window=window, wall=wall)
                for wall in WALLS]
        out.append(dict(label=f"{case} n0={n0} fixed", path=path, eq=eq.fixed_boundary(), window=window, wall=None))
    return out


def pressure_scan():
    out = []
    for path in sorted(DATA.glob("ncsx_p*_refined.h5")):
        p = float(path.name.split("_")[1][1:])
        eq = load(path)
        if eq is not None:
            out += [dict(label=f"ncsx p={p:.2f} {name}", path=path, eq=eq, window=window, wall=None)
                    for name, window in NCSX.items()]
    return out


CASES = {"g3v08": g3v08, "tokamak": lambda: free_boundary("tokamak"), "w7x_vacuum": lambda: free_boundary("w7x_vacuum"),
         "ncsx": pressure_scan}


def timed(fn):
    """Result of fn() and the shortest time in seconds of ``REPEAT`` calls after the first one, which compiles."""
    out = fn()
    jax.block_until_ready((out.H, out.M))
    best = np.inf
    for _ in range(REPEAT):
        t = time.perf_counter()
        op = fn()
        jax.block_until_ready((op.H, op.M))
        best = min(best, time.perf_counter() - t)
    return out, best


def hermitian(a):
    a = np.asarray(a)
    return (a + a.conj().T) / 2


def compare(case):
    """One entry of compare.json: the case and, for every setting, eigenvalues, time and difference of H."""
    eq, window, wall = case["eq"], case["window"], case["wall"]
    position = {} if wall is None else dict(wall=wall)
    settings = {label: code.Resolution(**window, **radial, **position) for label, (code, radial) in SETTINGS.items()}
    rule = settings["mist2"].rule(eq)
    if rule != settings["mist2"]:
        settings[RULE] = rule
    rows, H = {}, {}
    for label, res in settings.items():
        code = mist2 if isinstance(res, mist2.Resolution) else mx
        res.check(eq)
        op, seconds = timed(lambda: code.assemble(eq, res))
        w = np.asarray(mx.generalized_eigh(op.H, op.M)[0])
        H[label] = hermitian(op.H)
        rows[label] = dict(lowest=w[:4].tolist(), negative=int((w < 0).sum()), largest=float(np.abs(w).max()),
                           assemble_ms=1e3 * seconds)
    for label, row in rows.items():
        row["H_difference"] = float(np.linalg.norm(H[label] - H[REFERENCE]) / np.linalg.norm(H[REFERENCE]))
    L = len(op.mn)
    return dict(case=case["label"], equilibrium=str(case["path"].relative_to(ROOT)),
                boundary="fixed" if wall is None else "free", wall=wall, window=window, harmonics=L,
                unknowns=int(op.H.shape[0]), zernike_order=rule.zernike_order, rule_elements=rule.elements, **rows,
                negative_agree=len({row["negative"] for row in rows.values()}) == 1)


def wall_modes(case):
    """One entry of the resistive-wall list: the rates of every setting, largest first."""
    eq, window = case["eq"], case["window"]
    rows, rates = {}, {}
    for label, (code, radial) in SETTINGS.items():
        rw = code.resistive_wall(eq, code.Resolution(**window, **radial, wall=RESISTIVE_WALL), OUTER)
        rates[label] = np.asarray(rw.rates)
        rows[label] = dict(rates=rw.rates[:6].tolist(), slowest=float(rw.rates[-1]), growing=rw.unstable,
                           valid=rw.valid, ideal_wall=float(rw.ideal_wall[0]), no_wall=float(rw.no_wall[0]))
    for label, row in rows.items():
        row["difference"] = float(np.abs(rates[label] / rates[REFERENCE] - 1).max())
    return dict(case=case["label"].split(" wall")[0], equilibrium=str(case["path"].relative_to(ROOT)), window=window,
                wall=RESISTIVE_WALL, outer=OUTER, **rows)


def tables(entries, walls):
    names = list(SETTINGS)
    others = [s for s in names if s != REFERENCE]
    print("\nSettings: " + "; ".join(f"{s}: {SETTINGS[s][1] or 'default'}" for s in names))
    print("\nNumber of negative eigenvalues at the four settings in this order (*: they differ), and lambda_min")
    print(f"{'case':30s} {'L':>4s}  {'negative':20s}" + "".join(f"{s:>17s}" for s in names))
    for e in entries:
        print(f"{e['case']:30s} {e['harmonics']:4d}  " + "".join(f"{e[s]['negative']:4d}" for s in names)
              + ("    " if e["negative_agree"] else " *  ") + "".join(f"{e[s]['lowest'][0]:+17.8e}" for s in names))
    print("\n|H - H_c| / |H_c| with H_c the Hermitian part of converged MIST | lambda_min / (that of converged MIST) "
          "- 1 | time of a repeated call of assemble [ms]")
    print(f"{'case':30s}" + "".join(f"{s:>12s}" for s in others) + " |" + "".join(f"{s:>12s}" for s in others) + " |"
          + "".join(f"{s:>15s}" for s in names))
    for e in entries:
        ref = e[REFERENCE]["lowest"][0]
        print(f"{e['case']:30s}" + "".join(f"{e[s]['H_difference']:12.1e}" for s in others) + " |"
              + "".join(f"{e[s]['lowest'][0] / ref - 1:+12.1e}" for s in others) + " |"
              + "".join(f"{e[s]['assemble_ms']:15.2f}" for s in names))
    ruled = [e for e in entries if RULE in e]
    if ruled:
        print("\nmist2.Resolution.rule, where it is not the default: elements per annular region, negative "
              "eigenvalues, lambda_min, then as above")
        for e in ruled:
            r = e[RULE]
            print(f"{e['case']:30s} {e['rule_elements']:3d} {r['negative']:5d} {r['lowest'][0]:+17.8e} "
                  f"{r['H_difference']:12.1e} |{r['lowest'][0] / e[REFERENCE]['lowest'][0] - 1:+12.1e} |"
                  f"{r['assemble_ms']:15.2f}")
    if walls:
        print(f"\nResistive wall at {RESISTIVE_WALL} of the vacuum region, conductor at {OUTER}: gamma mu0 sigma d "
              "[1/m], and the largest |rate / (that of converged MIST) - 1| over all rates")
        print(f"{'case':18s} {'setting':15s} growing  valid  largest rates")
        for e in walls:
            for s in names:
                r = e[s]
                print(f"{e['case']:18s} {s:15s} {r['growing']:5d}   {str(r['valid']):5s}  "
                      + " ".join(f"{v:+.7e}" for v in r["rates"][:3]) + f"   {r['difference']:.1e}")
    bad = [e["case"] for e in entries if not e["negative_agree"]]
    print(f"\nnegative eigenvalues: all settings agree in {len(entries) - len(bad)} of {len(entries)} cases"
          + (f"; they differ (*) in: {', '.join(bad)}" if bad else ""))


if __name__ == "__main__":
    selected = sys.argv[1:] or list(CASES)
    out = HERE / "compare.json"
    old = json.loads(out.read_text()) if out.exists() else dict(cases=[], resistive_wall=[])
    group = lambda e: e["case"].split()[0]
    entries = [e for e in old["cases"] if group(e) not in selected]
    walls = [e for e in old["resistive_wall"] if group(e) not in selected]
    for name in selected:
        cases = CASES[name]()
        for case in cases:
            entries.append(compare(case))
            print(f"{case['label']}: done", flush=True)
        walls += [wall_modes(case) for case in cases if case["wall"] == RESISTIVE_WALL]
    tables(entries, walls)
    settings = {s: dict(code=code.__name__, version=code.__version__, **radial)
                for s, (code, radial) in SETTINGS.items()}
    settings[RULE] = dict(code="mist2", version=mist2.__version__, rule=True)
    out.write_text(json.dumps(dict(settings=settings, reference=REFERENCE, device=str(jax.devices()[0]), cases=entries,
                                   resistive_wall=walls), indent=1))
    print("\nwrote", out)
