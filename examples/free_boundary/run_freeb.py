"""Free-boundary SPECTRE equilibria for the vacuum-region tests of MIST.

    export SPECTRE_DRIVER=/path/to/spectre/scripts/run/calc_spectre_eq.py
    python examples/free_boundary/run_freeb.py w7x_vacuum --mpi 3
    python examples/free_boundary/run_freeb.py tokamak --mpi 9

Both inputs ship with SPECTRE (external/spectre/tests); they are copied here and converged.

w7x_vacuum  Nfp = 5, two plasma volumes and the vacuum region, p = 0, no currents (mu = 0 everywhere):
            a vacuum field with a free plasma boundary. Null test: every eigenvalue must be >= 0.
            Run at Mpol = 6, Ntor = 4 (the shipped input has 3, 2).
tokamak     Nfp = 1, axisymmetric, eight plasma volumes and the vacuum region, finite pressure and
            toroidal current. Toroidal mode numbers n != 0 decouple.

--passes N restarts the minimization N - 1 times from its own result; --resume continues an existing run.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import tomlkit

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[1] / "external" / "spectre" / "tests"
CASES = {
    "w7x_vacuum": TESTS / "fixed_points" / "test_freeb_w7x.toml",
    "tokamak": TESTS / "compare" / "G3V8L3Free" / "input.toml",
}
# The W7-X-like input ships at Mpol = 3, Ntor = 2, where the force residual cannot fall below 1e-2.
# It is raised here; at Mpol = 6, Ntor = 4 the residual reaches 1e-4.
RESOLUTION = {
    "w7x_vacuum": dict(mpol=6, ntor=4, lrad_add=4),
}


def prepare(case: str, max_niter: int, restart: bool) -> Path:
    # restart: continue from the previous result (the normal field on the computational boundary is
    # updated with every force evaluation, so the minimizer can stall and a restart moves it on)
    source = HERE / case / f"{case}_opt.toml" if restart else CASES[case]
    doc = tomlkit.parse(source.read_text())
    if not restart and case in RESOLUTION:
        r = RESOLUTION[case]
        ph = doc["physics"]
        ph["mpol"] = r["mpol"]
        ph["ntor"] = r.get("ntor", int(ph["ntor"]))
        ph["lrad"] = [int(v) + r["lrad_add"] for v in ph["lrad"]]
    # SPECTRE's field solve has its own update of the plasma normal field on the computational boundary
    # (LautoinitBn, mfreeits). It also runs in the final solve that writes the HDF5 file, where it replaces
    # the converged normal field by a first estimate, so the saved vacuum field is out of force balance at
    # the plasma boundary. Switch it off: the minimizer updates the normal field before every force
    # evaluation, and the file then holds the state it converged to.
    doc["numeric"]["lautoinitbn"] = 0
    doc["global"]["mfreeits"] = 0
    mini = doc.get("minimization") or tomlkit.table()
    mini.update(dict(method="dogbox", objective="freal", max_niter=max_niter, resume=False, save_xin_fixb=True,
                     gtol=1e-13, xtol=1e-22, ftol=1e-13))
    doc["minimization"] = mini
    run = HERE / case
    run.mkdir(parents=True, exist_ok=True)
    (run / f"{case}.toml").write_text(tomlkit.dumps(doc))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=list(CASES))
    ap.add_argument("--max-niter", type=int, default=60)
    ap.add_argument("--mpi", type=int, default=0)
    ap.add_argument("--passes", type=int, default=1, help="number of minimizations, each restarted from the last")
    ap.add_argument("--resume", action="store_true", help="start from the existing <case>_opt.toml")
    a = ap.parse_args()
    driver = os.environ.get("SPECTRE_DRIVER")
    if not driver:
        sys.exit("set SPECTRE_DRIVER to scripts/run/calc_spectre_eq.py of the SPECTRE source tree")
    for k in range(a.passes):
        run = prepare(a.case, a.max_niter, restart=k > 0 or a.resume)
        cmd = [sys.executable, driver, f"{a.case}.toml"]
        if a.mpi:
            cmd = ["mpirun", "-np", str(a.mpi), "--bind-to", "none"] + cmd
        t = time.time()
        with open(run / "run.log", "w" if k == 0 else "a") as log:
            r = subprocess.run(cmd, cwd=run, stdout=log, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONUNBUFFERED="1"))
        last = [l for l in (run / "run.log").read_text().splitlines() if l.startswith("iter")][-1]
        print(f"case {a.case} pass {k + 1} exit={r.returncode} {time.time() - t:.0f}s  {' '.join(last.split()[:10])}")
        if r.returncode:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
