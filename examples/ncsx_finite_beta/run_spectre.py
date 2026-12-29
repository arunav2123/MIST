"""Finite-beta NCSX equilibria with SPECTRE: pressure-scale scan by continuation.

    export SPECTRE_DRIVER=/path/to/spectre/scripts/run/calc_spectre_eq.py
    python examples/ncsx_finite_beta/run_spectre.py 1.00                        # from the SPECTRE test input
    python examples/ncsx_finite_beta/run_spectre.py 0.90 1.10 --init runs/p1.00/ncsx_p1.00_opt.toml

Each pressure scale p runs in runs/p<p>/ with the input pressure profile multiplied by p (pscale = p);
the current profile (Lconstraint = 3: volume currents and curtor) and toroidal fluxes are held fixed.
The minimized equilibrium is runs/p<p>/ncsx_p<p>_opt.h5 and its input with the final interfaces is
ncsx_p<p>_opt.toml, which ``--init`` accepts for continuation to the next pressure.
--mpi N runs SPECTRE on N ranks (MPI over the regions, OpenMP threads per rank).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import tomlkit

HERE = Path(__file__).resolve().parent


def prepare(p: float, init: Path, out: Path, max_niter: int | None, gtol: float | None) -> Path:
    doc = tomlkit.parse(init.read_text())
    doc["physics"]["pscale"] = float(p)
    if max_niter is not None:
        doc["minimization"]["max_niter"] = max_niter
    if gtol is not None:
        doc["minimization"]["gtol"] = gtol
    doc["minimization"]["resume"] = False
    out.mkdir(parents=True, exist_ok=True)
    toml = out / f"ncsx_p{p:.2f}.toml"
    toml.write_text(tomlkit.dumps(doc))
    return toml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pscale", type=float, nargs="+")
    ap.add_argument("--init", type=Path, default=HERE / "ncsx_fixb_base.toml")
    ap.add_argument("--max-niter", type=int, default=80, help="cap; force balance is checked afterwards")
    ap.add_argument("--gtol", type=float)
    ap.add_argument("--mpi", type=int, default=0,
                    help="MPI ranks (mpirun -np N; SPECTRE distributes volumes); 0 runs serially")
    a = ap.parse_args()
    driver = os.environ.get("SPECTRE_DRIVER")
    if not driver:
        sys.exit("set SPECTRE_DRIVER to scripts/run/calc_spectre_eq.py of the SPECTRE source tree")
    init = a.init if a.init.is_absolute() else (HERE / a.init)
    for p in a.pscale:
        run = HERE / "runs" / f"p{p:.2f}"
        toml = prepare(p, init, run, a.max_niter, a.gtol)
        t = time.time()
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        with open(run / "run.log", "w") as log:
            cmd = [sys.executable, driver, toml.name]
            if a.mpi:
                cmd = ["mpirun", "-np", str(a.mpi), "--bind-to", "none"] + cmd
            r = subprocess.run(cmd, cwd=run, stdout=log, stderr=subprocess.STDOUT,
                               env=env)
        print(f"pscale={p:.2f} exit={r.returncode} {time.time() - t:.0f}s -> {run}")


if __name__ == "__main__":
    main()
