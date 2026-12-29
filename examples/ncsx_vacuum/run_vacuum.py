"""True vacuum NCSX equilibrium with SPECTRE (mu = 0, p = 0, no sheet currents), two stages.

    export SPECTRE_DRIVER=/path/to/spectre/scripts/run/calc_spectre_eq.py
    python examples/ncsx_vacuum/run_vacuum.py L3 --mpi 6     # currents prescribed to be zero
    python examples/ncsx_vacuum/run_vacuum.py L2 --mpi 6     # same state with helicity and fluxes prescribed

Stage L3 (Lconstraint = 3) starts from the converged zero-pressure NCSX run and sets every volume current,
every net interface current and the total toroidal current to zero, so SPECTRE finds mu = 0 in every
region and the poloidal fluxes that leave no net current on the interfaces: the vacuum field of the NCSX
boundary with the same toroidal fluxes.

Stage L2 (Lconstraint = 2) restarts from the L3 result with its helicities and poloidal fluxes as the
prescribed quantities. This is the constraint set of the MRxMHD energy principle (helicity, toroidal and
poloidal flux of every region fixed); mu is now an output and must come back as zero.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import tomlkit

HERE = Path(__file__).resolve().parent
START = HERE.parent / "ncsx_finite_beta" / "runs" / "p0.00" / "ncsx_p0.00_opt.toml"


def prepare(stage: str, max_niter: int) -> Path:
    if stage == "L3":
        doc = tomlkit.parse(START.read_text())
        ph = doc["physics"]
        n = int(ph["nvol"])
        ph["lconstraint"] = 3
        ph["pscale"] = 0.0
        ph["curtor"] = 0.0
        for key in ("pressure", "adiabatic", "mu", "ivolume", "isurf"):
            ph[key] = [0.0] * n
    else:
        doc = tomlkit.parse((HERE / "L3" / "ncsx_vac_opt.toml").read_text())
        doc["physics"]["lconstraint"] = 2  # helicity, pflux, tflux of the L3 state are now the constraints
    doc["minimization"]["max_niter"] = max_niter
    doc["minimization"]["resume"] = False
    run = HERE / stage
    run.mkdir(parents=True, exist_ok=True)
    (run / "ncsx_vac.toml").write_text(tomlkit.dumps(doc))
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["L3", "L2"])
    ap.add_argument("--max-niter", type=int, default=120)
    ap.add_argument("--mpi", type=int, default=0)
    a = ap.parse_args()
    driver = os.environ.get("SPECTRE_DRIVER")
    if not driver:
        sys.exit("set SPECTRE_DRIVER to scripts/run/calc_spectre_eq.py of the SPECTRE source tree")
    run = prepare(a.stage, a.max_niter)
    cmd = [sys.executable, driver, "ncsx_vac.toml"]
    if a.mpi:
        cmd = ["mpirun", "-np", str(a.mpi), "--bind-to", "none"] + cmd
    t = time.time()
    with open(run / "run.log", "w") as log:
        r = subprocess.run(cmd, cwd=run, stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONUNBUFFERED="1"))
    print(f"stage {a.stage} exit={r.returncode} {time.time() - t:.0f}s -> {run}")
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
