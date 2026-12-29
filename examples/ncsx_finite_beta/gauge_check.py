"""Continuation family vs independently converged SPECTRE runs: same surfaces, different parametrization?

    python examples/ncsx_finite_beta/gauge_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mist as mx  # noqa: E402
from analyze import ALIGNED, BASE, FINE  # noqa: E402
from mist import implicit  # noqa: E402

fam = implicit.Family(HERE / "runs/p1.00/ncsx_p1.00_opt.toml")
fam.refine()
fam.base.tangent = implicit.load_tangent(HERE / "runs/p1.00/tangent_ift.npz", fam.base.eq)
out = {}
for q in (0.90, 1.10):
    cont = fam.solve(q)
    ind = mx.load_equilibrium(str(HERE / f"runs/p{q:.2f}/ncsx_p{q:.2f}_refined.h5"))
    dn = implicit.normal_displacement(cont.eq, np.asarray(ind.rz) - np.asarray(cont.eq.rz))
    shift = implicit.normal_displacement(fam.base.eq, np.asarray(cont.eq.rz) - np.asarray(fam.base.eq.rz))
    drz = np.abs(np.asarray(ind.rz) - np.asarray(cont.eq.rz)).max() / np.abs(np.asarray(cont.eq.rz) - np.asarray(fam.base.eq.rz)).max()
    row = dict(normal_gap_rms=float(np.sqrt(np.mean(dn**2))), normal_shift_from_p1_rms=float(np.sqrt(np.mean(shift**2))),
               harmonic_gap_rel_to_shift=float(drz), rms_F_cont=cont.history[-1]["rms_F"])
    for name, res in (("base", BASE), ("fine", FINE), ("aligned", ALIGNED)):
        lc = [float(x) for x in np.asarray(mx.spectrum(*(lambda o: (o.H, o.M))(mx.assemble(cont.eq, res))).values[:3])]
        li = [float(x) for x in np.asarray(mx.spectrum(*(lambda o: (o.H, o.M))(mx.assemble(ind, res))).values[:3])]
        row[name] = dict(continuation=lc, independent=li)
    out[f"{q:.2f}"] = row
    print(q, json.dumps(row, indent=1), flush=True)
(HERE / "gauge_check.json").write_text(json.dumps(out, indent=1))
