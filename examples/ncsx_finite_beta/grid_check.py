"""Angular-grid and window convergence of the centred global window for every run (GPU job).

    python examples/ncsx_finite_beta/grid_check.py
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mist as mx  # noqa: E402
from analyze import BASE, FINE, runs  # noqa: E402

out = {}
for p, d in runs().items():
    eq = mx.load_equilibrium(str(d / f"ncsx_{d.name}_opt.h5"))
    row = {}
    for name, res in (("base", BASE), ("fine", FINE)):
        for grid in (48, 56, 64, 80, 96):
            r = dataclasses.replace(res, grid=grid)
            op = mx.assemble(eq, r)
            sp = mx.spectrum(op.H, op.M)
            v = sp.vectors[:, 0]
            L = len(op.mn)
            amp = (np.abs(np.asarray(v)) ** 2).reshape(-1, L).sum(0)
            edge = amp[(op.mn[:, 0] == op.mn[:, 0].min()) | (op.mn[:, 0] == op.mn[:, 0].max())].sum() / amp.sum()
            row[f"{name}_g{grid}"] = dict(values=[float(x) for x in np.asarray(sp.values[:3])], edge=float(edge),
                                          dominant=op.mn[np.argsort(amp)[::-1][:2]].tolist(), skew=float(sp.skew))
            print(f"p={p:.2f} {name:4s} grid {grid:3d}: lambda {row[f'{name}_g{grid}']['values'][0]:+.4e}  "
                  f"edge {edge:.2f}  dominant {row[f'{name}_g{grid}']['dominant']}  skew {float(sp.skew):.1e}", flush=True)
    out[f"{p:.2f}"] = row
(HERE / "grid_check.json").write_text(json.dumps(out, indent=1))
