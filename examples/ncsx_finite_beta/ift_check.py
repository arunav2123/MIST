"""Validate the implicit-function-theorem equilibrium tangent and end-to-end JAX derivatives (GPU job).

    python examples/ncsx_finite_beta/ift_check.py --pscale 1.00

1. refine the SPECTRE run (Gauss-Newton to J^T F = 0) and take the gauge-fixed IFT tangent;
2. solve p +- delta by continuation (IFT predictor + corrector) and compare the family's central
   difference with the tangent (normal displacement: gauge independent);
3. d lambda/d pscale by forward mode along the tangent vs the family's central difference, for the
   centred and field-aligned global windows and the most unstable ballooning branch; a tangential-
   penalized tangent for comparison (shows the sensitivity to the weak, mostly tangential directions);
4. jax.jvp and jax.grad through implicit.equilibrium_fn (SPECTRE on the host, stability on the GPU);
5. angular-grid convergence of the centred window.
Writes ift_check_p<p>.json.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mist as mx  # noqa: E402
from analyze import ALIGNED, BASE  # noqa: E402
from mist import ballooning, implicit, sensitivity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pscale", type=float, default=1.0)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--step-damping", type=float, default=1e-3)
    a = ap.parse_args()
    p, dl = a.pscale, a.delta
    tag = f"p{p:.2f}"
    out = dict(pscale=p, delta=dl, device=str(jax.devices()[0]))
    t0 = time.time()

    fam = implicit.Family(HERE / "runs" / tag / f"ncsx_{tag}_opt.toml", step_damping=a.step_damping)
    fam.refine(verbose=True)
    out["refine"] = fam.base.history
    T = fam.tangent()
    fam.base.tangent = T
    Traw = fam.tangent(gauge="tangential")  # penalized: diagnostic only
    out["tangent"] = dict(seconds=T.seconds, linear_residual=T.linear_residual, fd_error=T.fd_error,
                          penalized_linear_residual=Traw.linear_residual)
    print(f"tangent {T.seconds:.0f}s  linear residual {T.linear_residual:.2e} (penalized {Traw.linear_residual:.2e})"
          f"  field-solve FD error {T.fd_error:.1e}")
    sp, sm = fam.solve(p + dl, verbose=True), fam.solve(p - dl, verbose=True)
    out["continuation"] = {f"{q.pscale:.3f}": q.history for q in (sp, sm)}
    eq0 = fam.base.eq
    fd_tan = sensitivity.tangent_from_equilibria(sp.eq, sm.eq, dl)
    dn_ift, dn_raw, dn_fd = (implicit.normal_displacement(eq0, t.rz) for t in (T.eq, Traw.eq, fd_tan))
    rel = lambda u, v: float(np.linalg.norm(u - v) / np.linalg.norm(v))
    out["normal_displacement"] = dict(ift_vs_family_fd=rel(dn_ift, dn_fd), penalized_vs_family_fd=rel(dn_raw, dn_fd),
                                      per_interface=[rel(dn_ift[j], dn_fd[j]) for j in range(len(dn_fd))])
    print("normal displacement vs family FD:", out["normal_displacement"])
    print(f"equilibrium part done {time.time() - t0:.0f}s")

    # Stability derivatives (GPU)
    res_json = HERE / "results.json"
    loc = json.loads(res_json.read_text()).get(f"{p:.2f}", {}).get("local") if res_json.exists() else None
    if loc:
        j = int(np.argmin([x["ballooning_min"] for x in loc])) + 1
        m, th0 = float(loc[j - 1]["ballooning_m"]), loc[j - 1]["ballooning_theta0"]
    else:
        j, m, th0 = 4, 16.0, 0.0
    funcs = {"base": sensitivity.eigenvalue_fn(BASE), "aligned": sensitivity.eigenvalue_fn(ALIGNED),
             f"ballooning_i{j}_m{int(m)}": lambda e: ballooning.solve(e, j, m, theta0=th0, periods=20.0,
                                                                      points_per_period=48).values[0]}
    out["derivatives"] = {}
    for name, fn in funcs.items():
        t = time.time()
        val, d_ift = sensitivity.total_derivative(fn, eq0, T.eq)
        _, d_raw = sensitivity.total_derivative(fn, eq0, Traw.eq)
        fp, fm = float(fn(sp.eq)), float(fn(sm.eq))
        r = dict(value=val, jvp_ift=d_ift, jvp_penalized_tangent=d_raw, family_central_difference=(fp - fm) / (2 * dl),
                 seconds=time.time() - t)
        out["derivatives"][name] = r
        print(f"[{name}] lambda={val:.6g}  JVP(IFT)={d_ift:.6g}  JVP(penalized)={d_raw:.6g}  "
              f"family FD={r['family_central_difference']:.6g}  ({r['seconds']:.0f}s)")

    # End to end: pscale -> SPECTRE (host, custom JVP by the IFT) -> stability (GPU)
    eq_of = implicit.equilibrium_fn(fam)
    lam = lambda q: funcs["base"](eq_of(q))
    t = time.time()
    v, d = jax.jvp(lam, (jnp.float64(p),), (jnp.float64(1.0),))
    g = jax.grad(lam)(jnp.float64(p))
    out["end_to_end"] = dict(value=float(v), jvp=float(d), grad=float(g), seconds=time.time() - t)
    print(f"end to end: lambda={float(v):.6g}  jax.jvp={float(d):.6g}  jax.grad={float(g):.6g}")

    # Grid convergence of the centred window at this equilibrium
    out["grid_check"] = {}
    for grid in (48, 56, 64, 80):
        res = dataclasses.replace(BASE, grid=grid)
        op = mx.assemble(eq0, res)
        sp_ = mx.spectrum(op.H, op.M)
        out["grid_check"][grid] = [float(x) for x in np.asarray(sp_.values[:3])]
        print(f"centred window grid {grid}: {out['grid_check'][grid]}")
    out["seconds"] = time.time() - t0
    (HERE / f"ift_check_{tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
