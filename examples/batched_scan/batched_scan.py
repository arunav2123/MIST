"""Many stability calculations in one call: a scan over toroidal mode number and wall position.

    python examples/batched_scan/batched_scan.py [case ...]

One calculation takes a few milliseconds on a GPU and leaves it almost idle. ``mist.assemble`` accepts
the toroidal mode number and the wall position as numbers (``n0=``, ``wall=``), so it can be mapped
over them with ``jax.vmap``: the whole scan is one compiled program working on all cases at once.
A scan over equilibria of one layout (a pressure scan) works the same way, see ``stack`` below.
The harmonics window, radial steps and angular grid shape the program and cannot vary inside a batch.

The script compares the batch with a plain loop over the same cases and writes ``batched_scan.json``.
"""
import json
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import mist as mx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from examples.free_boundary.rwm_scan import CASES, load  # noqa: E402

N0 = dict(cylinder=[50, 51, 52, 53], w7x_vacuum=[1, 2, 3, 4], tokamak=[1, 2, 3, 4])
WALLS = np.linspace(0.3, 1.0, 8)


def stack(eqs):
    """Equilibria of one layout (same regions, harmonics, Nfp) stacked for ``jax.vmap`` over the first argument."""
    return jax.tree.map(lambda *x: jnp.stack(x), *eqs)


def spectrum_scan(eq, res, n0, wall):
    """Eigenvalues (cases, N L) for paired sequences n0 and wall, all cases together."""
    for a, b in set(zip(np.asarray(n0).tolist(), np.asarray(wall).tolist())):
        replace(res, n0=int(a), wall=float(b)).check(eq)  # sector, aliasing and wall guards
    return _scan(eq, res, jnp.asarray(n0, dtype=float), jnp.asarray(wall, dtype=float))


@partial(jax.jit, static_argnames=("res",))
def _scan(eq, res, n0, wall):
    def one(a, b):
        op = mx.assemble(eq, res, n0=a, wall=b)
        return mx.generalized_eigh(op.H, op.M)[0]

    return jax.vmap(one)(n0, wall)


def best(fn, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


if __name__ == "__main__":
    print(jax.devices()[0])
    rows = []
    for case in sys.argv[1:] or list(CASES):
        eq, _ = load(case)
        res = mx.Resolution(**CASES[case][0])
        n0, wall = (x.ravel() for x in np.meshgrid(N0[case], WALLS, indexing="ij"))

        def loop():
            out = []
            for a, b in zip(n0, wall):
                op = mx.assemble(eq, replace(res, n0=int(a), wall=float(b)))
                out.append(np.asarray(mx.generalized_eigh(op.H, op.M)[0]))
            return np.array(out)

        batch = lambda: np.asarray(spectrum_scan(eq, res, n0, wall))
        t = time.perf_counter()
        ref = loop()
        loop_first = time.perf_counter() - t
        t = time.perf_counter()
        val = batch()
        batch_first = time.perf_counter() - t
        t_loop, t_batch = best(loop), best(batch)
        err = float(np.abs(val - ref).max() / np.abs(ref).max())
        rows.append(dict(case=case, cases=len(n0), dimension=int(val.shape[1]), loop_first=loop_first, loop=t_loop,
                         batch_first=batch_first, batch=t_batch, difference=err, lowest=val[:, 0].tolist(),
                         n0=n0.tolist(), wall=wall.tolist()))
        print(f"{case:11s} {len(n0)} cases x {val.shape[1]:3d} unknowns: loop {t_loop * 1e3:7.1f} ms ({loop_first:5.1f} s first), "
              f"batch {t_batch * 1e3:7.1f} ms ({batch_first:5.1f} s first), relative difference {err:.1e}", flush=True)
    name = "gpu" if jax.devices()[0].platform == "gpu" else "cpu"
    (HERE / f"batched_scan_{name}.json").write_text(json.dumps(rows, indent=1))
