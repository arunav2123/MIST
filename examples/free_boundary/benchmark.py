"""Timing of the stability calculation (not the equilibrium) for the cylinder, tokamak and stellarator cases.

GPU:  python examples/free_boundary/benchmark.py
CPU:  the same script with JAX_PLATFORMS=cpu on a CPU node.

Per case and window: Hessian assembly (first call = compilation + run, then the best of three repeat
calls), the eigenvalue solve, and the resistive-wall calculation (assembly + wall blocks + rates).
"""
import json
import os
import sys
import time
from pathlib import Path

import jax

import mist as mx
from mist.wall import resistive_wall

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from examples.free_boundary.rwm_scan import CASES, load  # noqa: E402


def best(fn, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return min(ts)


def run(case):
    eq, _ = load(case)
    rows = []
    for kw in CASES[case]:
        res = mx.Resolution(wall=1.0, **kw)
        ready = lambda: jax.block_until_ready(mx.assemble(eq, res))
        t = time.perf_counter()
        op = ready()
        first = time.perf_counter() - t
        asm = best(ready)
        eig = lambda: jax.block_until_ready(mx.spectrum(op.H, op.M))
        t = time.perf_counter()
        eig()
        eig_first = time.perf_counter() - t
        eig_t = best(eig)
        resw = mx.Resolution(wall=0.5, **kw)
        t = time.perf_counter()
        resistive_wall(eq, resw)
        rw_first = time.perf_counter() - t
        rw = best(lambda: resistive_wall(eq, resw))
        L = len(op.mn)
        row = dict(case=case, n0=kw["n0"], interfaces=eq.interfaces, harmonics=L, dimension=int(op.H.shape[0]),
                   steps=kw["steps"], grid=kw["grid"], assemble_first=first, assemble=asm, eig_first=eig_first, eig=eig_t,
                   rwm_first=rw_first, rwm=rw)
        rows.append(row)
        print(f"{case:11s} n0={kw['n0']:3d}  {eq.interfaces} interfaces x {L:3d} harmonics = {row['dimension']:4d}   "
              f"assemble {first:6.2f} s first, {asm * 1e3:8.1f} ms repeat   eig {eig_first:5.2f} s first, {eig_t * 1e3:7.1f} ms   "
              f"resistive wall {rw_first:6.2f} s first, {rw * 1e3:8.1f} ms", flush=True)
    return rows


if __name__ == "__main__":
    dev = jax.devices()[0]
    name = "gpu" if dev.platform == "gpu" else "cpu"
    print(f"device {dev}, {os.cpu_count()} cores visible, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    out = [r for c in CASES for r in run(c)]
    (HERE / f"benchmark_{name}.json").write_text(json.dumps(out, indent=1))
