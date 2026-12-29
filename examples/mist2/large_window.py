"""A stability calculation with tens of thousands of unknowns by mist2: block assembly shared among MPI ranks.

    mpirun -np 4 examples/distributed/rank_gpu.sh python examples/mist2/large_window.py M J

The calculation of examples/distributed/large_window.py with the spectral elements of mist2 in place of the
collocation of MIST: harmonics m in [-M, M] and n = n0 + Nfp j, j in [-J, J], on every interface of the equilibrium
(default: the vacuum NCSX field of examples/ncsx_vacuum, five interfaces). The Hessian stays in blocks
(``mist2.blocks``): every rank condenses its share of the elements, rank 0 merges them and closes the regions,
counts the unstable modes from the inertia of the block factorisation and computes the lowest modes by shift-invert
iteration.

Options: --eq FILE, --n0 N, --elements E and --order P (annular elements of a region; default for E: the number
that ``mist2.Resolution.rule`` gives for the window, which grows with M, where ``mist2.Resolution`` itself has 2),
--axis-order N (Zernike element; default: it follows the window, up to 16), --modes K, --warm (assemble twice and
time the second pass, without compilation), and three tests of the result:
  --finer       the same at the next finer radial setting (``Resolution.finer``): the count and the relative change
                of the lowest eigenvalues, the test of the radial setting;
  --mist STEPS  the same window by ``mist.blocks`` with STEPS radial steps (conducting core of radius --cut): the
                count and the lowest eigenvalues of MIST;
  --check       the dense route ``mist2.assemble`` (small windows only).
The summary of the run is written to large_window.json.

Measured with M = 60, J = 20 (24805 unknowns, four A100) and --finer --mist 14: the 6 elements of the rule leave
the six lowest eigenvalues within 5.9e-5 of the finer setting (the four lowest within 1.8e-6) and MIST within 8.1e-5
of them, with the same count of unstable modes; with 2 elements the lowest eigenvalues are off by up to 1e-3.
"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
from mpi4py import MPI

import mist as mx
import mist2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

p = argparse.ArgumentParser()
p.add_argument("M", type=int), p.add_argument("J", type=int)
p.add_argument("--eq", default=str(ROOT / "examples/ncsx_vacuum/L2/ncsx_vac_refined.h5"))
p.add_argument("--n0", type=int, default=-1), p.add_argument("--modes", type=int, default=6)
p.add_argument("--elements", type=int), p.add_argument("--order", type=int, default=6)
p.add_argument("--axis-order", type=int), p.add_argument("--warm", action="store_true")
p.add_argument("--finer", action="store_true"), p.add_argument("--check", action="store_true")
p.add_argument("--mist", type=int, metavar="STEPS"), p.add_argument("--cut", type=float, default=0.01)
a = p.parse_args()

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
if not Path(a.eq).exists():
    if rank == 0:
        print(f"{a.eq}: not present, nothing to do")
    raise SystemExit
eq = mx.load_equilibrium(a.eq)
window = dict(n0=a.n0, m_range=(-a.M, a.M), j_range=(-a.J, a.J), grid=max(4 * a.M + 4, eq.min_grid()))
res = mist2.Resolution(**window, order=a.order, axis_order=a.axis_order)
res = replace(res, elements=a.elements) if a.elements else replace(res.rule(eq), axis_order=a.axis_order)
res.check(eq)
L = len(res.labels(eq.nfp))
peak = lambda: (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30
if rank == 0:
    print(f"{Path(a.eq).name}: {eq.regions - 1} interfaces x {L} harmonics = {L * (eq.regions - 1)} unknowns, "
          f"{size} ranks, grid {res.grid}, device {jax.devices()[0]}; {res.elements} elements of order {res.order} per "
          f"annular region, axis order {res.zernike_order}", flush=True)


def solve(blocks, res, label, memory=False):
    """Assemble by blocks on all ranks; on rank 0 the count of unstable modes and the lowest modes with their times
    (None on the other ranks). ``blocks`` is mist2.blocks or mist.blocks, ``res`` a resolution of that package.
    memory: store the peak device memory of every rank after the assembly. The device reports the peak of the
    process, so it belongs to the first assembly of the run alone."""
    if a.warm:
        blocks.assemble(eq, res, comm=comm)
    comm.Barrier()
    t = time.perf_counter()
    op = blocks.assemble(eq, res, comm=comm, progress=not a.warm)
    row = dict(warm=a.warm, assemble_s=time.perf_counter() - t)
    if memory:
        row["peak_GiB"] = comm.gather(peak(), root=0)
    if rank != 0:
        return None, None
    row["fold_min"] = float(np.min(op.fold))
    t = time.perf_counter()
    red = blocks.reduce(op)
    red.A.block_until_ready()
    row["reduce_s"] = time.perf_counter() - t
    t = time.perf_counter()
    row["unstable_modes"] = blocks.count_below(red, 0.0)
    row["count_s"] = time.perf_counter() - t
    t = time.perf_counter()
    sp = blocks.lowest(red, a.modes)
    row["lowest_s"] = time.perf_counter() - t
    row.update(lowest=[float(x) for x in sp.values], residual=float(np.max(sp.residual)), shift=float(sp.shift))
    print(f"{label}: assembly {row['assemble_s']:.1f} s on {size} ranks"
          + (f", peak device memory per rank (GiB) {np.round(row['peak_GiB'], 1)}" if memory else "")
          + f"; reduction {row['reduce_s']:.1f} s, count {row['count_s']:.1f} s, lowest modes {row['lowest_s']:.1f} s",
          flush=True)
    print(f"{label}: unstable modes {row['unstable_modes']};  lowest: {np.array2string(sp.values, precision=6)}",
          flush=True)
    return row, op


setting = dict(elements=res.elements, order=res.order, axis_order=res.zernike_order)
row, op = solve(mist2.blocks, res, "mist2", memory=True)
out = dict(equilibrium=Path(a.eq).name, M=a.M, J=a.J, harmonics=L, unknowns=L * (eq.regions - 1), grid=res.grid,
           ranks=size, device=str(jax.devices()[0]), mist2=dict(setting, **row) if rank == 0 else None)
if rank == 0 and a.check:
    ref = mist2.assemble(eq, res)
    w = np.asarray(mist2.generalized_eigh(ref.H, ref.M)[0])
    k = len(row["lowest"])
    out["check"] = dict(H=float(np.abs(np.asarray(mist2.blocks.dense(op).H) - np.asarray(ref.H)).max()
                                / np.abs(np.asarray(ref.H)).max()),
                        lowest=float(np.abs(np.array(row["lowest"]) - w[:k]).max() / np.abs(w).max()),
                        count=int(np.sum(w < 0)) == row["unstable_modes"])
    print("against the dense route: H {H:.1e}, lowest eigenvalues {lowest:.1e}, count equal: {count}"
          .format(**out["check"]), flush=True)
del op
if a.finer:
    fine = res.finer()
    other, _ = solve(mist2.blocks, fine, "mist2, finer")
    if rank == 0:
        change = (np.array(row["lowest"]) / np.array(other["lowest"]) - 1).tolist()
        out["finer"] = dict(elements=fine.elements, order=fine.order, axis_order=fine.zernike_order, **other,
                            change=change)
        print("relative change of the lowest eigenvalues from the finer setting: "
              + " ".join(f"{c:+.1e}" for c in change), flush=True)
if a.mist:
    other, _ = solve(mx.blocks, mx.Resolution(**window, steps=a.mist, cut=a.cut), "MIST")
    if rank == 0:
        difference = (np.array(other["lowest"]) / np.array(row["lowest"]) - 1).tolist()
        out["mist"] = dict(steps=a.mist, cut=a.cut, **other, difference=difference)
        print("lowest eigenvalues of MIST relative to mist2: " + " ".join(f"{c:+.1e}" for c in difference), flush=True)
if rank == 0:
    (HERE / "large_window.json").write_text(json.dumps(out, indent=1))
    print("wrote", HERE / "large_window.json")
