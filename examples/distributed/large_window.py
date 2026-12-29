"""A stability calculation with tens of thousands of unknowns: block assembly shared among MPI ranks.

    mpirun -np 4 examples/distributed/rank_gpu.sh python examples/distributed/large_window.py M J      (one GPU per rank)
    mpirun -np 8 python examples/distributed/large_window.py M J                                        (CPU cores)

Harmonics m in [-M, M] and n = n0 + Nfp j, j in [-J, J], on every interface of the equilibrium (default:
the vacuum NCSX field of examples/ncsx_vacuum, five interfaces). The dense route (mist.assemble) runs out
of memory on an 80 GB A100 near 5000 unknowns. Here the Hessian stays in blocks (mist.blocks): every rank
integrates its share of the radial segments, rank 0 merges them, counts the unstable modes from the
inertia of the block factorization and computes the lowest modes by shift-invert iteration.

Options: --eq FILE, --n0 N, --steps S (radial steps per region), --modes K, --warm (assemble twice and
time the second pass, without compilation), --check (compare with the dense route; small windows only),
--tag NAME (label of the run). One line per run is appended to large_window.jsonl.
"""
import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np
from mpi4py import MPI

import mist as mx
from mist import blocks

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

p = argparse.ArgumentParser()
p.add_argument("M", type=int), p.add_argument("J", type=int)
p.add_argument("--eq", default=str(ROOT / "examples/ncsx_vacuum/L2/ncsx_vac_refined.h5"))
p.add_argument("--n0", type=int, default=-1), p.add_argument("--steps", type=int, default=14)
p.add_argument("--modes", type=int, default=6), p.add_argument("--tag", default="")
p.add_argument("--warm", action="store_true"), p.add_argument("--check", action="store_true")
a = p.parse_args()

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
eq = mx.load_equilibrium(a.eq)
res = mx.Resolution(n0=a.n0, m_range=(-a.M, a.M), j_range=(-a.J, a.J), steps=a.steps,
                    grid=max(4 * a.M + 4, eq.min_grid()))
res.check(eq)
L = len(res.labels(eq.nfp))
if rank == 0:
    print(f"{Path(a.eq).name}: {eq.regions - 1} interfaces x {L} harmonics = {L * (eq.regions - 1)} unknowns, "
          f"{size} ranks, grid {res.grid}, device {jax.devices()[0]}", flush=True)

if a.warm:
    blocks.assemble(eq, res, comm=comm)
comm.Barrier()
t = time.perf_counter()
op = blocks.assemble(eq, res, comm=comm, progress=not a.warm)
t_assemble = time.perf_counter() - t
stats = jax.devices()[0].memory_stats() or {}
peaks = comm.gather(stats.get("peak_bytes_in_use", 0) / 2**30, root=0)
if rank != 0:
    raise SystemExit

row = dict(tag=a.tag, eq=Path(a.eq).name, M=a.M, J=a.J, L=L, unknowns=L * (eq.regions - 1), steps=a.steps,
           grid=res.grid, ranks=size, device=str(jax.devices()[0]), warm=a.warm, assemble_s=t_assemble,
           assemble_peak_GiB=peaks, fold_min=float(op.fold.min()), skew=blocks.skew_ratio(op))
print(f"assembly {t_assemble:.1f} s on {size} ranks; peak device memory per rank (GiB): {np.round(peaks, 1)}", flush=True)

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
row.update(lowest=[float(x) for x in sp.values], residual=float(sp.residual.max()), shift=sp.shift)
stats = jax.devices()[0].memory_stats() or {}
row["peak_GiB"] = stats.get("peak_bytes_in_use", 0) / 2**30
print(f"reduction {row['reduce_s']:.1f} s, count {row['count_s']:.1f} s, lowest modes {row['lowest_s']:.1f} s", flush=True)
print(f"unstable modes: {row['unstable_modes']};  lowest: {np.array2string(sp.values, precision=6)}", flush=True)

if a.check:
    ref = mx.assemble(eq, res)
    w = np.asarray(mx.generalized_eigh(ref.H, ref.M)[0])
    scale = np.abs(np.asarray(ref.H)).max()
    row["check_H"] = float(np.abs(np.asarray(blocks.dense(op).H) - np.asarray(ref.H)).max() / scale)
    row["check_lowest"] = float(np.abs(sp.values - w[: len(sp.values)]).max() / np.abs(w).max())
    row["check_count"] = int(np.sum(w < 0)) == row["unstable_modes"]
    print(f"against the dense route: H {row['check_H']:.1e}, lowest eigenvalues {row['check_lowest']:.1e}, "
          f"count equal: {row['check_count']}", flush=True)

with open(HERE / "large_window.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
