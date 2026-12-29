"""Block form of the interface Hessian for large harmonic windows, assembled over MPI ranks.

A region couples only the two interfaces that bound it. With N interfaces and L harmonics the Hessian is
therefore block tridiagonal with L x L blocks, and the area matrix M and H_curv are block diagonal. The
dense route (``mist.assemble`` and ``mist.generalized_eigh``) stores and factorizes (N L)^2 numbers and
evaluates all radial nodes of all regions at once; it stops at a few thousand unknowns on one device.
This module keeps the blocks:

* ``assemble`` evaluates the radial response of each region segment by segment (the memory is a few
  matrices of size 2 L, whatever the number of segments) and shares the segments among the ranks of an
  MPI communicator. Every rank reduces its contiguous share to one response per region and sends it to
  rank 0, which merges them. The work is proportional to (segments) x L^3 and divides by the number of
  ranks; a rank can be a GPU or a group of CPU cores.
* ``count_below`` counts the eigenvalues of H v = lambda M v below a shift from the inertia of the block
  factorization: ``count_below(op, 0.0)`` is the number of unstable modes, without any eigenvector.
* ``lowest`` returns the lowest eigenpairs by shift-invert iteration (ARPACK) on the block factorization.
  The factorization costs N L^3 instead of (N L)^3, so it needs one device, not MPI.

Run ``mpirun -np P python script.py`` with ``comm=MPI.COMM_WORLD`` (mpi4py); ``assemble`` returns the
operator on rank 0 and None on the other ranks. Without a communicator everything runs in the process.
The result equals ``mist.assemble`` to rounding. It is not traced, so it is not differentiable.
"""
from __future__ import annotations

import time
import traceback
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cholesky, solve_triangular

from . import geometry as geo
from .eig import hermitian_part
from .io import EquilibriumData
from .operator import (Operator, Resolution, _angles, _merge, _mode_labels, _program_key, _region_close,
                       _region_response, _spectral)

_BATCH_BYTES = 4 * 2**30  # device memory one call of the radial response may take (sets segments per call)


class BlockOperator(NamedTuple):
    """H = H_bend + H_curv and M by blocks; interface a = 0..N-1 is the (a+1)-th interface from the axis."""

    diag: np.ndarray  # (N, L, L) H[a, a]
    upper: np.ndarray  # (N-1, L, L) H[a, a+1]
    lower: np.ndarray  # (N-1, L, L) H[a+1, a]
    M: np.ndarray  # (N, L, L) area Gram matrix
    curv: np.ndarray  # (N, L, L) H_curv
    mn: np.ndarray  # (L, 2) harmonic labels (m, n)
    fold: np.ndarray  # (regions,) minimum of min(J) max(J) on the radial nodes; positive if not folded


def dense(op: BlockOperator) -> Operator:
    """The same operator as full matrices (small problems, comparisons)."""
    N, L = op.diag.shape[:2]
    H = np.zeros((N, L, N, L), dtype=complex)
    M = np.zeros((N, L, N, L), dtype=complex)
    C = np.zeros((N, L, N, L), dtype=complex)
    for a in range(N):
        H[a, :, a], M[a, :, a], C[a, :, a] = op.diag[a], op.M[a], op.curv[a]
    for a in range(N - 1):
        H[a, :, a + 1], H[a + 1, :, a] = op.upper[a], op.lower[a]
    H, M, C = (jnp.asarray(x.reshape(N * L, N * L)) for x in (H, M, C))
    return Operator(H, M, H - C, C, op.mn)


# --- assembly ---------------------------------------------------------------------------------------


class _Region(NamedTuple):
    nodes: np.ndarray
    inner: jnp.ndarray
    outer: jnp.ndarray
    power: jnp.ndarray
    mu: jnp.ndarray
    bc: jnp.ndarray
    inner_r: float
    inner_active: float


def _regions(eq: EquilibriumData, res: Resolution, wall: float):
    """Radial nodes and data of every region, as ``mist.assemble`` sets them up."""
    out = []
    for r in range(eq.regions):
        if r == 0:  # axis region: geometric nodes from the conducting cutoff, P = 0 there
            nodes, inner_r, active = np.geomspace(res.cut, 1, 2 * res.steps + 1), res.cut, 0.0
        else:  # the conducting wall may sit inside the vacuum region of a free-boundary equilibrium
            end = wall if eq.free and r == eq.regions - 1 else 1.0
            nodes, inner_r, active = end * np.linspace(0, 1, res.steps + 1), 0.0, 1.0
        power = jnp.asarray(geo.radial_power(eq, r), dtype=float)
        out.append(_Region(nodes, eq.rz[r], eq.rz[r + 1], power, eq.mu[r], eq.bc[r], inner_r, active))
    return out


def _plan(counts, size: int):
    """Contiguous, balanced shares of all radial segments: shares[rank] = [(region, first, last), ...]."""
    total = int(sum(counts))
    start = np.concatenate([[0], np.cumsum(counts)])
    shares = []
    for p in range(size):
        a, b = (total * p) // size, (total * (p + 1)) // size
        share = []
        for r in range(len(counts)):
            lo, hi = max(a, start[r]), min(b, start[r + 1])
            if hi > lo:
                share.append((r, int(lo - start[r]), int(hi - start[r])))
        shares.append(share)
    return shares


@partial(jax.jit, static_argnames=("res",))
def _piece(eq, res, n0, nodes, inner, outer, power, mu):
    sp = _spectral(res, eq.nfp, n0)
    theta, zeta, grid = _angles(eq, res)
    return _region_response(eq, sp, grid, geo.wave(eq, theta, zeta), nodes, inner, outer, power, mu)


@partial(jax.jit, static_argnames=("res",))
def _close(eq, res, n0, D, inner, outer, power, mu, bc, inner_r, inner_active):
    sp = _spectral(res, eq.nfp, n0)
    theta, zeta, grid = _angles(eq, res)
    return _region_close(eq, sp, grid, geo.wave(eq, theta, zeta), D, inner, outer, power, mu, bc, inner_r, inner_active)


_merge_jit = jax.jit(_merge)


def assemble(eq: EquilibriumData, res: Resolution, n0=None, wall=None, comm=None, batch: int | None = None,
             progress: bool = False) -> BlockOperator | None:
    """Assemble H and M by blocks, sharing the radial segments among the ranks of ``comm``.

    comm: an mpi4py communicator, or None for this process alone. Every rank of the communicator must
          make the same call. Rank 0 returns the operator, the other ranks None. An error on any rank
          aborts the communicator.
    batch: radial segments evaluated in one compiled call (default: as many as fit in about 4 GiB).
    progress: print one line per call with its rank and time.
    """
    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    try:
        return _assemble(eq, res, n0, wall, comm, rank, size, batch, progress)
    except BaseException:
        if comm is None or size == 1:
            raise
        traceback.print_exc()
        comm.Abort(1)


def _assemble(eq, res, n0, wall, comm, rank, size, batch, progress):
    if eq.regions < 2:
        raise ValueError("no interface: the equilibrium has one region")
    key = _program_key(res)
    mode = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    regions = _regions(eq, res, float(res.wall if wall is None else wall))
    shares = _plan([len(g.nodes) - 1 for g in regions], size)
    L = len(res.labels(eq.nfp))
    if batch is None:
        batch = max(1, _BATCH_BYTES // (14 * 16 * (2 * L) ** 2))

    def response(piece):
        """Response and fold indicator of segments [first, last) of a region, ``batch`` at a time."""
        r, first, last = piece
        g = regions[r]
        D, fold = None, np.inf
        for a in range(first, last, batch):
            b = min(a + batch, last)
            t = time.perf_counter()
            Dp, f = _piece(eq, key, mode, jnp.asarray(g.nodes[a : b + 1]), g.inner, g.outer, g.power, g.mu)
            D = Dp if D is None else _merge_jit(D, Dp)
            fold = min(fold, float(f))
            if progress:
                print(f"rank {rank}: region {r} segments {a}-{b} of {len(g.nodes) - 1}  {time.perf_counter() - t:.2f} s",
                      flush=True)
        return D, fold

    start = time.perf_counter()
    mine = [response(piece) for piece in shares[rank]]
    spent = {"own share": time.perf_counter() - start, "receive": 0.0, "merge": 0.0, "close": 0.0}
    if rank != 0:
        for i, (D, fold) in enumerate(mine):
            comm.Send(np.ascontiguousarray(np.asarray(D)), dest=0, tag=2 * i)
            comm.send(fold, dest=0, tag=2 * i + 1)
        return None

    def fetch(p, i):
        if p == 0:
            return mine[i]
        t = time.perf_counter()
        buf = np.empty((2 * L, 2 * L), dtype=complex)
        comm.Recv(buf, source=p, tag=2 * i)
        out = jnp.asarray(buf), comm.recv(source=p, tag=2 * i + 1)
        spent["receive"] += time.perf_counter() - t
        return out

    # The shares are contiguous, so going through the ranks in order visits every region from its
    # inner to its outer end. Rank 0 keeps one running response per region.
    R, N = eq.regions, eq.regions - 1
    diag = np.zeros((N, L, L), dtype=complex)
    curv = np.zeros((N, L, L), dtype=complex)
    upper = np.zeros((N - 1, L, L), dtype=complex)
    lower = np.zeros((N - 1, L, L), dtype=complex)
    M = np.zeros((N, L, L), dtype=complex)
    folds = np.full(R, np.inf)
    last_piece = {r: max((p, i) for p in range(size) for i, s in enumerate(shares[p]) if s[0] == r) for r in range(R)}
    running = {}
    for p in range(size):
        for i, (r, _, _) in enumerate(shares[p]):
            D, fold = fetch(p, i)
            t = time.perf_counter()
            running[r] = D if r not in running else _merge_jit(running[r], D).block_until_ready()
            spent["merge"] += time.perf_counter() - t
            folds[r] = min(folds[r], fold)
            if (p, i) != last_piece[r]:
                continue
            g = regions[r]
            t = time.perf_counter()
            Hloc, Cloc, area = _close(eq, key, mode, running.pop(r), g.inner, g.outer, g.power, g.mu, g.bc,
                                      g.inner_r, g.inner_active)
            Hloc, Cloc = np.asarray(Hloc), np.asarray(Cloc)
            if r >= 1:  # inner face of the region is interface r - 1 (0-based)
                diag[r - 1] += Hloc[0, 0] + Cloc[0]
                curv[r - 1] += Cloc[0]
            if r <= N - 1:  # outer face is interface r
                diag[r] += Hloc[1, 1] + Cloc[1]
                curv[r] += Cloc[1]
                M[r] = np.asarray(area)
            if 1 <= r <= N - 1:
                upper[r - 1], lower[r - 1] = Hloc[0, 1], Hloc[1, 0]
            spent["close"] += time.perf_counter() - t
    if progress:
        print("rank 0: " + ", ".join(f"{k} {v:.1f} s" for k, v in spent.items()), flush=True)
    mn = np.asarray(_mode_labels(res, eq.nfp, None if n0 is None else mode))
    return BlockOperator(diag, upper, lower, M, curv, mn, folds)


# --- eigenvalues ------------------------------------------------------------------------------------


class Reduced(NamedTuple):
    """Standard form A y = lambda y of the Hermitian part of H on M, y = C^dagger v, M = C C^dagger."""

    A: jnp.ndarray  # (N, L, L) Hermitian diagonal blocks
    U: jnp.ndarray  # (N-1, L, L) blocks [a, a+1]; the blocks [a+1, a] are their adjoints
    C: jnp.ndarray  # (N, L, L) lower Cholesky factors of M


@jax.jit
def _reduce_diag(H, M):
    C = cholesky(hermitian_part(M), lower=True)
    X = solve_triangular(C, hermitian_part(H), lower=True)
    return hermitian_part(solve_triangular(C, X.conj().T, lower=True).conj().T), C


@jax.jit
def _reduce_off(up, low, Ca, Cb):
    X = solve_triangular(Ca, (up + low.conj().T) / 2, lower=True)
    return solve_triangular(Cb, X.conj().T, lower=True).conj().T


def reduce(op: BlockOperator) -> Reduced:
    """Reduce H v = lambda M v to standard form block by block (Cholesky of every block of M)."""
    N = op.diag.shape[0]
    A, C = zip(*[_reduce_diag(jnp.asarray(op.diag[a]), jnp.asarray(op.M[a])) for a in range(N)])
    U = [_reduce_off(jnp.asarray(op.upper[a]), jnp.asarray(op.lower[a]), C[a], C[a + 1]) for a in range(N - 1)]
    L = op.diag.shape[1]
    return Reduced(jnp.stack(A), jnp.stack(U) if U else jnp.zeros((0, L, L), dtype=complex), jnp.stack(C))


def _reduced(op) -> Reduced:
    return op if isinstance(op, Reduced) else reduce(op)


@jax.jit
def _inertia_step(A, U, S, shift):
    """Next Schur complement of A - shift and the number of its negative eigenvalues."""
    T = A - shift * jnp.eye(A.shape[0]) - U.conj().T @ jnp.linalg.solve(S, U)
    T = hermitian_part(T)
    return T, jnp.sum(jnp.linalg.eigvalsh(T) < 0)


def count_below(op, shift: float = 0.0) -> int:
    """Number of eigenvalues of H v = lambda M v below ``shift`` (Sylvester's law of inertia).

    The block factorization of A - shift is A - shift = L D L^dagger with D the Schur complements of the
    diagonal blocks; A - shift has as many negative eigenvalues as the blocks of D together. Exact up to
    rounding, also for eigenvalues the iteration of ``lowest`` could miss. ``shift = 0`` counts
    the unstable modes.
    """
    red = _reduced(op)
    N, L = red.A.shape[:2]
    S, zero = jnp.eye(L, dtype=complex), jnp.zeros((L, L), dtype=complex)
    count = 0
    for a in range(N):
        S, n = _inertia_step(red.A[a], red.U[a - 1] if a else zero, S, shift)
        count += int(n)
    return count


@jax.jit
def _factor_step(A, U, G_prev, shift):
    """W = G_prev^-1 U and the Cholesky factor of A - shift - W^dagger W (NaN if not positive definite)."""
    W = solve_triangular(G_prev, U, lower=True)
    return cholesky(hermitian_part(A - shift * jnp.eye(A.shape[0]) - W.conj().T @ W), lower=True), W


def _factor(red: Reduced, shift: float):
    """Block Cholesky factorization of A - shift: (G, Wpad), or None if A - shift is not positive definite.

    A - shift = Lf Lf^dagger with Lf[a, a] = G[a] and Lf[a+1, a] = W[a]^dagger. Wpad[a + 1] = W[a], with a
    zero block at both ends.
    """
    N, L = red.A.shape[:2]
    eye, zero = jnp.eye(L, dtype=complex), jnp.zeros((L, L), dtype=complex)
    G, W = [], [zero]
    for a in range(N):
        g, w = _factor_step(red.A[a], red.U[a - 1] if a else zero, G[-1] if a else eye, shift)
        if not bool(jnp.all(jnp.isfinite(g))):
            return None
        G.append(g)
        if a:
            W.append(w)
    return jnp.stack(G), jnp.stack(W + [zero])


@jax.jit
def _solve(G, Wpad, b):
    """(A - shift)^-1 b for b of shape (N, L), from the block Cholesky factors."""
    N = G.shape[0]

    def forward(y, i):
        y = solve_triangular(G[i], b[i] - Wpad[i].conj().T @ y, lower=True)
        return y, y

    def backward(x, i):
        x = solve_triangular(G[i], ys[i] - Wpad[i + 1] @ x, lower=True, trans="C")
        return x, x

    zero = jnp.zeros_like(b[0])
    _, ys = jax.lax.scan(forward, zero, jnp.arange(N))
    _, xs = jax.lax.scan(backward, zero, jnp.arange(N), reverse=True)
    return xs


@jax.jit
def _matvec(A, Upad, y):
    """A y for y of shape (N, L, k); Upad[a + 1] = U[a] with a zero block at both ends."""
    up = jnp.einsum("nij,njk->nik", Upad[1:], jnp.concatenate([y[1:], jnp.zeros_like(y[:1])]))
    down = jnp.einsum("nji,njk->nik", Upad[:-1].conj(), jnp.concatenate([jnp.zeros_like(y[:1]), y[:-1]]))
    return jnp.einsum("nij,njk->nik", A, y) + up + down


class BlockSpectrum(NamedTuple):
    values: np.ndarray  # (k,) lowest eigenvalues, ascending
    vectors: np.ndarray  # (N L, k) M-orthonormal modes, interface-major like the dense operator
    residual: np.ndarray  # (k,) ||A y - lambda y|| / ||A y|| in the standard form
    shift: float  # the shift used; it lies below every eigenvalue


def _shift_below(red: Reduced, scale: float):
    """A shift below the lowest eigenvalue, not much further from it than the eigenvalue is from zero,
    and its factorization. Zero if the operator is positive definite."""
    f = _factor(red, 0.0)
    if f is not None:
        return 0.0, f
    s, f = 1e-10 * scale, None
    while f is None:  # A + s is positive definite as soon as s > -lambda_min
        s *= 4
        f = _factor(red, -s)
    lo, hi = s / 4, s  # -hi < lambda_min <= -lo
    for _ in range(3):
        mid = np.sqrt(lo * hi)
        g = _factor(red, -mid)
        lo, hi, f = (lo, mid, g) if g is not None else (mid, hi, f)
    return -hi, f


def lowest(op, k: int = 6, tol: float = 1e-10, ncv: int | None = None) -> BlockSpectrum:
    """The k lowest eigenpairs of H v = lambda M v by shift-invert iteration on the block factorization.

    The shift is put below the whole spectrum (zero for a stable equilibrium), so the lowest eigenvalues
    are the dominant ones of (A - shift)^-1. One factorization costs N L^3; each iteration is one block
    triangular solve.
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    red = _reduced(op)
    N, L = red.A.shape[:2]
    n = N * L
    zero = jnp.zeros((1, L, L), dtype=complex)
    Upad = jnp.concatenate([zero, red.U, zero])
    scale = float(jnp.max(jnp.abs(jnp.diagonal(red.A, axis1=1, axis2=2))))
    shift, (G, Wpad) = _shift_below(red, scale)
    as_np = lambda x: np.asarray(x).reshape(n)
    inverse = LinearOperator((n, n), dtype=complex, matvec=lambda b: as_np(_solve(G, Wpad, jnp.asarray(b).reshape(N, L))))
    direct = LinearOperator((n, n), dtype=complex,
                            matvec=lambda y: as_np(_matvec(red.A, Upad, jnp.asarray(y).reshape(N, L, 1))))
    k = min(k, n - 2)
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    _, Y = eigsh(direct, k=k, sigma=shift, which="LM", OPinv=inverse, tol=tol, ncv=ncv, v0=v0)
    # Rayleigh-Ritz on the converged vectors: orthonormal modes also inside a degenerate eigenvalue
    Q = np.linalg.qr(Y)[0]
    T = Q.conj().T @ np.asarray(_matvec(red.A, Upad, jnp.asarray(Q).reshape(N, L, k))).reshape(n, k)
    val, Z = np.linalg.eigh((T + T.conj().T) / 2)
    Y = jnp.asarray(Q @ Z).reshape(N, L, k)
    AY = _matvec(red.A, Upad, Y)
    resid = jnp.linalg.norm((AY - Y * val).reshape(n, k), axis=0) / jnp.maximum(jnp.linalg.norm(AY.reshape(n, k), axis=0), 1e-300)
    V = jnp.stack([solve_triangular(red.C[a], Y[a], lower=True, trans="C") for a in range(N)])
    return BlockSpectrum(val, np.asarray(V).reshape(n, k), np.asarray(resid), shift)


def skew_ratio(op: BlockOperator) -> float:
    """||H - H^dagger|| / ||H|| from the blocks: zero for an exact force/coordinate duality."""
    num = sum(np.linalg.norm(d - d.conj().T) ** 2 for d in op.diag)
    num += 2 * sum(np.linalg.norm(u - l.conj().T) ** 2 for u, l in zip(op.upper, op.lower))
    den = sum(np.linalg.norm(x) ** 2 for x in (op.diag, op.upper, op.lower))
    return float(np.sqrt(num / den))


def apply(op: BlockOperator, v, which: str = "H"):
    """H v (``which="H"``, the raw operator, not its Hermitian part), M v ("M") or H_curv v ("curv")."""
    N, L = op.diag.shape[:2]
    x = np.asarray(v).reshape(N, L, -1)
    if which == "H":
        y = np.einsum("nij,njk->nik", op.diag, x)
        y[:-1] += np.einsum("nij,njk->nik", op.upper, x[1:])
        y[1:] += np.einsum("nij,njk->nik", op.lower, x[:-1])
    else:
        y = np.einsum("nij,njk->nik", op.M if which == "M" else op.curv, x)
    return y.reshape(np.shape(v))
