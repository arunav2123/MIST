"""Block form of the spectral-element interface Hessian for large harmonic windows, assembled over MPI ranks.

The operator of ``mist2.assemble`` in the layout of ``mist.blocks``: with N interfaces and L harmonics H is block
tridiagonal with L x L blocks, H_curv is block diagonal, and every block is real. M is block diagonal for the area
matrix and block tridiagonal for the kinetic matrix (``Resolution.mass_norm``), whose blocks [a, a+1] are
``BlockOperator.M_upper``. The dense route builds the element matrices of all regions in one compiled program and
stores (N L)^2 numbers. Here

* ``assemble`` takes one element at a time: an annular element of a region, or the Zernike element at the
  coordinate axis. The element matrix is summed one radial node after the other and condensed on the values of
  alpha at the two ends of the element, so the memory of a call does not depend on the number of nodes, elements
  and regions. The elements are shared among the ranks of an MPI communicator; every rank chains its contiguous
  share to one Schur complement (2L, 2L) per region and sends it to rank 0, which merges them
  (``element.merge``) and closes the regions with the face maps (``region``). The work is proportional to
  (elements) x ((order - 1) L)^3 and divides by the number of ranks.
* The kinetic matrix needs the Schur complement of every plasma region at mu = 0 beside the one at mu
  (``region.kinetic_blocks``). It comes from a second call of the same compiled program on the same elements, so
  the memory of a call is that of the area matrix (peak on the device with 261 harmonics: 260 MiB with either
  matrix, 132 MiB by blocks); the ranks chain and send it as the first one, and rank 0 closes it with the area
  matrices of the two faces. A plasma region with mu = 0 has one Schur complement for both, and the vacuum region
  of a free-boundary equilibrium has no inertia. H is the same, block for block. Time of the assembly over that
  with the area matrix: 1.41 and 1.56 with 21 and 33 harmonics (tokamak, NCSX at finite pressure), 1.89 with 261
  (NCSX in vacuum), 0.99 on W7-X in vacuum, where mu = 0.
* An element has nb = order + 1 functions per harmonic (axis element: axis_order + 1). While a few matrices of
  size nb L fit in the memory of a call (about 4 GiB: nb L below 9500), the element is condensed as in
  ``mist2.assemble``, by one pivoted LU of its interior block. A larger element is kept as its nb (nb + 1) / 2
  upper blocks (L, L), and its interior functions are eliminated one after the other, each by the LU of one
  block: the same Schur complement from half the storage, with no matrix larger than (L, nb L).
* ``count_below`` and ``lowest`` are the block factorisations of ``mist.blocks`` in real arithmetic: the count of
  the eigenvalues below a shift from the inertia, and the lowest modes, which are real, by shift-invert iteration.
  A problem as small as the Krylov space of that iteration is solved by the dense eigenproblem of its standard
  form. ``apply`` is that of ``mist.blocks``, with the blocks of M off the diagonal.
* Area matrix: H is first reduced to standard form block by block (``reduce``, the Cholesky factor of every block
  of M). The kinetic matrix couples neighbouring interfaces and has no standard form by blocks: ``count_below``
  takes the inertia of H - shift M, which is block tridiagonal, and ``lowest`` iterates on (H - shift M)^-1 M in
  the inner product of M from the block Cholesky factorisation of H - shift M. Both take the operator itself.
  The area matrix stays on its standard form: given to the routines of the pencil (M_upper = 0) its six lowest
  eigenvalues are the same to 5e-13 of the largest of them, and ``lowest`` takes 1.4 to 2.3 times the time (21 to
  261 harmonics).

The elimination by blocks does not pivot between blocks. Where the interior block is positive definite (|mu| below
the first Dirichlet resonance of the element) every pivot block is at least as well conditioned as the interior
block, and the result equals the pivoted LU to rounding. Beyond the resonance a pivot block can be ill conditioned
where the interior block is not: against Gaussian elimination in extended precision on the same element matrix, in
a scan of mu with up to 102 negative eigenvalues of the interior block, the largest error of the Schur complement
was 8e-12 of its largest entry (pivoted LU: 4e-12), and at single values of mu up to 80 times that of the LU.

Run ``mpirun -np P python script.py`` with ``comm=MPI.COMM_WORLD`` (mpi4py); ``assemble`` returns the operator on
rank 0 and None on the other ranks. Without a communicator everything runs in the process. The result equals
``mist2.assemble`` to rounding, for both mass matrices and any density of the kinetic one (``Resolution.density``;
kinetic matrix with 261 harmonics: 3.9e-16 of M, the six lowest eigenvalues to 3.0e-17 of the largest). It is not
traced, so it is not differentiable. The E x B matrix
(mass_norm = "exb") is not assembled by blocks: ``assemble`` refuses it.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cholesky, solve_triangular

from mist import geometry as geo
from mist.blocks import BlockSpectrum, _plan
from mist.blocks import apply as _apply
from mist.io import EquilibriumData

from .element import chain, condense, condense_blocks, merge
from .fourier import modes, window
from .node import jacobian_range, sym
from .operator import Operator, Resolution, _mode_labels, _program_key, check, density_profile
from .region import axis_edges, close, kinetic_blocks, tables
from .region import element_sum as _element

__all__ = ["BlockOperator", "BlockSpectrum", "Reduced", "apply", "assemble", "count_below", "dense", "lowest",
           "reduce"]

_BATCH_BYTES = 4 * 2**30  # device memory one call may take for elements condensed by one LU
_ELEMENT_MATRICES = 6  # matrices of the size of the element matrix that one element takes while it is condensed


class BlockOperator(NamedTuple):
    """H = H_bend + H_curv and M by blocks, real; interface a = 0..N-1 is the (a+1)-th interface from the axis.
    The fields of ``mist.blocks.BlockOperator``, the symmetry defect, and the blocks of M off the diagonal."""

    diag: np.ndarray  # (N, L, L) H[a, a]
    upper: np.ndarray  # (N-1, L, L) H[a, a+1]
    lower: np.ndarray  # (N-1, L, L) H[a+1, a]: the transposes of ``upper``
    M: np.ndarray  # (N, L, L) M[a, a]: the area Gram matrix, or the diagonal blocks of the kinetic matrix
    curv: np.ndarray  # (N, L, L) H_curv
    mn: np.ndarray  # (L, 2) harmonic labels (m, n)
    fold: np.ndarray  # (regions,) fold indicator of ``mist2.assemble``: positive unless the coordinates fold
    defect: float  # largest discarded part of a convolution matrix (0 for exact stellarator symmetry)
    M_upper: np.ndarray | None = None  # (N-1, L, L) M[a, a+1] of the kinetic matrix; None: M is block diagonal


def dense(op: BlockOperator) -> Operator:
    """The same operator as full real matrices (small problems, comparisons)."""
    N, L = op.diag.shape[:2]
    H, M, C = (np.zeros((N, L, N, L)) for _ in range(3))
    for a in range(N):
        H[a, :, a], M[a, :, a], C[a, :, a] = op.diag[a], op.M[a], op.curv[a]
    for a in range(N - 1):
        H[a, :, a + 1], H[a + 1, :, a] = op.upper[a], op.lower[a]
        if op.M_upper is not None:
            M[a, :, a + 1], M[a + 1, :, a] = op.M_upper[a], op.M_upper[a].T
    H, M, C = (jnp.asarray(x.reshape(N * L, N * L)) for x in (H, M, C))
    return Operator(H, M, H - C, C, op.mn, jnp.asarray(op.fold), jnp.asarray(op.defect))


def apply(op: BlockOperator, v, which: str = "H"):
    """H v (``which="H"``), M v ("M") or H_curv v ("curv") by blocks, for v of shape (N L,) or (N L, k)."""
    if which != "M" or op.M_upper is None:
        return _apply(op, v, which)
    N, L = op.diag.shape[:2]
    x = np.asarray(v).reshape(N, L, -1)
    y = np.einsum("nij,njk->nik", op.M, x)
    y[:-1] += np.einsum("nij,njk->nik", op.M_upper, x[1:])
    y[1:] += np.einsum("nji,njk->nik", op.M_upper, x[:-1])
    return y.reshape(np.shape(v))


# --- assembly ---------------------------------------------------------------------------------------


class _Region(NamedTuple):
    disc: bool  # the Zernike element on 0 <= r <= edges[0] comes first
    edges: np.ndarray  # (E + 1,) boundaries of the annular elements
    inner: jnp.ndarray
    outer: jnp.ndarray
    power: jnp.ndarray
    mu: jnp.ndarray
    bc: jnp.ndarray

    @property
    def units(self) -> int:
        return int(self.disc) + len(self.edges) - 1


def _regions(eq: EquilibriumData, res: Resolution, wall: float):
    """Elements and data of every region, as ``mist2.assemble`` sets them up."""
    out = []
    for r in range(eq.regions):
        if r == 0:
            disc, edges = res.axis == "zernike", axis_edges(res)
        else:  # the conducting wall may sit inside the vacuum region of a free-boundary equilibrium
            end = wall if eq.free and r == eq.regions - 1 else 1.0
            disc, edges = False, end * np.linspace(0, 1, res.elements + 1)
        power = jnp.asarray(geo.radial_power(eq, r), dtype=float)
        out.append(_Region(disc, edges, eq.rz[r], eq.rz[r + 1], power, eq.mu[r], eq.bc[r]))
    return out


def _condense(K, nb: int, keep: tuple, by_blocks: bool):
    """Schur complement of an element matrix of ``_element`` (``region.element_sum``) on its functions ``keep``
    (the first or the last ones): ``element.condense`` or, by blocks, ``element.condense_blocks``."""
    if not by_blocks:
        return condense(K, len(keep) * K.shape[0] // nb, keep[0] == 0)
    return condense_blocks(K, nb, keep)


@partial(jax.jit, static_argnames=("res", "by_blocks"))
def _annular(eq, res, n0, edges, inner, outer, power, mu, by_blocks: bool):
    """Schur complement (2L, 2L) of the annular elements between consecutive ``edges`` on alpha at edges[0] and
    edges[-1], with sJ, the fold indicator and the symmetry defect of their nodes."""
    md, grid, w = window(eq, res, n0)
    x, wx, phi, dphi = (jnp.asarray(t) for t in tables(res, eq.nfp)[1])

    def one(a, h):
        K, *rest = _element(eq, md, grid, w, inner, outer, power, mu, a + h * (x + 1) / 2, phi, dphi * (2 / h),
                            wx * (h / 2), by_blocks)
        return (_condense(K, res.order + 1, (0, 1), by_blocks), *rest)

    S, sJ, fold, defect = jax.vmap(one)(edges[:-1], edges[1:] - edges[:-1])
    return chain(S), sJ[0], jnp.min(fold), jnp.max(defect)


@partial(jax.jit, static_argnames=("res", "by_blocks"))
def _disc(eq, res, n0, inner, outer, power, mu, by_blocks: bool):
    """The Zernike element of the axis region in the layout of ``_annular``: its Schur complement on
    alpha(axis_radius) is the outer block and the rest is zero, so that ``element.merge`` joins it with the
    annular elements that follow."""
    md, grid, w = window(eq, res, n0)
    L, r0, N = md.m.shape[0], res.axis_radius, res.zernike_order
    rho, wq, A, dA = tables(res, eq.nfp)[0]
    K, sJ, fold, defect = _element(eq, md, grid, w, inner, outer, power, mu, jnp.asarray(r0 * rho),
                                   jnp.asarray(np.moveaxis(A, 1, 0)), jnp.asarray(np.moveaxis(dA, 1, 0) / r0),
                                   jnp.asarray(r0 * wq), by_blocks)
    return jnp.zeros((2 * L, 2 * L)).at[L:, L:].set(_condense(K, N + 1, (N,), by_blocks)), sJ, fold, defect


@partial(jax.jit, static_argnames=("res", "axis"))
def _close(eq, res, n0, S, sJ, ends, inner, outer, power, mu, bc, axis: bool):
    """``region.close`` on the Schur complement S (2L, 2L) of the elements of a region, with the fold indicator at
    the radii ``ends``."""
    md, grid, w = window(eq, res, n0)
    L = md.m.shape[0]
    fold = jnp.min(jax.vmap(lambda r: jacobian_range(eq, w, inner, outer, power, r))(ends))
    return (*close(eq, md, grid, w, S[L:, L:] if axis else S, sJ, inner, outer, power, mu, bc, axis), fold)


@partial(jax.jit, static_argnames=("res",))
def _kinetic(eq, res, n0, S0, area_in, area_out):
    """``region.kinetic_blocks`` of a plasma region: S0 (2L, 2L) the Schur complement of its elements at mu = 0,
    and the area matrices of its faces. Axis region: area_in is zero, so that the outer block of S0 alone enters."""
    return kinetic_blocks(modes(res, eq.nfp, n0).n, S0, area_in, area_out)


_merge_jit = jax.jit(merge)


def assemble(eq: EquilibriumData, res: Resolution, n0=None, wall=None, comm=None, batch: int | None = None,
             progress: bool = False) -> BlockOperator | None:
    """Assemble H and M by blocks, sharing the elements among the ranks of ``comm``.

    n0, wall: numbers in place of res.n0 and res.wall.
    comm: an mpi4py communicator, or None for this process alone. Every rank of the communicator must
          make the same call. Rank 0 returns the operator, the other ranks None. An error on any rank
          aborts the communicator.
    batch: annular elements condensed in one compiled call (default: as many as fit in about 4 GiB, one if they
           are condensed by blocks). The Zernike element is always a call of its own.
    progress: print one line per call with its rank and time, and on rank 0 the times of its steps.

    ``fold`` and ``defect`` are those of ``mist2.assemble``: fold must be positive. ``lower`` is a view of
    ``upper``.

    res.mass_norm = "kinetic": ``M`` holds the diagonal blocks of the kinetic matrix and ``M_upper`` its blocks
    [a, a+1]; with the area matrix ``M_upper`` is None. H is the same. The elements of a plasma region with mu != 0
    take two calls each and the shares of the ranks count elements, so the ranks that hold a region with one call
    (the vacuum region, a plasma region with mu = 0) end first.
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
    check(eq, res, n0, wall)
    if res.mass_norm == "exb":
        raise NotImplementedError('mist2.blocks assembles the area and the kinetic matrix: mass_norm = "exb" needs '
                                  "the dense route, mist2.assemble")
    if batch is not None and batch < 1:
        raise ValueError("batch must be None or a positive number of elements")
    kinetic = res.mass_norm == "kinetic"
    key = _program_key(replace(res, mass_norm="area"))  # the programs below do not depend on the mass matrix
    rho = None if res.density == "uniform" else np.asarray(density_profile(eq, res))  # of the plasma regions
    mode = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    regions = _regions(eq, res, float(res.wall if wall is None else wall))
    shares = _plan([g.units for g in regions], size)
    # regions with a second Schur complement, at mu = 0: the plasma regions, unless mu = 0 there already
    flow = [kinetic and r < eq.plasma_regions and float(g.mu) != 0 for r, g in enumerate(regions)]
    L = len(res.labels(eq.nfp))
    fit = lambda nb: _BATCH_BYTES // (_ELEMENT_MATRICES * 8 * (nb * L) ** 2)  # elements of one call, by one LU
    annular_blocks, disc_blocks = fit(res.order + 1) == 0, fit(res.zernike_order + 1) == 0
    if batch is None:
        batch = max(1, fit(res.order + 1))

    def response(piece):
        """Schur complement, sJ, fold indicator and symmetry defect of the elements [first, last) of a region,
        and their Schur complement at mu = 0 (None unless ``flow``)."""
        r, first, last = piece
        g = regions[r]
        calls = []
        if g.disc and first == 0:
            calls.append(("axis element", lambda mu: _disc(eq, key, mode, g.inner, g.outer, g.power, mu,
                                                           disc_blocks)))
        lo, hi = max(first - g.disc, 0), last - g.disc  # annular elements [lo, hi)
        for a in range(lo, hi, batch):
            b = min(a + batch, hi)
            calls.append((f"elements {a}-{b} of {len(g.edges) - 1}", lambda mu, a=a, b=b: _annular(
                eq, key, mode, jnp.asarray(g.edges[a : b + 1]), g.inner, g.outer, g.power, mu, annular_blocks)))
        D, D0, sJ, fold, defect = None, None, None, np.inf, 0.0
        for label, call in calls:
            t = time.perf_counter()
            Dp, s, f, d = call(g.mu)
            D, sJ = (Dp, float(s)) if D is None else (_merge_jit(D, Dp), sJ)
            fold, defect = min(fold, float(f)), max(defect, float(d))
            if progress:
                print(f"rank {rank}: region {r} {label}  {time.perf_counter() - t:.2f} s", flush=True)
            if flow[r]:  # the same elements at mu = 0, one call after the other: the memory of one
                t = time.perf_counter()
                Dp = call(jnp.zeros_like(g.mu))[0].block_until_ready()
                D0 = Dp if D0 is None else _merge_jit(D0, Dp)
                if progress:
                    print(f"rank {rank}: region {r} {label}, mu = 0  {time.perf_counter() - t:.2f} s", flush=True)
        return D, D0, (sJ, fold, defect)

    start = time.perf_counter()
    mine = [response(piece) for piece in shares[rank]]
    spent = {"own share": time.perf_counter() - start, "receive": 0.0, "merge": 0.0, "close": 0.0}
    if rank != 0:
        for i, (D, D0, scalars) in enumerate(mine):
            comm.Send(np.ascontiguousarray(np.asarray(D)), dest=0, tag=3 * i)
            comm.send(scalars, dest=0, tag=3 * i + 1)
            if D0 is not None:
                comm.Send(np.ascontiguousarray(np.asarray(D0)), dest=0, tag=3 * i + 2)
        return None

    def fetch(p, i):
        if p == 0:
            return mine[i]

        def matrix(tag):
            buf = np.empty((2 * L, 2 * L))
            comm.Recv(buf, source=p, tag=tag)
            return jnp.asarray(buf)

        t = time.perf_counter()
        D, scalars = matrix(3 * i), comm.recv(source=p, tag=3 * i + 1)
        D0 = matrix(3 * i + 2) if flow[shares[p][i][0]] else None
        spent["receive"] += time.perf_counter() - t
        return D, D0, scalars

    # The shares are contiguous, so going through the ranks in order visits every region from its
    # inner to its outer end, and the regions outwards. Rank 0 keeps one running Schur complement per region
    # (two with ``flow``), and for the kinetic blocks the area matrix of the outer face of the region before.
    R, N = eq.regions, eq.regions - 1
    bend, curv, M = (np.zeros((N, L, L)) for _ in range(3))
    upper = np.zeros((N - 1, L, L))
    M_upper = np.zeros((N - 1, L, L)) if kinetic else None
    sJ, fold, defect = np.zeros(R), np.full(R, np.inf), 0.0
    last_piece = {r: max((p, i) for p in range(size) for i, s in enumerate(shares[p]) if s[0] == r) for r in range(R)}
    running, flowing, inner_area = {}, {}, jnp.zeros((L, L))
    for p in range(size):
        for i, (r, _, _) in enumerate(shares[p]):
            D, D0, (s, f, d) = fetch(p, i)
            t = time.perf_counter()
            if r in running:
                running[r] = _merge_jit(running[r], D).block_until_ready()
            else:
                running[r], sJ[r] = D, s
            if D0 is not None:
                flowing[r] = _merge_jit(flowing[r], D0).block_until_ready() if r in flowing else D0
            spent["merge"] += time.perf_counter() - t
            fold[r], defect = min(fold[r], f), max(defect, d)
            if (p, i) != last_piece[r]:
                continue
            g = regions[r]
            t = time.perf_counter()
            ends = jnp.asarray([g.edges[0], g.edges[-1]])  # of the annular elements; r = 1 alone without them
            S = running.pop(r)
            Hloc, Cloc, area, d, f = _close(eq, key, mode, S, sJ[r], ends, g.inner, g.outer, g.power, g.mu, g.bc,
                                            r == 0)
            Hloc, Cloc = np.asarray(Hloc), np.asarray(Cloc)
            fold[r], defect = min(fold[r], float(f)), max(defect, float(d))
            if r >= 1:  # inner face of the region is interface r - 1 (0-based)
                bend[r - 1] += Hloc[0, 0]
                curv[r - 1] += Cloc[0]
            if r <= N - 1:  # outer face is interface r
                bend[r] += Hloc[1, 1]
                curv[r] += Cloc[1]
                if not kinetic:
                    M[r] = np.asarray(sym(area))
            if 1 <= r <= N - 1:
                upper[r - 1] = Hloc[0, 1]
            if kinetic and r < eq.plasma_regions:  # scattered as Hloc; S is the Schur complement at mu = 0 if mu = 0
                Kloc = np.asarray(_kinetic(eq, key, mode, flowing.pop(r) if flow[r] else S, inner_area, area))
                if rho is not None:
                    Kloc = rho[r] * Kloc
                if r >= 1:
                    M[r - 1] += Kloc[0, 0]
                if r <= N - 1:
                    M[r] += Kloc[1, 1]
                if 1 <= r <= N - 1:
                    M_upper[r - 1] = (Kloc[0, 1] + Kloc[1, 0].T) / 2
                inner_area = area
            spent["close"] += time.perf_counter() - t
    curv = (curv + curv.transpose(0, 2, 1)) / 2
    if kinetic:
        M = (M + M.transpose(0, 2, 1)) / 2
    fold = np.minimum(fold, sJ * sJ[0] * np.abs(fold))  # a region of the other orientation than the axis region
    if progress:
        print("rank 0: " + ", ".join(f"{k} {v:.1f} s" for k, v in spent.items()), flush=True)
    mn = np.asarray(_mode_labels(res, eq.nfp, None if n0 is None else mode))
    return BlockOperator(bend + curv, upper, upper.transpose(0, 2, 1), M, curv, mn, fold, defect, M_upper)


# --- eigenvalues ------------------------------------------------------------------------------------


class Reduced(NamedTuple):
    """Standard form A y = lambda y of H on M, real: y = C' v with M = C C' block by block."""

    A: jnp.ndarray  # (N, L, L) symmetric diagonal blocks
    U: jnp.ndarray  # (N-1, L, L) blocks [a, a+1]; the blocks [a+1, a] are their transposes
    C: jnp.ndarray  # (N, L, L) lower Cholesky factors of the blocks of M


@jax.jit
def _reduce_diag(H, M):
    C = cholesky(sym(M), lower=True)
    X = solve_triangular(C, sym(H), lower=True)
    return sym(solve_triangular(C, X.T, lower=True).T), C


@jax.jit
def _reduce_off(up, Ca, Cb):
    return solve_triangular(Cb, solve_triangular(Ca, up, lower=True).T, lower=True).T


def reduce(op: BlockOperator) -> Reduced:
    """Reduce H v = lambda M v to standard form block by block (Cholesky of every block of M). Area matrix only:
    the kinetic matrix is not block diagonal, and ``count_below`` and ``lowest`` take its operator as it is."""
    if op.M_upper is not None:
        raise ValueError("the kinetic matrix couples neighbouring interfaces and has no standard form block by "
                         "block: count_below and lowest take the operator itself")
    N, L = op.diag.shape[:2]
    A, C = zip(*[_reduce_diag(jnp.asarray(op.diag[a]), jnp.asarray(op.M[a])) for a in range(N)])
    U = [_reduce_off(jnp.asarray(op.upper[a]), C[a], C[a + 1]) for a in range(N - 1)]
    return Reduced(jnp.stack(A), jnp.stack(U) if U else jnp.zeros((0, L, L)), jnp.stack(C))


def _reduced(op) -> Reduced:
    return op if isinstance(op, Reduced) else reduce(op)


class _Pencil(NamedTuple):
    """H v = lambda M v with M block tridiagonal (kinetic matrix): the blocks on the device."""

    A: jnp.ndarray  # (N, L, L) H[a, a], symmetric
    U: jnp.ndarray  # (N-1, L, L) H[a, a+1]
    B: jnp.ndarray  # (N, L, L) M[a, a], symmetric
    E: jnp.ndarray  # (N-1, L, L) M[a, a+1]


def _pencil(op) -> _Pencil | None:
    """The blocks of an operator with the kinetic matrix; None for the area matrix and for a standard form."""
    if isinstance(op, Reduced) or op.M_upper is None:
        return None
    half = lambda x: (x + x.transpose(0, 2, 1)) / 2
    return _Pencil(half(jnp.asarray(op.diag)), jnp.asarray(op.upper), half(jnp.asarray(op.M)), jnp.asarray(op.M_upper))


def _shifted(pen: _Pencil, shift: float) -> Reduced:
    """H - shift M in the layout of a standard form: ``_inertia_step`` and ``_factor`` take it at the shift zero."""
    return Reduced(pen.A - shift * pen.B, pen.U - shift * pen.E, None)


@jax.jit
def _inertia_step(A, U, S, shift):
    """Next Schur complement of A - shift and the number of its negative eigenvalues."""
    T = sym(A - shift * jnp.eye(A.shape[0]) - U.T @ jnp.linalg.solve(S, U))
    return T, jnp.sum(jnp.linalg.eigvalsh(T) < 0)


def count_below(op, shift: float = 0.0) -> int:
    """Number of eigenvalues of H v = lambda M v below ``shift`` (Sylvester's law of inertia): A - shift has as
    many negative eigenvalues as the Schur complements of its diagonal blocks together. Exact up to rounding, also
    for eigenvalues that the iteration of ``lowest`` could miss. ``shift = 0`` counts the unstable modes.

    op: a ``BlockOperator`` or, for the area matrix, its standard form (``reduce``). Kinetic matrix: the same count
    on the blocks of H - shift M, which is block tridiagonal and has as many negative eigenvalues, M being positive
    definite."""
    pen = _pencil(op)
    red, shift = (_reduced(op), shift) if pen is None else (_shifted(pen, shift), 0.0)
    N, L = red.A.shape[:2]
    S, zero = jnp.eye(L), jnp.zeros((L, L))
    count = 0
    for a in range(N):
        S, n = _inertia_step(red.A[a], red.U[a - 1] if a else zero, S, shift)
        count += int(n)
    return count


@jax.jit
def _factor_step(A, U, G_prev, shift):
    """W = G_prev^-1 U and the Cholesky factor of A - shift - W' W (NaN if not positive definite)."""
    W = solve_triangular(G_prev, U, lower=True)
    return cholesky(sym(A - shift * jnp.eye(A.shape[0]) - W.T @ W), lower=True), W


def _factor(red: Reduced, shift: float):
    """Block Cholesky factorisation A - shift = F F' with F[a, a] = G[a] and F[a+1, a] = W[a]': (G, Wpad) with
    Wpad[a + 1] = W[a] and a zero block at both ends, or None if A - shift is not positive definite."""
    N, L = red.A.shape[:2]
    eye, zero = jnp.eye(L), jnp.zeros((L, L))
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
        y = solve_triangular(G[i], b[i] - Wpad[i].T @ y, lower=True)
        return y, y

    def backward(x, i):
        x = solve_triangular(G[i], ys[i] - Wpad[i + 1] @ x, lower=True, trans="T")
        return x, x

    zero = jnp.zeros_like(b[0])
    _, ys = jax.lax.scan(forward, zero, jnp.arange(N))
    _, xs = jax.lax.scan(backward, zero, jnp.arange(N), reverse=True)
    return xs


@jax.jit
def _forward(G, Wpad, b):
    """F^-1 b for b of shape (N, L, k), F the block Cholesky factor of ``_factor``."""

    def step(y, i):
        y = solve_triangular(G[i], b[i] - Wpad[i].T @ y, lower=True)
        return y, y

    return jax.lax.scan(step, jnp.zeros_like(b[0]), jnp.arange(G.shape[0]))[1]


@jax.jit
def _matvec(A, Upad, y):
    """A y for y of shape (N, L, k); Upad[a + 1] = U[a] with a zero block at both ends."""
    up = jnp.einsum("nij,njk->nik", Upad[1:], jnp.concatenate([y[1:], jnp.zeros_like(y[:1])]))
    down = jnp.einsum("nji,njk->nik", Upad[:-1], jnp.concatenate([jnp.zeros_like(y[:1]), y[:-1]]))
    return jnp.einsum("nij,njk->nik", A, y) + up + down


def _shift_below(factor, scale: float):
    """A shift below the lowest eigenvalue, not much further from it than the eigenvalue is from zero, and its
    factorisation. Zero if the operator is positive definite. factor(shift): the factorisation of the operator
    minus the shift (``_factor``), or None if that is not positive definite."""
    f = factor(0.0)
    if f is not None:
        return 0.0, f
    s, f = 1e-10 * scale, None
    while f is None:  # A + s is positive definite as soon as s > -lambda_min
        s *= 4
        f = factor(-s)
    lo, hi = s / 4, s  # -hi < lambda_min <= -lo
    for _ in range(3):
        mid = np.sqrt(lo * hi)
        g = factor(-mid)
        lo, hi, f = (lo, mid, g) if g is not None else (mid, hi, f)
    return -hi, f


def lowest(op, k: int = 6, tol: float = 1e-10, ncv: int | None = None) -> BlockSpectrum:
    """The k lowest eigenpairs of H v = lambda M v, with real M-orthonormal modes; all of them if the problem has
    fewer than k.

    Shift-invert iteration (ARPACK) on the block factorisation: the shift is put below the whole spectrum (zero
    for a stable equilibrium), so the lowest eigenvalues are the dominant ones of (A - shift)^-1. One factorisation
    costs N L^3 and each iteration one block triangular solve. Where the Krylov space of the iteration,
    max(2 k + 1, 20) vectors, would be the whole space, the standard form is solved as a dense eigenproblem
    instead. The Rayleigh-Ritz step on the converged vectors gives orthonormal modes also inside a degenerate
    eigenvalue.

    op: a ``BlockOperator`` or, for the area matrix, its standard form (``reduce``). Kinetic matrix: there is no
    standard form by blocks, and the iteration is that of (H - shift M)^-1 M in the inner product of M (ARPACK,
    generalised shift-invert mode), from the block Cholesky factorisation of H - shift M, which is block
    tridiagonal; each iteration takes one block triangular solve and one product with M. The Rayleigh-Ritz step
    is that of the pencil, (Y' H Y) z = lambda (Y' M Y) z.

    ``residual`` is |A y - lambda y| / |A y| in the standard form A = C^-1 H C^-T, y = C' v, with M = C C' the
    Cholesky factorisation of M: block by block for the area matrix; for the kinetic matrix C is block bidiagonal,
    A is not formed and the norms are those of C^-1 (H v - lambda M v) and C^-1 H v.
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    if k < 1:
        raise ValueError("k must be a positive number of modes")
    pen = _pencil(op)
    if pen is not None:
        return _lowest_pencil(pen, k, tol, ncv)
    red = _reduced(op)
    N, L = red.A.shape[:2]
    n = N * L
    k = min(k, n)
    zero = jnp.zeros((1, L, L))
    Upad = jnp.concatenate([zero, red.U, zero])
    matvec = lambda Y: np.asarray(_matvec(red.A, Upad, jnp.asarray(Y.reshape(N, L, -1)))).reshape(n, -1)
    shift, (G, Wpad) = _shift_below(partial(_factor, red),
                                    float(jnp.max(jnp.abs(jnp.diagonal(red.A, axis1=1, axis2=2)))))
    if n <= max(2 * k + 1, 20):
        Q = np.linalg.eigh(sym(matvec(np.eye(n))))[1][:, :k]
    else:
        inverse = lambda b: np.asarray(_solve(G, Wpad, jnp.asarray(b).reshape(N, L))).reshape(n)
        Y = eigsh(LinearOperator((n, n), dtype=float, matvec=lambda y: matvec(y)[:, 0]), k=k, sigma=shift, which="LM",
                  OPinv=LinearOperator((n, n), dtype=float, matvec=inverse), tol=tol, ncv=ncv,
                  v0=np.random.default_rng(0).standard_normal(n))[1]
        Q = np.linalg.qr(Y)[0]
    val, Z = np.linalg.eigh(sym(Q.T @ matvec(Q)))
    Y = Q @ Z
    AY = matvec(Y)
    resid = np.linalg.norm(AY - Y * val, axis=0) / np.maximum(np.linalg.norm(AY, axis=0), 1e-300)
    Y = jnp.asarray(Y.reshape(N, L, k))
    V = np.stack([np.asarray(solve_triangular(red.C[a], Y[a], lower=True, trans="T")) for a in range(N)])
    return BlockSpectrum(val, V.reshape(n, k), resid, shift)


def _lowest_pencil(pen: _Pencil, k: int, tol: float, ncv: int | None) -> BlockSpectrum:
    """``lowest`` for the kinetic matrix: the pencil (H, M) with both matrices block tridiagonal."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import LinearOperator, eigsh

    N, L = pen.A.shape[:2]
    n = N * L
    k = min(k, n)
    mass = _factor(Reduced(pen.B, pen.E, None), 0.0)  # M = C C'
    if mass is None:
        raise ValueError("the kinetic matrix is not positive definite: see the fold indicator of the operator")
    zero = jnp.zeros((1, L, L))
    Upad, Epad = (jnp.concatenate([zero, X, zero]) for X in (pen.U, pen.E))
    Hv = lambda Y: np.asarray(_matvec(pen.A, Upad, jnp.asarray(Y.reshape(N, L, -1)))).reshape(n, -1)
    Mv = lambda Y: np.asarray(_matvec(pen.B, Epad, jnp.asarray(Y.reshape(N, L, -1)))).reshape(n, -1)
    diagonal = lambda D: jnp.diagonal(D, axis1=1, axis2=2)
    scale = float(jnp.max(jnp.abs(diagonal(pen.A) / diagonal(pen.B))))  # Rayleigh quotients of the unit vectors
    shift, (G, Wpad) = _shift_below(lambda s: _factor(_shifted(pen, s), 0.0), scale)
    if n <= max(2 * k + 1, 20):
        Y = eigh(sym(Hv(np.eye(n))), sym(Mv(np.eye(n))))[1][:, :k]
    else:
        linear = lambda f: LinearOperator((n, n), dtype=float, matvec=f)
        inverse = lambda b: np.asarray(_solve(G, Wpad, jnp.asarray(b).reshape(N, L))).reshape(n)
        Y = eigsh(linear(lambda y: Hv(y)[:, 0]), k=k, M=linear(lambda y: Mv(y)[:, 0]), sigma=shift, which="LM",
                  OPinv=linear(inverse), tol=tol, ncv=ncv, v0=np.random.default_rng(0).standard_normal(n))[1]
    val, Z = eigh(sym(Y.T @ Hv(Y)), sym(Y.T @ Mv(Y)))
    V = Y @ Z
    HV = Hv(V)
    norm = lambda X: np.linalg.norm(np.asarray(_forward(*mass, jnp.asarray(X.reshape(N, L, k)))).reshape(n, k), axis=0)
    return BlockSpectrum(val, V, norm(HV - Mv(V) * val) / np.maximum(norm(HV), 1e-300), shift)
