"""Block form of the Hessian (mist.blocks): the assembly shared among ranks equals the dense one, and
the block eigenvalue routines equal the dense eigenvalue problem."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import mist as mx
from mist import blocks
from tests import cylinder as cyl
from tests.conftest import ROOT
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0

RES = mx.Resolution(n0=50, m_range=(1, 5), j_range=(-1, 1), steps=9, grid=32)


def _eq(free=True):
    return cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=free)


def _five_regions():
    """Four interfaces, so the Hessian has blocks that are not next to the axis or the wall."""
    regions = [cyl.Region(0.8, 1.0), cyl.Region(-0.6, 1.0, 0.2), cyl.Region(0.5, 0.9, 0.1), cyl.Region(-0.3, 1.0, 0.1),
               cyl.Region(0, 0.95, 0.5)]
    return cyl.torus_equilibrium(np.array([0.4, 0.6, 0.8, 1.0, 1.4]), regions, R0, NFP, free=True)


class Ranks:
    """The ranks of a communicator run one after the other in this process: 1 .. size-1, then 0."""

    def __init__(self, size):
        self.size, self.rank, self.box = size, 0, {}

    def Get_rank(self):
        return self.rank

    def Get_size(self):
        return self.size

    def Send(self, buf, dest, tag):
        self.box[self.rank, tag] = np.array(buf)

    send = Send

    def Recv(self, buf, source, tag):
        buf[...] = self.box.pop((source, tag))

    def recv(self, source, tag):
        return self.box.pop((source, tag))

    def Abort(self, code):
        raise RuntimeError("abort")

    def run(self, fn):
        for self.rank in list(range(1, self.size)) + [0]:
            out = fn(self)
            assert (out is None) == (self.rank != 0)
        assert not self.box
        return out


def same(a, b):
    scale = np.abs(np.asarray(b)).max()
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-11 * scale)


def test_shares_cover_every_segment_once_and_are_balanced():
    for counts, size in (([18, 9, 9], 1), ([18, 9, 9], 4), ([28, 14, 14, 14], 7), ([4, 2], 9)):
        shares = blocks._plan(counts, size)
        seen = [(r, s) for share in shares for r, a, b in share for s in range(a, b)]
        assert seen == [(r, s) for r, n in enumerate(counts) for s in range(n)]  # all, once, in order
        sizes = [sum(b - a for _, a, b in share) for share in shares]
        assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize("free, wall, five", [(True, 1.0, False), (True, 0.6, False), (False, 1.0, False), (True, 0.8, True)])
def test_block_assembly_equals_the_dense_one(free, wall, five):
    eq = _five_regions() if five else _eq(free)
    ref = mx.assemble(eq, RES, wall=wall if free else None)
    for size, batch in ((1, None), (1, 2), (3, 1), (5, 4), (40, None)):  # 40 ranks: more than segments in a region
        op = Ranks(size).run(lambda comm: blocks.assemble(eq, RES, wall=wall if free else None, comm=comm, batch=batch))
        full = blocks.dense(op)
        same(full.H, ref.H), same(full.M, ref.M), same(full.H_curv, ref.H_curv), same(full.H_bend, ref.H_bend)
        assert np.all(op.fold > 0)
    np.testing.assert_array_equal(op.mn, ref.mn)
    np.testing.assert_allclose(blocks.skew_ratio(op), float(mx.eig.skew_ratio(ref.H)), rtol=1e-6, atol=1e-13)
    v = np.random.default_rng(0).standard_normal((ref.H.shape[0], 2))
    same(blocks.apply(op, v), np.asarray(ref.H) @ v), same(blocks.apply(op, v, "M"), np.asarray(ref.M) @ v)


def test_mode_number_given_as_a_number():
    eq = _eq()
    op = blocks.assemble(eq, RES, n0=53.0, wall=0.7)
    ref = mx.assemble(eq, RES, n0=53.0, wall=0.7)
    same(blocks.dense(op).H, ref.H)
    np.testing.assert_array_equal(op.mn, np.asarray(ref.mn))


@pytest.mark.parametrize("five", [False, True])
def test_count_and_lowest_modes_equal_the_dense_eigenvalue_problem(five):
    eq = _five_regions() if five else _eq()
    for wall in (1.0, 0.5):
        ref = mx.assemble(eq, RES, wall=wall)
        w = np.asarray(mx.generalized_eigh(ref.H, ref.M)[0])
        op = blocks.assemble(eq, RES, wall=wall)
        red = blocks.reduce(op)
        for shift in (0.0, float((w[len(w) // 2] + w[len(w) // 2 + 1]) / 2), float(w[0] - 1.0), float(w[-1] + 1.0)):
            assert blocks.count_below(red, shift) == int(np.sum(w < shift))
        sp = blocks.lowest(red, k=5)
        np.testing.assert_allclose(sp.values, w[:5], rtol=1e-9, atol=1e-12 * np.abs(w).max())
        assert sp.shift <= w[0] and np.all(sp.residual < 1e-8)
        V = sp.vectors
        np.testing.assert_allclose(V.conj().T @ blocks.apply(op, V, "M"), np.eye(5), atol=1e-9)
        Hh = (np.asarray(ref.H) + np.asarray(ref.H).conj().T) / 2
        np.testing.assert_allclose(Hh @ V, (np.asarray(ref.M) @ V) * sp.values, atol=1e-8 * np.abs(Hh).max())
        assert blocks.lowest(op, k=2).values.shape == (2,)  # the operator itself is accepted too


def test_negative_eigenvalues_are_found_below_a_negative_shift():
    """An operator with unstable modes: the shift has to be moved below the spectrum."""
    op = blocks.assemble(_five_regions(), RES)
    shifted = op._replace(diag=op.diag - 0.5 * _spread(op) * op.M)  # H - c M: every eigenvalue moves down by c
    ref = mx.generalized_eigh(*blocks.dense(shifted)[:2])[0]
    ref = np.asarray(ref)
    assert ref[0] < 0 < ref[-1]
    sp = blocks.lowest(shifted, k=4)
    np.testing.assert_allclose(sp.values, ref[:4], rtol=1e-9, atol=1e-12 * np.abs(ref).max())
    assert sp.shift < ref[0]
    assert blocks.count_below(shifted, 0.0) == int(np.sum(ref < 0))


def _spread(op):
    w = np.asarray(mx.generalized_eigh(*blocks.dense(op)[:2])[0])
    return float(w[-1] - w[0])


@pytest.mark.mpi
def test_three_mpi_ranks_give_the_same_operator(tmp_path):
    pytest.importorskip("mpi4py")
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun not found")
    code = (
        "import numpy as np, mist as mx\n"
        "from mpi4py import MPI\n"
        "from mist import blocks\n"
        "from tests import cylinder as cyl\n"
        "from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0\n"
        "from tests.test_blocks import RES\n"
        "eq = cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)\n"
        "op = blocks.assemble(eq, RES, wall=0.6, comm=MPI.COMM_WORLD)\n"
        "assert (op is None) == (MPI.COMM_WORLD.Get_rank() != 0)\n"
        "if op is not None:\n"
        "    ref = mx.assemble(eq, RES, wall=0.6)\n"
        "    err = np.abs(np.asarray(blocks.dense(op).H) - np.asarray(ref.H)).max() / np.abs(np.asarray(ref.H)).max()\n"
        f"    open(r'{tmp_path / 'err'}', 'w').write(repr(float(err)) + ' ' + str(MPI.COMM_WORLD.Get_size()))\n"
    )
    # a clean MPI environment: this test may itself run inside an MPI process
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_", "ORTE_", "OPAL_"))}
    env.update(JAX_PLATFORMS="cpu", MIST_CACHE="0", PYTHONPATH=str(ROOT))
    run = subprocess.run(["mpirun", "-np", "3", "--oversubscribe", "--bind-to", "none", sys.executable, "-c", code],
                         env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr[-2000:]
    err, size = (tmp_path / "err").read_text().split()
    assert int(size) == 3 and float(err) < 1e-11
