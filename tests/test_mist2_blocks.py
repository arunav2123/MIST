"""Block form of the spectral-element Hessian (mist2.blocks): the assembly shared among ranks equals the dense
one (mist2.assemble), and the block eigenvalue routines equal the dense eigenvalue problem."""
import os
import shutil
import subprocess
import sys
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

import mist2
from mist2 import blocks
from tests import cylinder as cyl
from tests import mist2_reference as ref
from tests.conftest import ROOT
from tests.test_blocks import Ranks, _eq, _five_regions
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0

RES = mist2.Resolution(n0=50, m_range=(1, 5), j_range=(-1, 1), grid=32)
RADIAL = {
    "default": {},  # the Zernike element fills the axis region
    "disc": dict(axis_radius=0.3, axis_elements=2),  # Zernike element and two annular elements in the axis region
    "cut": dict(axis="cut", axis_radius=1e-2, axis_elements=3),  # conducting core
    "order8": dict(order=8, elements=3, axis_order=6),
}
SIZES = ((1, None), (1, 1), (3, 1), (5, 4), (40, None))  # (ranks, batch); 40 ranks: more than there are elements
EPS = np.finfo(float).eps


def resolution(radial="default"):
    return replace(RES, **RADIAL[radial])


def same(a, b, tol=1e-14):
    scale = np.abs(np.asarray(b)).max()
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=tol * scale)


def by_blocks(monkeypatch, res=None):
    """No memory for the LU of an element matrix: every element is condensed by blocks. With a resolution: memory
    for the LU of one annular element and no more, so that the Zernike element, which has more functions, is
    condensed by blocks and the annular elements are not. Returns the list of the calls (function, by blocks)."""
    one = 0 if res is None else blocks._ELEMENT_MATRICES * 8 * ((res.order + 1) * len(res.labels(NFP))) ** 2
    monkeypatch.setattr(blocks, "_BATCH_BYTES", one)
    calls = []

    def recorded(name, fn):
        def call(*args):
            calls.append((name, args[-1]))
            return fn(*args)
        return call

    for name in ("_disc", "_annular"):
        monkeypatch.setattr(blocks, name, recorded(name, getattr(blocks, name)))
    return calls


def compare(eq, res, wall, sizes=SIZES, tol=1e-14):
    """Blocks from every (ranks, batch) of ``sizes`` against mist2.assemble; returns the last block operator."""
    reference = mist2.assemble(eq, res, wall=wall)
    for size, batch in sizes:
        op = Ranks(size).run(lambda comm: blocks.assemble(eq, res, wall=wall, comm=comm, batch=batch))
        full = blocks.dense(op)
        for a, b in zip(full[:4], reference[:4]):  # H, M, H_bend, H_curv
            same(a, b, tol)
        np.testing.assert_allclose(op.fold, np.asarray(reference.fold), rtol=10 * EPS)
        assert np.all(op.fold > 0) and op.diag.dtype == op.upper.dtype == op.M.dtype == float
        np.testing.assert_array_equal(op.diag, op.diag.transpose(0, 2, 1))  # symmetric without rounding, as H
        np.testing.assert_array_equal(op.M, op.M.transpose(0, 2, 1))
        np.testing.assert_array_equal(op.lower, op.upper.transpose(0, 2, 1))
    np.testing.assert_array_equal(op.mn, reference.mn)
    return op, reference


def test_shares_cover_every_unit_once_and_are_balanced():
    """Identity: the shares of the ranks are a partition of the elements in order, of sizes that differ by at
    most one. The units of a region are its annular elements and, in the axis region, the Zernike element."""
    eq = _eq()
    units = {name: [g.units for g in blocks._regions(eq, resolution(name), 0.6)] for name in RADIAL}
    assert units == {"default": [1, 2, 2], "disc": [3, 2, 2], "cut": [3, 2, 2], "order8": [1, 3, 3]}
    for counts, size in ((units["default"], 1), (units["disc"], 4), ([1, 2, 2, 2, 2, 2], 7), ([4, 2], 9)):
        shares = blocks._plan(counts, size)
        seen = [(r, s) for share in shares for r, a, b in share for s in range(a, b)]
        assert seen == [(r, s) for r, n in enumerate(counts) for s in range(n)]  # all, once, in order
        sizes = [sum(b - a for _, a, b in share) for share in shares]
        assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize("free, wall, five, radial, blockwise", [
    (True, 1.0, False, "default", False), (True, 0.6, False, "disc", False), (False, None, False, "cut", False),
    (True, 0.6, False, "disc", True), (True, 0.6, False, "default", "axis"),
    pytest.param(True, 0.8, True, "default", False, marks=pytest.mark.slow),
    pytest.param(True, 0.6, False, "cut", False, marks=pytest.mark.slow),
    pytest.param(False, None, False, "disc", False, marks=pytest.mark.slow),
    pytest.param(True, 0.8, True, "order8", False, marks=pytest.mark.slow),
    pytest.param(True, 1.0, False, "default", True, marks=pytest.mark.slow),
    pytest.param(False, None, False, "cut", True, marks=pytest.mark.slow),
    pytest.param(True, 0.8, True, "order8", True, marks=pytest.mark.slow),
])
def test_block_assembly_equals_the_dense_one(monkeypatch, free, wall, five, radial, blockwise):
    """Against mist2.assemble on the torus cylinder (free and fixed boundary, wall inside the vacuum region,
    three and five regions), for 1 to 40 ranks run one after the other, the elements condensed by one LU, by
    blocks, or the Zernike element by blocks and the annular elements by one LU ("axis"): every matrix to 1e-14 of
    its largest entry (measured: at most 1.3e-15), the fold indicator to rounding (measured: equal). The cases by
    blocks that are not marked slow take 1 and 3 ranks, one element per call."""
    if blockwise:
        calls = by_blocks(monkeypatch, resolution(radial) if blockwise == "axis" else None)
    eq = _five_regions() if five else _eq(free)
    sizes = ((1, None), (3, 1)) if blockwise and wall == 0.6 else SIZES
    op, reference = compare(eq, resolution(radial), wall, sizes)
    if blockwise:
        assert set(calls) == {("_annular", blockwise != "axis")} | ({("_disc", True)} if radial != "cut" else set())
    v = np.random.default_rng(0).standard_normal((reference.H.shape[0], 2))
    same(blocks.apply(op, v), np.asarray(reference.H) @ v), same(blocks.apply(op, v, "M"), np.asarray(reference.M) @ v)
    same(blocks.apply(op, v, "curv"), np.asarray(reference.H_curv) @ v)


@pytest.mark.slow
@pytest.mark.parametrize("blockwise", [False, True])
@pytest.mark.parametrize("name, setting, wall, mirror", [
    ("tokamak", "accurate", 0.5, False), ("ncsx_p1.00", "default", 1.0, False), ("ncsx_p1.00", "accurate", 1.0, False),
    ("ncsx_p1.00", "default", 1.0, True)])
def test_block_assembly_equals_the_dense_one_on_stored_equilibria(monkeypatch, name, setting, wall, mirror, blockwise):
    """Against mist2.assemble on a free-boundary tokamak (nine regions, wall halfway), on NCSX at finite pressure
    (six regions, mu != 0) and on its mirror image (sJ = -1 in every region), 1 and 4 ranks, the elements condensed
    by one LU or by blocks: every matrix to 2e-13 of its largest entry (measured: 3.0e-14 for H_curv of the
    tokamak, 9.0e-15 for H of NCSX), the fold indicator to rounding (measured: 9e-16). On the mirror image the
    five lowest eigenvalues of the block route are those of the dense matrices to 1e-15 of the largest."""
    if blockwise:
        by_blocks(monkeypatch)
    eq = ref.load(name)[0]
    if mirror:
        eq = ref.mirror_image(eq)
    op, reference = compare(eq, ref.resolution(name, setting), wall if eq.free else None, sizes=((1, None), (4, 1)),
                            tol=2e-13)
    if mirror:
        w = eigh(np.asarray(reference.H), np.asarray(reference.M), eigvals_only=True)
        np.testing.assert_allclose(blocks.lowest(op, k=5).values, w[:5], rtol=0, atol=1e-15 * np.abs(w).max())
        assert blocks.count_below(op, 0.0) == int(np.sum(w < 0))


@pytest.mark.slow
@pytest.mark.parametrize("blockwise", [False, True])
@pytest.mark.parametrize("mu, region", [(9.0, 0), (14.0, 0), (30.0, 1)])
def test_block_assembly_beyond_a_dirichlet_resonance(monkeypatch, mu, region, blockwise):
    """Against mist2.assemble on the torus cylinder with mu of the axis region or of the annular region beyond
    Dirichlet resonances of its elements (their interior blocks have 19 to 43 negative eigenvalues and condition
    numbers up to 2e7, so rounding is amplified in both routes): every matrix to 3e-11 of its largest entry
    (measured: 3.0e-12 to 3.5e-12 in both routes)."""
    if blockwise:
        by_blocks(monkeypatch)
    regions = [cyl.Region(*g) for g in ref.REGIONS]
    regions[region] = cyl.Region(mu, *ref.REGIONS[region][1:])
    eq = cyl.torus_equilibrium(ref.RADII, regions, ref.R0, ref.NFP)
    res = mist2.Resolution(n0=50, m_range=(-3, 4), j_range=(-1, 1), grid=32, order=10, axis_order=12)
    compare(eq, res, None, sizes=((1, None), (3, 1)), tol=3e-11)


def test_mode_number_given_as_a_number():
    """Against mist2.assemble with the same n0 and wall given as numbers."""
    eq = _eq()
    op = blocks.assemble(eq, RES, n0=53.0, wall=0.7)
    reference = mist2.assemble(eq, RES, n0=53.0, wall=0.7)
    same(blocks.dense(op).H, reference.H)
    np.testing.assert_array_equal(op.mn, np.asarray(reference.mn))


@pytest.mark.parametrize("five", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_count_and_lowest_modes_equal_the_dense_eigenvalue_problem(five):
    """Against the generalized eigenproblem of the dense H on M (scipy.linalg.eigh): the count below four shifts
    is equal; the five lowest eigenvalues agree to 2e-13 (measured: 4.9e-14); the modes are real, M-orthonormal
    to 5e-15 (measured: 1.6e-15) and satisfy H v = lambda M v to 5e-15 of the largest entry of H (5.4e-16); the
    residual of the iteration is below 5e-12 (measured: 5.8e-13)."""
    eq = _five_regions() if five else _eq()
    for wall in (1.0, 0.5):
        reference = mist2.assemble(eq, RES, wall=wall)
        H, M = np.asarray(reference.H), np.asarray(reference.M)
        w = eigh(H, M, eigvals_only=True)
        op = blocks.assemble(eq, RES, wall=wall)
        red = blocks.reduce(op)
        for shift in (0.0, float((w[len(w) // 2] + w[len(w) // 2 + 1]) / 2), float(w[0] - 1.0), float(w[-1] + 1.0)):
            assert blocks.count_below(red, shift) == int(np.sum(w < shift))
        sp = blocks.lowest(red, k=5)
        np.testing.assert_allclose(sp.values, w[:5], rtol=2e-13, atol=0)
        np.testing.assert_allclose(sp.residual, 0, rtol=0, atol=5e-12)
        assert sp.shift <= w[0]
        V = sp.vectors
        assert V.dtype == float
        np.testing.assert_allclose(V.T @ blocks.apply(op, V, "M"), np.eye(5), rtol=0, atol=5e-15)
        np.testing.assert_allclose(H @ V, (M @ V) * sp.values, rtol=0, atol=5e-15 * np.abs(H).max())
        assert blocks.lowest(op, k=2).values.shape == (2,)  # the operator itself is accepted too


@pytest.mark.parametrize("five", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_negative_eigenvalues_are_found_below_a_negative_shift(five):
    """Against scipy.linalg.eigh of the dense H - c M, which has eigenvalues of both signs: the shift has to be
    moved below the spectrum. Four lowest eigenvalues to 1e-14 (measured: 1.4e-15), equal count of negative ones."""
    op = blocks.assemble(_five_regions() if five else _eq(), RES)
    full = blocks.dense(op)
    w = eigh(np.asarray(full.H), np.asarray(full.M), eigvals_only=True)
    shifted = op._replace(diag=op.diag - 0.5 * (w[-1] - w[0]) * op.M)  # H - c M: every eigenvalue moves down by c
    full = blocks.dense(shifted)
    w = eigh(np.asarray(full.H), np.asarray(full.M), eigvals_only=True)
    assert w[0] < 0 < w[-1]
    sp = blocks.lowest(shifted, k=4)
    np.testing.assert_allclose(sp.values, w[:4], rtol=1e-14, atol=0)
    assert sp.shift < w[0]
    assert blocks.count_below(shifted, 0.0) == int(np.sum(w < 0))


def test_degenerate_eigenvalues():
    """Sector n0 = Nfp / 2 with m in [-3, 3] and n = +-50: the harmonics (m, n) and (-m, -n) give every eigenvalue
    twice, to 4e-15 of the largest (measured: 4.5e-16). Against scipy.linalg.eigh of the dense matrices, for six
    modes and for five, which cut the third pair: eigenvalues to 2e-15 of the largest (measured: 2.0e-16), the count
    below four shifts equal, the modes real, M-orthonormal to 8e-15 (1.6e-15) and with H v = lambda M v to 1.3e-13
    of the largest entry of H: the iteration with five modes stops anywhere below its tolerance, from run to run
    between 1.1e-17 and 1.3e-14 (residual 2.4e-11 in the standard form)."""
    op = blocks.assemble(_eq(), mist2.Resolution(n0=50, m_range=(-3, 3), j_range=(-1, 0), grid=32))
    full = blocks.dense(op)
    H, M = np.asarray(full.H), np.asarray(full.M)
    w = eigh(H, M, eigvals_only=True)
    scale = np.abs(w).max()
    np.testing.assert_allclose(w[0:6:2], w[1:6:2], rtol=0, atol=4e-15 * scale)
    assert w[2] - w[1] > 0.03 and w[4] - w[3] > 0.03
    red = blocks.reduce(op)
    for shift in (0.0, float(w[1] + w[2]) / 2, float(w[0] - 1.0), float(w[-1] + 1.0)):
        assert blocks.count_below(red, shift) == int(np.sum(w < shift))
    for k in (6, 5):
        sp = blocks.lowest(red, k=k)
        V = sp.vectors
        assert V.dtype == float and V.shape == (len(w), k)
        np.testing.assert_allclose(sp.values, w[:k], rtol=0, atol=2e-15 * scale)
        np.testing.assert_allclose(V.T @ M @ V, np.eye(k), rtol=0, atol=8e-15)
        np.testing.assert_allclose(H @ V, (M @ V) * sp.values, rtol=0, atol=1.3e-13 * np.abs(H).max())


def test_residual_of_the_iteration_is_the_one_reported():
    """``lowest`` with the tolerance 1e-2 of the iteration: ``residual`` is |A y - lambda y| / |A y| of every mode
    in the standard form (y = C' v, M = C C'). Against that norm from the dense matrices: the fifth mode stops at
    3.2e-7; every residual is the reported one to 5e-15 (measured: 5.0e-16), and the first two are converged to
    rounding (2.1e-14)."""
    op = blocks.assemble(_eq(), RES)
    full = blocks.dense(op)
    C = np.linalg.cholesky(np.asarray(full.M))
    A = np.linalg.solve(C, np.linalg.solve(C, np.asarray(full.H)).T).T
    sp = blocks.lowest(op, k=5, tol=1e-2)
    Y = C.T @ sp.vectors
    residual = np.linalg.norm(A @ Y - Y * sp.values, axis=0) / np.linalg.norm(A @ Y, axis=0)
    assert sp.residual.max() > 3e-8 and sp.residual[:2].max() < 2e-13
    np.testing.assert_allclose(sp.residual, residual, rtol=0, atol=5e-15)


@pytest.mark.parametrize("free", [True, False])
def test_one_interface_and_fewer_modes_than_asked(free):
    """One interface (the plasma boundary under a vacuum region with the wall halfway, or an interface inside a
    fixed boundary) and three harmonics. The block operator of 1, 2 and 7 ranks against mist2.assemble to 1e-14
    (measured: 3.4e-16). ``lowest`` returns the modes there are, three for six asked, from the dense eigenproblem
    of the standard form: eigenvalues of scipy.linalg.eigh to 1e-14 of the largest (measured: 1.1e-16). A number
    of modes or of elements per call below one is refused."""
    radii, regions = (FREE_RADII[1:], FREE_REGIONS[::2]) if free else (FREE_RADII[:2], FREE_REGIONS[:2])
    eq = cyl.torus_equilibrium(radii, regions, R0, NFP, free=free)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(0, 0), grid=32)
    wall = 0.5 if free else None
    op, reference = compare(eq, res, wall, sizes=((1, None), (2, 1), (7, 1)))
    assert op.diag.shape == (1, 3, 3) and op.upper.shape == (0, 3, 3)
    w = eigh(np.asarray(reference.H), np.asarray(reference.M), eigvals_only=True)
    assert blocks.count_below(op, float(w[1] + w[2]) / 2) == 2
    for k in (1, 3, 6):
        sp = blocks.lowest(op, k=k)
        assert sp.values.shape == sp.residual.shape == (min(k, 3),) and sp.vectors.shape == (3, min(k, 3))
        np.testing.assert_allclose(sp.values, w[:k], rtol=0, atol=1e-14 * np.abs(w).max())
        np.testing.assert_allclose(sp.residual, 0, rtol=0, atol=5e-15)  # 5.6e-16
    with pytest.raises(ValueError, match="positive number of modes"):
        blocks.lowest(op, k=0)
    with pytest.raises(ValueError, match="positive number of elements"):
        blocks.assemble(eq, res, wall=wall, batch=0)


def test_fold_of_a_region_of_the_other_orientation():
    """Tokamak with interfaces 2 and 3 exchanged: region 2 has the other orientation than the axis region and its
    Jacobian keeps one sign. The fold indicator of the block route from 1 and 3 ranks is that of mist2.assemble,
    negative in region 2 alone (measured: equal), and H is the same finite matrix (measured: 4e-15)."""
    eq, res = ref.load("tokamak")[0], ref.resolution("tokamak")
    rz = np.array(eq.rz)
    rz[[2, 3]] = rz[[3, 2]]
    swapped = eq.replace(rz=jnp.asarray(rz))
    reference = mist2.assemble(swapped, res)
    fold = np.asarray(reference.fold)
    assert fold[2] < 0 and np.all(np.delete(fold, 2) > 0), fold
    for size in (1, 3):
        op = Ranks(size).run(lambda comm: blocks.assemble(swapped, res, comm=comm))
        np.testing.assert_allclose(op.fold, fold, rtol=10 * EPS)
        same(blocks.dense(op).H, reference.H, 2e-15)  # 2.4e-16


def test_block_modes_agree_with_the_resistive_wall_and_the_field_solve():
    """Free-boundary cylinder with the wall at s = 0.6 of the vacuum region. The five lowest eigenvalues of the
    block route equal ``resistive_wall(...).ideal_wall`` to 2e-14 of the largest (measured: 2.6e-15) and, with the
    conductor at s = 1, ``no_wall`` to 1e-11 (1.2e-12; there the vacuum is on the elements of [0, 0.6] and
    [0.6, 1]); the wall moves the lowest one by 4.5e-3. The field of the lowest block mode (``mist2.mode_fields``)
    equals that of the lowest mode of scipy.linalg.eigh on the dense matrices to 4e-14 of the largest value of
    every component in every region (4.3e-15)."""
    eq, res = _eq(), replace(RES, wall=0.6)
    rw = mist2.resistive_wall(eq, res, 1.0)
    op = blocks.assemble(eq, res)
    near, far = blocks.lowest(op, k=5), blocks.lowest(blocks.assemble(eq, res, wall=1.0), k=5)
    scale = np.abs(near.values).max()
    np.testing.assert_allclose(near.values, rw.ideal_wall[:5], rtol=0, atol=2e-14 * scale)
    np.testing.assert_allclose(far.values, rw.no_wall[:5], rtol=0, atol=1e-11 * scale)
    assert abs(far.values[0] - near.values[0]) > 1e-3 * scale
    reference = mist2.assemble(eq, res)
    w, V = eigh(np.asarray(reference.H), np.asarray(reference.M))
    assert w[1] - w[0] > 1e-3 * scale  # a simple eigenvalue: the mode is defined up to its sign
    v = near.vectors[:, 0]
    dense = V[:, 0] * np.sign(V[:, 0] @ blocks.apply(op, v, "M"))
    for f, g in zip(mist2.mode_fields(eq, res, v), mist2.mode_fields(eq, res, dense), strict=True):
        for x, y in zip(f[2:], g[2:]):
            assert np.abs(x - y).max() < 4e-14 * np.abs(y).max()


def three_ranks(code):
    """``code`` in three ranks of mpirun on the CPU, in a clean MPI environment: the test may itself run inside an
    MPI process."""
    pytest.importorskip("mpi4py")
    if shutil.which("mpirun") is None:
        pytest.skip("mpirun not found")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_", "ORTE_", "OPAL_"))}
    env.update(JAX_PLATFORMS="cpu", MIST_CACHE="0", PYTHONPATH=str(ROOT))
    return subprocess.run(["mpirun", "-np", "3", "--oversubscribe", "--bind-to", "none", sys.executable, "-c", code],
                          env=env, cwd=ROOT, capture_output=True, text=True, timeout=900)


@pytest.mark.mpi
@pytest.mark.slow
def test_three_mpi_ranks_give_the_same_operator(tmp_path):
    """Against mist2.assemble in the process of rank 0 (CPU): three ranks of mpirun share the seven elements of a
    free-boundary cylinder with the wall inside the vacuum region; H to 3e-15 (measured: 3.2e-16), the fold
    indicator to rounding (measured: equal)."""
    code = (
        "import numpy as np, mist2\n"
        "from mpi4py import MPI\n"
        "from mist2 import blocks\n"
        "from tests.test_blocks import _eq\n"
        f"from {__name__} import resolution\n"
        "eq, res = _eq(), resolution('disc')\n"
        "op = blocks.assemble(eq, res, wall=0.6, comm=MPI.COMM_WORLD)\n"
        "assert (op is None) == (MPI.COMM_WORLD.Get_rank() != 0)\n"
        "if op is not None:\n"
        "    ref = mist2.assemble(eq, res, wall=0.6)\n"
        "    err = np.abs(np.asarray(blocks.dense(op).H) - np.asarray(ref.H)).max() / np.abs(np.asarray(ref.H)).max()\n"
        "    fold = np.abs(op.fold / np.asarray(ref.fold) - 1).max()\n"
        "    out = ' '.join(map(repr, (float(err), float(fold), MPI.COMM_WORLD.Get_size())))\n"
        f"    open(r'{tmp_path / 'err'}', 'w').write(out)\n"
    )
    run = three_ranks(code)
    assert run.returncode == 0, run.stderr[-2000:]
    err, fold, size = (tmp_path / "err").read_text().split()
    print(f"three ranks: H {err}, fold {fold}")
    assert int(size) == 3 and float(err) < 3e-15 and float(fold) < 10 * EPS


@pytest.mark.mpi
@pytest.mark.slow
def test_an_error_on_one_rank_ends_the_run(tmp_path):
    """Three ranks of mpirun, of which rank 1 is given a polynomial order that ``check`` refuses: it prints the
    error and aborts the communicator, so that mpirun returns a nonzero code while rank 0 waits for its blocks,
    and no rank returns an operator."""
    code = (
        "import mist2\n"
        "from dataclasses import replace\n"
        "from mpi4py import MPI\n"
        "from mist2 import blocks\n"
        "from tests.test_blocks import _eq\n"
        f"from {__name__} import resolution\n"
        "res = replace(resolution('disc'), order=6 - 6 * (MPI.COMM_WORLD.Get_rank() == 1))\n"
        "blocks.assemble(_eq(), res, wall=0.6, comm=MPI.COMM_WORLD)\n"
        f"open(r'{tmp_path}' + '/returned_%d' % MPI.COMM_WORLD.Get_rank(), 'w').close()\n"
    )
    run = three_ranks(code)
    assert run.returncode != 0 and not list(tmp_path.iterdir())
    assert "ValueError: annular elements need order >= 1" in run.stderr, run.stderr[-2000:]
