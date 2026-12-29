"""Block form of the spectral-element Hessian with the kinetic matrix (mist2.blocks, mass_norm = "kinetic"): the
assembly shared among ranks equals the dense one (mist2.assemble) in H and in the blocks of M on and off the
diagonal, the eigenvalue routines of the pencil equal the dense generalized eigenvalue problem, and the area matrix is
left as it was."""
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

import mist.blocks
import mist2
from mist2 import blocks, cli
from tests import cylinder as cyl
from tests import mist2_reference as ref
from tests.test_blocks import Ranks, _eq, _five_regions
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0
from tests.test_mist2_blocks import EPS, RADIAL, SIZES, by_blocks, same, three_ranks

RES = mist2.Resolution(n0=50, m_range=(1, 5), j_range=(-1, 1), grid=32, mass_norm="kinetic")
AREA = replace(RES, mass_norm="area")
H_FIELDS = ("diag", "upper", "lower", "curv", "mn", "fold", "defect")  # a block operator without M


def resolution(radial="default"):
    return replace(RES, **RADIAL[radial])


def interface_blocks(M, N):
    """Blocks (N, N, L, L) [a, b] of a dense matrix (N L, N L)."""
    L = M.shape[0] // N
    return np.asarray(M).reshape(N, L, N, L).transpose(0, 2, 1, 3)


def compare(eq, res, wall, sizes=SIZES, tol=1e-14, curv=None):
    """Kinetic blocks from every (ranks, batch) of ``sizes`` against mist2.assemble (H and H_bend to ``tol``, M and
    its blocks to five times that, H_curv to ``curv``), and their H against the block operator of the area matrix
    from the same ranks; returns the last block operator and the dense operator."""
    reference = mist2.assemble(eq, res, wall=wall)
    N = eq.regions - 1
    Mb, a = interface_blocks(reference.M, N), np.arange(N)
    scale = np.abs(Mb).max()
    for size, batch in sizes:
        op = Ranks(size).run(lambda comm: blocks.assemble(eq, res, wall=wall, comm=comm, batch=batch))
        full = blocks.dense(op)
        for x, y, t in zip(full[:4], reference[:4], (tol, 5 * tol, tol, curv or tol)):  # H, M, H_bend, H_curv
            same(x, y, t)
        np.testing.assert_allclose(op.M, Mb[a, a], rtol=0, atol=5 * tol * scale)
        np.testing.assert_allclose(op.M_upper, Mb[a[:-1], a[1:]], rtol=0, atol=5 * tol * scale)
        np.testing.assert_allclose(op.fold, np.asarray(reference.fold), rtol=10 * EPS)
        assert np.all(op.fold > 0) and op.M.dtype == op.M_upper.dtype == float and op.M_upper.shape == op.upper.shape
        np.testing.assert_array_equal(op.M, op.M.transpose(0, 2, 1))  # symmetric without rounding
        area = Ranks(size).run(lambda comm: blocks.assemble(eq, replace(res, mass_norm="area"), wall=wall, comm=comm,
                                                            batch=batch))
        assert area.M_upper is None
        for name in H_FIELDS:  # the same compiled programs on the same numbers
            np.testing.assert_array_equal(getattr(op, name), getattr(area, name))
    np.testing.assert_array_equal(op.mn, reference.mn)
    return op, reference


@pytest.mark.parametrize("free, wall, five, radial, blockwise", [
    (True, 1.0, False, "default", False), (False, None, False, "cut", False), (True, 0.6, False, "disc", True),
    (True, 0.6, False, "default", "axis"),
    pytest.param(True, 0.6, False, "disc", False, marks=pytest.mark.slow),
    pytest.param(True, 0.8, True, "default", False, marks=pytest.mark.slow),
    pytest.param(True, 0.6, False, "cut", False, marks=pytest.mark.slow),
    pytest.param(False, None, False, "disc", False, marks=pytest.mark.slow),
    pytest.param(True, 0.8, True, "order8", False, marks=pytest.mark.slow),
    pytest.param(True, 1.0, False, "default", True, marks=pytest.mark.slow),
    pytest.param(False, None, False, "cut", True, marks=pytest.mark.slow),
    pytest.param(True, 0.8, True, "order8", True, marks=pytest.mark.slow),
])
def test_block_assembly_equals_the_dense_one(monkeypatch, free, wall, five, radial, blockwise):
    """Against mist2.assemble with the kinetic matrix on the torus cylinder (free boundary, where the vacuum region
    has no inertia, and fixed boundary, where the outer plasma region has mu = 0 and one Schur complement; wall
    inside the vacuum region; three and five regions), for 1 to 40 ranks run one after the other, the elements
    condensed by one LU, by blocks, or the Zernike element by blocks and the annular elements by one LU ("axis"):
    H, H_bend and H_curv to 1e-14 of their largest entry (measured on three nodes: at most 1.3e-15 for H), M and
    its blocks on and off the diagonal to 5e-14 (2.8e-15), the fold indicator to rounding (measured: equal). Every
    field of the block operator but M equals that of the area matrix from the same ranks without rounding. The
    cases by blocks that are not marked slow take 1 and 3 ranks, one element per call."""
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
    same(blocks.apply(op, v[:, 0], "M"), np.asarray(reference.M) @ v[:, 0])  # one vector


@pytest.mark.slow
@pytest.mark.parametrize("blockwise", [False, True])
@pytest.mark.parametrize("name, setting, mirror", [
    ("tokamak", "accurate", False), ("ncsx_p1.00", "default", False), ("ncsx_p1.00", "default", True),
    ("w7x_vacuum", "default", False)])
def test_block_assembly_equals_the_dense_one_on_stored_equilibria(monkeypatch, name, setting, mirror, blockwise):
    """Against mist2.assemble with the kinetic matrix on a free-boundary tokamak (nine regions, wall halfway), on
    NCSX at finite pressure (six regions, mu != 0), on its mirror image (sJ = -1 in every region) and on W7-X in
    vacuum (free boundary, mu = 0 in the two plasma regions: one Schur complement each), 1 and 4 ranks, the elements
    condensed by one LU or by blocks: H and H_bend to 2e-13 of their largest entry (measured: at most 8.0e-16), M
    to 1e-12 (1.4e-15), and H_curv, the difference of the two sides of an interface, to 5e-12 (1.3e-13 on the
    tokamak, 7.0e-13 on W7-X, where it nearly cancels). The five lowest eigenvalues of the block route are those of
    the dense matrices to 1e-14 of the largest (measured: 5.3e-16), and the count of the negative ones is equal (2 on
    the tokamak, 0 elsewhere)."""
    if blockwise:
        by_blocks(monkeypatch)
    eq = ref.load(name)[0]
    if mirror:
        eq = ref.mirror_image(eq)
    wall = (0.5 if name == "tokamak" else 1.0) if eq.free else None
    op, reference = compare(eq, ref.resolution(name, setting, mass_norm="kinetic"), wall, sizes=((1, None), (4, 1)),
                            tol=2e-13, curv=5e-12)
    w = eigh(np.asarray(reference.H), np.asarray(reference.M), eigvals_only=True)
    np.testing.assert_allclose(blocks.lowest(op, k=5).values, w[:5], rtol=0, atol=1e-14 * np.abs(w).max())
    assert blocks.count_below(op, 0.0) == int(np.sum(w < 0)) == 2 * (name == "tokamak")


@pytest.mark.parametrize("free", [True, False])
def test_second_schur_complement_only_where_it_differs(monkeypatch, capsys, free):
    """Identity (the calls of the compiled programs and their mu) on the torus cylinder with mu = 0.8, -0.6, 0: a
    plasma region with mu != 0 takes every call twice, at mu and at 0. The third region takes one: as the vacuum
    region of the free-boundary equilibrium it has no inertia, and as a plasma region inside a fixed boundary its
    Schur complement is the one at mu = 0. With the area matrix every call is made once. ``progress`` prints one
    line per call and the times of rank 0."""
    calls = []

    def recorded(name, fn):
        def call(*args):
            calls.append((name, float(args[-2])))
            return fn(*args)
        return call

    for name in ("_disc", "_annular"):
        monkeypatch.setattr(blocks, name, recorded(name, getattr(blocks, name)))
    eq = _eq(free)
    blocks.assemble(eq, RES, progress=True)
    assert calls == [("_disc", 0.8), ("_disc", 0.0), ("_annular", -0.6), ("_annular", 0.0), ("_annular", 0.0)]
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ")[0] for line in lines[:-1]] == [
        "rank 0: region 0 axis element", "rank 0: region 0 axis element, mu = 0", "rank 0: region 1 elements 0-2 of 2",
        "rank 0: region 1 elements 0-2 of 2, mu = 0", "rank 0: region 2 elements 0-2 of 2"]
    assert lines[-1].startswith("rank 0: own share")
    calls.clear()
    blocks.assemble(eq, AREA)
    assert calls == [("_disc", 0.8), ("_annular", -0.6), ("_annular", 0.0)]


def test_mode_number_and_wall_given_as_numbers():
    """Against mist2.assemble with the same n0 and wall given as numbers: H and M to 1e-14 (measured: 6.2e-16 and
    9.0e-16)."""
    eq = _eq()
    full = blocks.dense(blocks.assemble(eq, RES, n0=53.0, wall=0.7))
    reference = mist2.assemble(eq, RES, n0=53.0, wall=0.7)
    same(full.H, reference.H), same(full.M, reference.M)
    np.testing.assert_array_equal(full.mn, np.asarray(reference.mn))


@pytest.mark.parametrize("five", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_count_and_lowest_modes_equal_the_dense_eigenvalue_problem(five):
    """Against the generalized eigenproblem of the dense H on the kinetic M (scipy.linalg.eigh): the count below
    four shifts is equal; the five lowest eigenvalues agree to 5e-13 (measured: 4.3e-14); the modes are real,
    M-orthonormal to 1e-13 (measured: 1.3e-15) and satisfy H v = lambda M v to 5e-12 of the largest entry of H
    (three regions: 5.5e-15; five: 1.2e-13); the residual of the iteration is below 5e-9 (three regions: 3.4e-12;
    five: 2.6e-10 for the fifth mode, 2.6e-15 for the first two). ``reduce`` refuses the operator."""
    eq = _five_regions() if five else _eq()
    for wall in (1.0, 0.5):
        reference = mist2.assemble(eq, RES, wall=wall)
        H, M = np.asarray(reference.H), np.asarray(reference.M)
        w = eigh(H, M, eigvals_only=True)
        op = blocks.assemble(eq, RES, wall=wall)
        for shift in (0.0, float((w[len(w) // 2] + w[len(w) // 2 + 1]) / 2), float(w[0] - 1.0), float(w[-1] + 1.0)):
            assert blocks.count_below(op, shift) == int(np.sum(w < shift))
        sp = blocks.lowest(op, k=5)
        np.testing.assert_allclose(sp.values, w[:5], rtol=5e-13, atol=0)
        np.testing.assert_allclose(sp.residual, 0, rtol=0, atol=5e-9)
        assert sp.shift <= w[0]
        V = sp.vectors
        assert V.dtype == float and V.shape == (len(w), 5)
        np.testing.assert_allclose(V.T @ blocks.apply(op, V, "M"), np.eye(5), rtol=0, atol=1e-13)
        np.testing.assert_allclose(H @ V, (M @ V) * sp.values, rtol=0, atol=5e-12 * np.abs(H).max())
    with pytest.raises(ValueError, match="no standard form block by block"):
        blocks.reduce(op)


@pytest.mark.parametrize("five", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_negative_eigenvalues_are_found_below_a_negative_shift(five):
    """Against scipy.linalg.eigh of the dense H - c M on the kinetic M, which has eigenvalues of both signs: the
    shift has to be moved below the spectrum. Four lowest eigenvalues to 1e-13 (measured: 1.6e-15), equal count of
    negative ones (28 of 30; five regions: 56 of 60)."""
    op = blocks.assemble(_five_regions() if five else _eq(), RES)
    full = blocks.dense(op)
    w = eigh(np.asarray(full.H), np.asarray(full.M), eigvals_only=True)
    c = 0.5 * (w[-1] - w[0])
    upper = op.upper - c * op.M_upper
    shifted = op._replace(diag=op.diag - c * op.M, upper=upper, lower=upper.transpose(0, 2, 1))  # H - c M
    full = blocks.dense(shifted)
    w = eigh(np.asarray(full.H), np.asarray(full.M), eigvals_only=True)
    assert w[0] < 0 < w[-1]
    sp = blocks.lowest(shifted, k=4)
    np.testing.assert_allclose(sp.values, w[:4], rtol=1e-13, atol=0)
    assert sp.shift < w[0]
    assert blocks.count_below(shifted, 0.0) == int(np.sum(w < 0))


def test_degenerate_eigenvalues():
    """Sector n0 = Nfp / 2 with m in [-3, 3] and n = +-50: the harmonics (m, n) and (-m, -n) give every eigenvalue
    twice, also on the kinetic matrix, to 4e-15 of the largest (measured: 2.0e-16). Against scipy.linalg.eigh of the
    dense matrices, for six modes and for five, which cut the third pair: eigenvalues to 1e-14 of the largest
    (measured: 1.5e-16), the count below four shifts equal, the modes real, M-orthonormal to 1e-13 (1.2e-15) and
    with H v = lambda M v to 1e-11 of the largest entry of H: the iteration with five modes stops anywhere below
    its tolerance (measured: 1.0e-14, residual 1.5e-11 in the standard form; with six modes 5.2e-18)."""
    op = blocks.assemble(_eq(), mist2.Resolution(n0=50, m_range=(-3, 3), j_range=(-1, 0), grid=32,
                                                 mass_norm="kinetic"))
    full = blocks.dense(op)
    H, M = np.asarray(full.H), np.asarray(full.M)
    w = eigh(H, M, eigvals_only=True)
    scale = np.abs(w).max()
    np.testing.assert_allclose(w[0:6:2], w[1:6:2], rtol=0, atol=4e-15 * scale)
    assert w[2] - w[1] > 0.03 and w[4] - w[3] > 0.03
    for shift in (0.0, float(w[1] + w[2]) / 2, float(w[0] - 1.0), float(w[-1] + 1.0)):
        assert blocks.count_below(op, shift) == int(np.sum(w < shift))
    for k in (6, 5):
        sp = blocks.lowest(op, k=k)
        V = sp.vectors
        assert V.dtype == float and V.shape == (len(w), k)
        np.testing.assert_allclose(sp.values, w[:k], rtol=0, atol=1e-14 * scale)
        np.testing.assert_allclose(V.T @ M @ V, np.eye(k), rtol=0, atol=1e-13)
        np.testing.assert_allclose(H @ V, (M @ V) * sp.values, rtol=0, atol=1e-11 * np.abs(H).max())


def test_residual_of_the_iteration_is_the_one_reported():
    """``lowest`` with the tolerance 1e-2 of the iteration and a Krylov space of 11 vectors: ``residual`` is
    |A y - lambda y| / |A y| of every mode in the standard form (y = C' v, M = C C'), with C the Cholesky factor of
    the whole kinetic matrix, which is block bidiagonal. Against that norm from the dense matrices
    (numpy.linalg.cholesky): the fifth mode stops at 4.3e-4; every residual is the reported one to 1e-13 (measured:
    8.0e-16), and the first is converged to rounding (3.1e-16). A matrix M that is not positive definite is
    refused."""
    op = blocks.assemble(_eq(), RES)
    full = blocks.dense(op)
    C = np.linalg.cholesky(np.asarray(full.M))
    A = np.linalg.solve(C, np.linalg.solve(C, np.asarray(full.H)).T).T
    sp = blocks.lowest(op, k=5, tol=1e-2, ncv=11)
    Y = C.T @ sp.vectors
    residual = np.linalg.norm(A @ Y - Y * sp.values, axis=0) / np.linalg.norm(A @ Y, axis=0)
    assert sp.residual.max() > 1e-5 and sp.residual[0] < 2e-13
    np.testing.assert_allclose(sp.residual, residual, rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="not positive definite"):
        blocks.lowest(op._replace(M=-op.M), k=5)


@pytest.mark.parametrize("free", [True, False])
def test_one_interface_and_fewer_modes_than_asked(free):
    """One interface (the plasma boundary under a vacuum region with the wall halfway, where the axis region alone
    has inertia, or an interface inside a fixed boundary) and three harmonics: M has no block off the diagonal. The
    block operator of 1, 2 and 7 ranks against mist2.assemble: H to 1e-14 and M to 5e-14 (measured: 5.0e-16 and
    2.3e-16).
    ``lowest`` returns the modes there are, three for six asked, from the dense eigenproblem of the pencil:
    eigenvalues of scipy.linalg.eigh to 1e-14 of the largest (measured: 6.2e-16), residual below 5e-15 (1.8e-16).
    A number of modes below one is refused."""
    radii, regions = (FREE_RADII[1:], FREE_REGIONS[::2]) if free else (FREE_RADII[:2], FREE_REGIONS[:2])
    eq = cyl.torus_equilibrium(radii, regions, R0, NFP, free=free)
    res = mist2.Resolution(n0=50, m_range=(2, 4), j_range=(0, 0), grid=32, mass_norm="kinetic")
    wall = 0.5 if free else None
    op, reference = compare(eq, res, wall, sizes=((1, None), (2, 1), (7, 1)))
    assert op.M.shape == (1, 3, 3) and op.M_upper.shape == (0, 3, 3)
    w = eigh(np.asarray(reference.H), np.asarray(reference.M), eigvals_only=True)
    assert blocks.count_below(op, float(w[1] + w[2]) / 2) == 2
    for k in (1, 3, 6):
        sp = blocks.lowest(op, k=k)
        assert sp.values.shape == sp.residual.shape == (min(k, 3),) and sp.vectors.shape == (3, min(k, 3))
        np.testing.assert_allclose(sp.values, w[:k], rtol=0, atol=1e-14 * np.abs(w).max())
        np.testing.assert_allclose(sp.residual, 0, rtol=0, atol=5e-15)
    with pytest.raises(ValueError, match="positive number of modes"):
        blocks.lowest(op, k=0)


def test_area_matrix_is_left_as_it_was():
    """The block operator of the area matrix has no blocks of M off the diagonal (``M_upper`` is None, the default
    of the field), and ``dense`` and ``apply`` give for it the matrices and the products of ``mist.blocks`` without
    rounding. The routines of the pencil, given the same operator with zero blocks of M off the diagonal, return
    the count of the standard form by blocks at four shifts and its five lowest eigenvalues to 1e-13 (measured:
    6.7e-16), with the same shift below the spectrum (to rounding) and modes that are those of the standard form
    up to their sign (|v' M v| = 1 for the two modes of an eigenvalue to 1e-12; measured: 6.7e-16)."""
    op = blocks.assemble(_eq(), AREA, wall=0.6)
    assert op.M_upper is None and blocks.BlockOperator(*op[:8]).M_upper is None
    full, old = blocks.dense(op), mist.blocks.dense(op)
    for a, b in zip(full[:4], old[:4]):  # H, M, H_bend, H_curv
        assert np.asarray(a).dtype == float and not np.asarray(b).imag.any()
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b).real)
    v = np.random.default_rng(0).standard_normal((full.H.shape[0], 2))
    for which in ("H", "M", "curv"):
        np.testing.assert_array_equal(blocks.apply(op, v, which), mist.blocks.apply(op, v, which))
    zero = op._replace(M_upper=np.zeros_like(op.upper))
    red = blocks.reduce(op)
    w = blocks.lowest(red, k=8).values
    for shift in (0.0, float(w[3] + w[4]) / 2, float(w[0] - 1.0), float(w[-1] + 1.0)):
        assert blocks.count_below(zero, shift) == blocks.count_below(red, shift) == blocks.count_below(op, shift)
    a, b = blocks.lowest(red, k=5), blocks.lowest(zero, k=5)
    np.testing.assert_allclose(b.values, a.values, rtol=1e-13, atol=0)
    np.testing.assert_allclose(b.shift, a.shift, rtol=1e-13, atol=0)
    assert np.diff(a.values).min() > 1e-3 * np.abs(a.values).max()  # simple eigenvalues
    overlap = np.sum(a.vectors * blocks.apply(op, b.vectors, "M"), axis=0)
    np.testing.assert_allclose(np.abs(overlap), 1, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_fold_of_a_region_of_the_other_orientation():
    """Tokamak with interfaces 2 and 3 exchanged: region 2 has the other orientation than the axis region. The
    fold indicator of the block route with the kinetic matrix is that of mist2.assemble, negative in region 2 alone
    (measured: equal), and H and M are the same finite matrices to 1e-14 (measured: 5.9e-16 and 2.7e-16)."""
    eq, res = ref.load("tokamak")[0], ref.resolution("tokamak", mass_norm="kinetic")
    rz = np.array(eq.rz)
    rz[[2, 3]] = rz[[3, 2]]
    swapped = eq.replace(rz=jnp.asarray(rz))
    reference = mist2.assemble(swapped, res)
    fold = np.asarray(reference.fold)
    assert fold[2] < 0 and np.all(np.delete(fold, 2) > 0), fold
    for size in (1, 3):
        op = Ranks(size).run(lambda comm: blocks.assemble(swapped, res, comm=comm))
        np.testing.assert_allclose(op.fold, fold, rtol=10 * EPS)
        full = blocks.dense(op)
        same(full.H, reference.H), same(full.M, reference.M)


@pytest.mark.slow
def test_block_modes_agree_with_the_resistive_wall_and_the_field_solve():
    """Free-boundary cylinder with the wall at s = 0.6 of the vacuum region, kinetic matrix. The five lowest
    eigenvalues of the block route equal ``resistive_wall(...).ideal_wall`` to 1e-13 of the largest (measured:
    6.5e-15) and, with the conductor at s = 1, ``no_wall`` to 1e-11 (6.5e-14; there the vacuum is on the elements
    of [0, 0.6] and [0.6, 1]); the wall moves the lowest one by 4.6e-3. The field of the lowest block mode
    (``mist2.mode_fields``) equals that of the lowest mode of scipy.linalg.eigh on the dense matrices to 1e-12 of
    the largest value of every component in every region (4.4e-14)."""
    eq, res = _eq(), replace(RES, wall=0.6)
    rw = mist2.resistive_wall(eq, res, 1.0)
    op = blocks.assemble(eq, res)
    near, far = blocks.lowest(op, k=5), blocks.lowest(blocks.assemble(eq, res, wall=1.0), k=5)
    scale = np.abs(near.values).max()
    np.testing.assert_allclose(near.values, rw.ideal_wall[:5], rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(far.values, rw.no_wall[:5], rtol=0, atol=1e-11 * scale)
    assert abs(far.values[0] - near.values[0]) > 1e-3 * scale
    reference = mist2.assemble(eq, res)
    w, V = eigh(np.asarray(reference.H), np.asarray(reference.M))
    assert w[1] - w[0] > 1e-3 * scale  # a simple eigenvalue: the mode is defined up to its sign
    v = near.vectors[:, 0]
    dense = V[:, 0] * np.sign(V[:, 0] @ blocks.apply(op, v, "M"))
    for f, g in zip(mist2.mode_fields(eq, res, v), mist2.mode_fields(eq, res, dense), strict=True):
        for x, y in zip(f[2:], g[2:]):
            assert np.abs(x - y).max() < 1e-12 * np.abs(y).max()


def test_command_line_block_branch_with_the_kinetic_matrix(tmp_path, capsys):
    """``mist2 spectrum --blocks --mass-norm kinetic`` on the free-boundary tokamak with nine harmonics and the
    wall at 0.7, against scipy.linalg.eigh of mist2.assemble with the kinetic matrix: the four lowest eigenvalues
    to 1e-13 of the largest (measured on two nodes: 2.6e-16, 1.3e-16), the number of negative ones equal (one), the
    three lowest of the next finer radial setting to 1e-13 of the largest (5.1e-17, 7.6e-16). The file has the keys
    of the block branch with the area matrix and ``mass_norm`` and ``tau_A`` (``mist2.alfven_time``); the modes are
    real and satisfy H v = lambda M v to 1e-13 of the largest entry of H (8.2e-17, 3.5e-17); v' M v of the lowest
    mode is 1 to 1e-12 (5.6e-16, 9.0e-15, with |v|^2 max|M| = 8.9e3), and the weights are v_a' (M v)_a over v' M v
    to 1e-13 (2.2e-16, 1.1e-16) and sum to 1. After the lines of the area matrix the command prints tau_A and, for
    every mode, lambda and gamma tau_A = sqrt(-lambda) tau_A (0 if stable). With the area matrix the file has
    neither key and no such line."""
    eq = ref.load("tokamak")[0]
    path = str(ref.ROOT / ref.CASES["tokamak"]["path"])
    window = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7"]
    res = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7, mass_norm="kinetic")
    reference = mist2.assemble(eq, res)
    H, M = np.asarray(reference.H), np.asarray(reference.M)
    w = eigh(H, M, eigvals_only=True)
    finer = eigh(*(np.asarray(x) for x in mist2.assemble(eq, res.finer())[:2]), eigvals_only=True)[:3]
    tau, out = mist2.alfven_time(eq), tmp_path / "blocks.npz"
    cli.main(["spectrum", path, str(out), *window, "--blocks", "--modes", "4", "--mass-norm", "kinetic",
              "--convergence", "3"])
    data = np.load(out)
    keys = {"mn", "ritz", "vectors", "residual", "negative", "skew", "raw_residual", "weights", "pressure", "fold",
            "defect", "ritz_finer", "ritz_change"}
    assert set(data.files) == keys | {"mass_norm", "tau_A"}
    assert str(data["mass_norm"]) == "kinetic"
    np.testing.assert_allclose(float(data["tau_A"]), tau, rtol=1e-14)
    np.testing.assert_allclose(data["ritz"], w[:4], rtol=0, atol=1e-13 * np.abs(w).max())
    np.testing.assert_allclose(data["ritz_finer"], finer, rtol=0, atol=1e-13 * np.abs(w).max())
    assert int(data["negative"]) == int(np.sum(w < 0)) == 1
    V = data["vectors"]
    assert V.dtype == float and V.shape == (72, 4)
    np.testing.assert_allclose(H @ V, (M @ V) * data["ritz"], rtol=0, atol=1e-13 * np.abs(H).max())
    v = V[:, 0]
    weights = (v * (M @ v)).reshape(eq.regions - 1, -1).sum(1)
    np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-12)  # v' M v of the mode
    np.testing.assert_allclose(data["weights"], weights / weights.sum(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(data["weights"].sum(), 1, rtol=0, atol=4 * EPS)
    lines = capsys.readouterr().out.splitlines()
    start = lines.index(f"kinetic matrix: tau_A={tau:.8g}")
    assert lines[0].startswith("interfaces=8 dimension=72 ") and lines[1].startswith("lowest 4: ")
    for i, line in enumerate(lines[start + 1 : start + 5]):
        growth = np.sqrt(max(-data["ritz"][i], 0.0)) * tau
        assert line == f"  lambda_{i}={data['ritz'][i]:.8g} gamma_tau_A={growth:.8g}"
    assert lines[start + 5].startswith("next finer radial setting: ")
    assert float(lines[start + 1].split("gamma_tau_A=")[1]) > 0  # the lowest mode is unstable
    cli.main(["spectrum", path, str(out), *window, "--blocks", "--modes", "4", "--convergence", "3"])
    assert set(np.load(out).files) == keys and "kinetic matrix" not in capsys.readouterr().out


@pytest.mark.mpi
@pytest.mark.slow
def test_three_mpi_ranks_give_the_same_operator(tmp_path):
    """Against mist2.assemble with the kinetic matrix in the process of rank 0 (CPU): three ranks of mpirun share
    the seven elements of a free-boundary cylinder with the wall inside the vacuum region; H and M to 1e-14
    (measured: 3.2e-16 and 6.8e-16), the blocks of M on and off the diagonal as well (6.8e-16 and 1.1e-16), the fold
    indicator to rounding (measured: equal)."""
    code = (
        "import numpy as np, mist2\n"
        "from mpi4py import MPI\n"
        "from mist2 import blocks\n"
        "from tests.test_blocks import _eq\n"
        f"from {__name__} import interface_blocks, resolution\n"
        "eq, res = _eq(), resolution('disc')\n"
        "op = blocks.assemble(eq, res, wall=0.6, comm=MPI.COMM_WORLD)\n"
        "assert (op is None) == (MPI.COMM_WORLD.Get_rank() != 0)\n"
        "if op is not None:\n"
        "    ref, full = mist2.assemble(eq, res, wall=0.6), blocks.dense(op)\n"
        "    Mb = interface_blocks(ref.M, 2)\n"
        "    rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(Mb).max())\n"
        "    err = [float(np.abs(np.asarray(full.H) - np.asarray(ref.H)).max() / np.abs(np.asarray(ref.H)).max()),\n"
        "           rel(full.M, ref.M), rel(op.M, Mb[[0, 1], [0, 1]]), rel(op.M_upper, Mb[[0], [1]]),\n"
        "           float(np.abs(op.fold / np.asarray(ref.fold) - 1).max()), MPI.COMM_WORLD.Get_size()]\n"
        f"    open(r'{tmp_path / 'err'}', 'w').write(' '.join(map(repr, err)))\n"
    )
    run = three_ranks(code)
    assert run.returncode == 0, run.stderr[-2000:]
    *err, fold, size = (tmp_path / "err").read_text().split()
    print(f"three ranks: H, M, diagonal and upper blocks of M {' '.join(err)}, fold {fold}")
    assert int(size) == 3 and max(map(float, err)) < 1e-14 and float(fold) < 10 * EPS
