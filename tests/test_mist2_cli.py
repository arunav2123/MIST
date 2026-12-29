"""Command line of mist2 (mist2.cli): the options, and the commands spectrum (dense and by blocks, with the test of
the radial setting), grad and rwm on a free-boundary tokamak with nine harmonics."""
import sys
import types
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import eigh

import mist.cli
import mist2
from mist2 import cli
from mist2.wall import resistive_wall
from tests import mist2_reference as ref
from tests.conftest import BENCH

WINDOW = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7"]
RES = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7)
MIST_KEYS = {"H", "M", "H_bend", "H_curv", "mn", "ritz", "vectors", "skew", "raw_residual", "weights", "pressure"}
BLOCK_KEYS = {"mn", "ritz", "vectors", "residual", "negative", "skew", "raw_residual", "weights", "pressure",
              "fold", "defect"}  # those of ``mist spectrum --blocks``, and the symmetry defect
EPS = np.finfo(float).eps


@pytest.fixture(scope="module")
def tokamak():
    """(path, equilibrium, mist2.assemble, eigenvalues and modes by scipy.linalg.eigh) of the window above."""
    eq = ref.load("tokamak")[0]
    op = mist2.assemble(eq, RES)
    return str(ref.ROOT / ref.CASES["tokamak"]["path"]), eq, op, eigh(np.asarray(op.H), np.asarray(op.M))


def fields(line):
    """The key=value fields of a printed line."""
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def test_options_give_the_resolution():
    """Identity: without options the resolution is mist2.Resolution(); every option sets its field, in each of
    the three commands."""
    parse = lambda *args: cli._resolution(cli._parser().parse_args([*args]))
    assert parse("grad", "eq.h5", "out.npz") == mist2.Resolution()
    assert parse("grad", "eq.h5", "out.npz").axis_order is None  # the order of the window
    options = ["--m0", "4", "--n0", "2", "--band", "1", "--grid", "40", "--wall", "0.8", "--order", "8",
               "--elements", "3", "--quad", "9", "--axis", "cut", "--axis-order", "5", "--axis-quad", "20",
               "--axis-radius", "0.05", "--axis-elements", "4", "--region-batch", "2"]
    expected = mist2.Resolution(m0=4, n0=2, band=1, grid=40, wall=0.8, order=8, elements=3, quad=9, axis="cut",
                                axis_order=5, axis_quad=20, axis_radius=0.05, axis_elements=4, region_batch=2)
    for command in (["spectrum", "eq.h5", "out.npz"], ["rwm", "eq.h5"], ["grad", "eq.h5", "out.npz"]):
        assert parse(*command, *options) == expected
    res = parse("spectrum", "eq.h5", "out.npz", "--m-range", "-2", "5", "--j-range", "-1", "1")
    assert res.m_range == (-2, 5) and res.j_range == (-1, 1)
    np.testing.assert_array_equal(res.labels(3), mist2.Resolution(m_range=(-2, 5), j_range=(-1, 1)).labels(3))


def test_options_that_are_refused(tokamak, tmp_path, capsys):
    """A number of modes, of eigenvalues of the test of the radial setting or of printed rates below one is an
    error of the options; an empty window and an eigenvalue index outside the spectrum are refused with a message
    that names them, before anything is assembled."""
    path, out = tokamak[0], str(tmp_path / "out.npz")
    for options in (["spectrum", path, out, "--blocks", "--modes", "0"], ["spectrum", path, out, "--modes", "-1"],
                    ["spectrum", path, out, "--convergence", "0"], ["rwm", path, "--show", "0"]):
        with pytest.raises(SystemExit):
            cli.main([*options, *WINDOW])
        assert "is not a positive integer" in capsys.readouterr().err
    for command in (["spectrum", path, out], ["spectrum", path, out, "--blocks"], ["rwm", path], ["grad", path, out]):
        with pytest.raises(ValueError, match="empty window"):
            cli.main([*command, *WINDOW[:2], "--m-range", "4", "-4", *WINDOW[5:]])
    for index in ("72", "-73"):
        with pytest.raises(ValueError, match="outside the spectrum of 72 eigenvalues"):
            cli.main(["grad", path, out, *WINDOW, "--index", index])


def test_mpi_is_initialised_only_under_a_launcher(monkeypatch):
    """Identity: without a variable of an MPI launcher in the environment the block branch runs in the process and
    mpi4py is not imported (a process started on its own inside a batch allocation aborts in MPI_Init); under a
    launcher it takes the communicator of the run if that has more than one rank."""
    class Untouched(types.ModuleType):
        def __getattr__(self, name):
            raise AssertionError("mpi4py imported without an MPI launcher")

    for name in cli._MPI_LAUNCHER:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(sys.modules, "mpi4py", Untouched("mpi4py"))
    assert cli._communicator() is None
    for size, expected in ((3, True), (1, False)):
        world = types.SimpleNamespace(Get_size=lambda size=size: size)
        fake = types.ModuleType("mpi4py")
        fake.MPI = types.SimpleNamespace(COMM_WORLD=world)
        monkeypatch.setitem(sys.modules, "mpi4py", fake)
        for name in cli._MPI_LAUNCHER:
            monkeypatch.setenv(name, "0")
            assert (cli._communicator() is world) == expected
            monkeypatch.delenv(name)
            assert cli._communicator() is None


def test_spectrum_writes_the_file_of_mist_spectrum(tokamak, tmp_path, capsys):
    """Against mist2.assemble (the matrices, equal) and scipy.linalg.eigh of its H on M: eigenvalues to 1e-14 of
    the largest (measured: 1.6e-15); the modes are M-orthonormal to 1e-14 (2.0e-15) and satisfy H v = lambda M v
    to 4e-15 of the largest entry of H (6.3e-16). The file has the keys of ``mist spectrum`` and the printed lines
    its fields; bending + curvature is the eigenvalue to the six digits printed (1e-5 of the larger; measured:
    3.1e-6)."""
    path, eq, op, (w, _) = tokamak
    out = tmp_path / "spectrum.npz"
    cli.main(["spectrum", path, str(out), *WINDOW])
    data = np.load(out)
    assert MIST_KEYS <= set(data.files)
    H, M = np.asarray(op.H), np.asarray(op.M)
    for key, a in (("H", H), ("M", M), ("H_bend", op.H_bend), ("H_curv", op.H_curv), ("mn", op.mn), ("fold", op.fold),
                   ("pressure", eq.pressure)):
        np.testing.assert_array_equal(data[key], np.asarray(a))
    np.testing.assert_allclose(data["ritz"], w, rtol=0, atol=1e-14 * np.abs(w).max())
    V = data["vectors"]
    np.testing.assert_allclose(V.T @ M @ V, np.eye(len(w)), rtol=0, atol=1e-14)
    np.testing.assert_allclose(H @ V, (M @ V) * data["ritz"], rtol=0, atol=4e-15 * np.abs(H).max())
    weights = (V[:, 0] * (M @ V[:, 0])).reshape(eq.regions - 1, -1).sum(1)
    np.testing.assert_allclose(data["weights"], weights, rtol=0, atol=4e-15)  # 1.1e-15
    assert data["skew"] == 0 and data["raw_residual"] < 5e-9 and data["defect"] < 5e-15  # 9.2e-10 and 9.4e-16
    first, second, *_ = capsys.readouterr().out.splitlines()  # the weights may continue on a third line
    assert list(fields(first)) == ["interfaces", "dimension", "force", "minimum_Ritz", "skew", "raw_mode_residual"]
    assert fields(first)["interfaces"] == "8" and fields(first)["dimension"] == "72"
    assert fields(first)["minimum_Ritz"] == f"{w[0]:.8g}"
    assert second.startswith("lowest mode: bending=")
    bending, curvature = float(fields(second)["bending"]), float(fields(second)["curvature"])
    np.testing.assert_allclose(bending + curvature, w[0], rtol=0, atol=1e-5 * max(abs(bending), abs(curvature)))


def test_block_branch_on_one_rank(tokamak, tmp_path, capsys):
    """Against scipy.linalg.eigh of mist2.assemble: the four lowest eigenvalues to 1e-15 of the largest
    (measured: 1.2e-16), the number of negative ones equal, the fold indicator to rounding. The file has the keys of
    ``mist spectrum --blocks``; the modes are real and satisfy H v = lambda M v to 1e-16 of the largest
    entry of H (1.4e-17)."""
    path, eq, op, (w, _) = tokamak
    out = tmp_path / "blocks.npz"
    cli.main(["spectrum", path, str(out), *WINDOW, "--blocks", "--modes", "4", "--progress"])
    data = np.load(out)
    assert set(data.files) == BLOCK_KEYS
    np.testing.assert_allclose(data["ritz"], w[:4], rtol=0, atol=1e-15 * np.abs(w).max())
    assert int(data["negative"]) == int(np.sum(w < 0)) and data["skew"] == 0
    V, H, M = data["vectors"], np.asarray(op.H), np.asarray(op.M)
    assert V.dtype == float and V.shape == (72, 4)
    np.testing.assert_allclose(H @ V, (M @ V) * data["ritz"], rtol=0, atol=1e-16 * np.abs(H).max())
    np.testing.assert_allclose(data["fold"], np.asarray(op.fold), rtol=10 * EPS)
    np.testing.assert_allclose(data["defect"], float(op.defect), rtol=0, atol=2e-16)  # 1.7e-17
    v = V[:, 0]
    weights = (v * (M @ v)).reshape(eq.regions - 1, -1).sum(1)
    assert weights[0] > 0.99 and np.sort(weights)[-2] > 1e-4  # the lowest mode sits on two interfaces
    np.testing.assert_allclose(data["weights"], weights, rtol=0, atol=2e-15)  # 2.2e-16
    raw = np.linalg.norm(H @ v - data["ritz"][0] * (M @ v)) / np.linalg.norm(H @ v)
    assert 0 < data["raw_residual"] < 2e-10 and raw < 2e-10  # 1.8e-11 and 3.6e-11
    np.testing.assert_array_equal(data["mn"], op.mn)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("rank 0: region 0 axis element")
    last = next(i for i, line in enumerate(lines) if line.startswith("rank 0: own share"))  # end of the progress lines
    summary = fields(lines[last + 1])
    assert list(summary) == ["interfaces", "dimension", "force", "ranks", "assembly", "unstable_modes", "minimum_Ritz",
                             "skew", "raw_mode_residual"]
    assert summary["ranks"] == "1" and summary["unstable_modes"] == str(int(np.sum(w < 0)))
    assert summary["raw_mode_residual"] == f"{float(data['raw_residual']):.3g}"
    assert lines[last + 2].startswith("lowest 4: ")
    # more modes than the window has: all of them, by the dense eigenproblem of the standard form
    cli.main(["spectrum", path, str(out), *WINDOW, "--blocks", "--modes", "1000"])
    data = np.load(out)
    assert data["vectors"].shape == (72, 72)
    np.testing.assert_allclose(data["ritz"], w, rtol=0, atol=2e-14 * np.abs(w).max())  # 2.5e-15


def test_folded_coordinates_are_reported(tokamak, tmp_path, capsys, monkeypatch):
    """Tokamak with interfaces 2 and 3 exchanged: region 2 has the other orientation than the axis region. Both
    branches of ``spectrum`` store its negative fold indicator and print the line that names the region; the
    line is absent for the equilibrium as it is."""
    path, eq, _, _ = tokamak
    rz = np.array(eq.rz)
    rz[[2, 3]] = rz[[3, 2]]
    out = tmp_path / "spectrum.npz"
    for branch in ([], ["--blocks"]):
        cli.main(["spectrum", path, str(out), *WINDOW, *branch])
        assert np.all(np.load(out)["fold"] > 0) and "folded" not in capsys.readouterr().out
    monkeypatch.setattr(mist2, "load_equilibrium", lambda file: eq.replace(rz=jnp.asarray(rz)))
    for branch in ([], ["--blocks"]):
        cli.main(["spectrum", path, str(out), *WINDOW, *branch])
        fold = np.load(out)["fold"]
        assert fold[2] < 0 and np.all(np.delete(fold, 2) > 0), fold
        printed = capsys.readouterr().out
        assert "\nfolded coordinates in region(s) [2] (fold = [" in printed
        assert printed.endswith("the operator has no meaning there\n")


def _lowest(eq, res, k):
    """The k lowest eigenvalues at a radial setting, by scipy.linalg.eigh of mist2.assemble."""
    op = mist2.assemble(eq, res)
    return eigh(np.asarray(op.H), np.asarray(op.M), eigvals_only=True)[:k]


def _finer(eq, k):
    return _lowest(eq, RES.finer(), k)


def _printed_convergence(lines, values, finer, change, setting="elements=4 axis_order=12"):
    """The lines of ``--convergence``: the finer setting, then the eigenvalues to their eight digits and the
    change to its three."""
    start = lines.index(f"next finer radial setting: {setting} axis_elements=0") + 1
    assert len(lines) == start + len(finer)
    for i, line in enumerate(lines[start:]):
        f = fields(line)
        assert list(f) == [f"lambda_{i}", "finer", "relative_change"]
        np.testing.assert_allclose([float(f[f"lambda_{i}"]), float(f["finer"])], [values[i], finer[i]], rtol=1e-7)
        np.testing.assert_allclose(float(f["relative_change"]), change[i], rtol=1e-2)


def test_spectrum_convergence(tokamak, tmp_path, capsys):
    """Against scipy.linalg.eigh of mist2.assemble at the next finer radial setting: ``--convergence 3`` stores
    its three lowest eigenvalues to 1e-15 of the largest (measured: 1.8e-17) and their relative change
    (identity with the stored arrays), prints both, and leaves the rest of the file as it is without the option.
    The nine harmonics of the tokamak are converged at the default: the change is below 5e-9 (measured:
    6.7e-10)."""
    path, eq, _, (w, _) = tokamak
    out = tmp_path / "spectrum.npz"
    cli.main(["spectrum", path, str(out), *WINDOW, "--convergence", "3"])
    data = np.load(out)
    assert set(data.files) == MIST_KEYS | {"fold", "defect", "ritz_finer", "ritz_change"}
    np.testing.assert_allclose(data["ritz"], w, rtol=0, atol=1e-14 * np.abs(w).max())
    np.testing.assert_allclose(data["ritz_finer"], _finer(eq, 3), rtol=0, atol=1e-15 * np.abs(w).max())
    finer, change = data["ritz_finer"], data["ritz_change"]
    np.testing.assert_array_equal(change, (data["ritz"][:3] - finer) / np.abs(finer))
    assert np.abs(change).max() < 5e-9
    _printed_convergence(capsys.readouterr().out.splitlines(), data["ritz"], finer, change)


def test_block_branch_convergence(tokamak, tmp_path, capsys):
    """Against scipy.linalg.eigh of mist2.assemble at the two settings, with more eigenvalues in the test than
    modes in the file: the three lowest of the finer setting to 1e-15 of the largest (measured: 4.6e-17),
    the differences of the two settings as well (1.1e-16); two modes are stored."""
    path, eq, _, (w, _) = tokamak
    out = tmp_path / "blocks.npz"
    cli.main(["spectrum", path, str(out), *WINDOW, "--blocks", "--modes", "2", "--convergence", "3"])
    data = np.load(out)
    assert set(data.files) == BLOCK_KEYS | {"ritz_finer", "ritz_change"}
    finer, scale = _finer(eq, 3), np.abs(w).max()
    assert data["ritz"].shape == (2,) and data["vectors"].shape == (72, 2)
    np.testing.assert_allclose(data["ritz_finer"], finer, rtol=0, atol=1e-15 * scale)
    np.testing.assert_allclose(data["ritz_change"] * np.abs(finer), w[:3] - finer, rtol=0, atol=1e-15 * scale)
    _printed_convergence(capsys.readouterr().out.splitlines(), w, data["ritz_finer"], data["ritz_change"])
    # linear elements, two in a region, and two functions on the axis: the change to the next finer setting is the
    # error of that setting, 1.28e-4, -7.36e-4, -5.10e-4 of the three lowest eigenvalues, and is stored with its sign
    coarse = replace(RES, order=1, elements=2, axis_order=2)
    cli.main(["spectrum", path, str(out), *WINDOW, "--order", "1", "--elements", "2", "--axis-order", "2", "--blocks",
              "--convergence", "3"])
    data = np.load(out)
    values, finer = _lowest(eq, coarse, 3), _lowest(eq, coarse.finer(), 3)
    change = (values - finer) / np.abs(finer)
    assert change[0] > 1e-4 and change[1] < -5e-4 and change[2] < -4e-4
    np.testing.assert_allclose(data["ritz_change"] * np.abs(finer), values - finer, rtol=0, atol=1e-15 * scale)
    _printed_convergence(capsys.readouterr().out.splitlines(), values, finer, change, "elements=4 axis_order=6")


@pytest.mark.slow
def test_grad_agrees_with_sensitivity(tokamak, tmp_path, capsys):
    """Against mist2.sensitivity.value_and_grad for the second eigenvalue: the stored value is equal and the
    gradients agree to 1e-13 of their largest entry (measured: 2.7e-14 between two calls of the compiled
    program); the value is the second eigenvalue of scipy.linalg.eigh to 1e-16 of the largest (1.4e-17)."""
    path, eq, _, (w, _) = tokamak
    out = tmp_path / "grad.npz"
    cli.main(["grad", path, str(out), *WINDOW, "--index", "1"])
    data = np.load(out)
    val, g = mist2.sensitivity.value_and_grad(eq, RES, 1)
    np.testing.assert_allclose(data["value"], float(val), rtol=10 * EPS)
    np.testing.assert_allclose(data["value"], w[1], rtol=0, atol=1e-16 * np.abs(w).max())
    for key, a in (("d_rz", g.rz), ("d_bc", g.bc), ("d_mu", g.mu)):
        np.testing.assert_allclose(data[key], np.asarray(a), rtol=0, atol=1e-13 * np.abs(np.asarray(a)).max())
        assert np.abs(data[key]).max() > 0
    np.testing.assert_array_equal(data["m"], eq.m_np), np.testing.assert_array_equal(data["n"], eq.n_np)
    assert capsys.readouterr().out.startswith(f"lambda_1={float(val):.8g}  |d/drz|=")


def test_rwm_prints_the_rates_of_resistive_wall(tokamak, tmp_path, capsys):
    """Against mist2.wall.resistive_wall with the same resolution and outer wall: every array of the file to
    rounding (measured: equal), the two printed eigenvalues, the count of growing modes, the printed rates to
    their seven digits and the harmonic with the largest flux of each."""
    path, eq, _, _ = tokamak
    out = tmp_path / "rwm.npz"
    cli.main(["rwm", path, *WINDOW, "--outer", "0.9", "--show", "3", "--out", str(out)])
    rw = resistive_wall(eq, RES, 0.9)
    data = np.load(out)
    assert set(data.files) == {"rates", "flux", "eta", "ideal_wall", "no_wall", "skew", "mn", "wall", "outer"}
    for key in ("rates", "flux", "eta", "ideal_wall", "no_wall"):
        expected = getattr(rw, key)
        np.testing.assert_allclose(data[key], expected, rtol=0, atol=10 * EPS * np.abs(expected).max(), err_msg=key)
    np.testing.assert_array_equal(data["mn"], rw.mn)
    assert data["wall"] == 0.7 and data["outer"] == 0.9 and data["skew"] == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("resistive wall at s = 0.7 of the vacuum region, conducting wall at s = 0.9; "
                               "9 harmonics")
    assert lines[1] == f"lowest eigenvalue, wall perfectly conducting: {rw.ideal_wall[0]:+.6e}"
    assert lines[2] == f"lowest eigenvalue, wall removed:              {rw.no_wall[0]:+.6e}"
    assert lines[1].split()[-1] != lines[2].split()[-1]  # the wall moves the lowest eigenvalue in the digits printed
    assert (lines[3].startswith("unstable with the wall perfectly conducting")) == (not rw.valid)
    assert f"growing wall modes: {rw.unstable}" in lines
    start = lines.index("gamma mu0 sigma d [1/length]   dominant (m, n) on the wall") + 1
    assert len(lines) == start + 3
    np.testing.assert_allclose([float(line.split()[0]) for line in lines[start:]], rw.rates[:3], rtol=5e-7)
    dominant = np.abs(rw.flux[:, :3]).argmax(axis=0)
    assert [line.split(None, 1)[1].strip() for line in lines[start:]] == [f"({m}, {n})" for m, n in rw.mn[dominant]]


@pytest.mark.slow
def test_mist_packets_and_scan_read_the_spectrum_file(tmp_path, capsys):
    """Identity (Rayleigh-Ritz): ``mist packets`` and ``mist scan`` accept the file of ``mist2 spectrum``; a packet
    Ritz value and a one-interface stiffness are not below the lowest eigenvalue of the file."""
    if not BENCH.exists():
        pytest.skip("SPEC G3V08L3Fi benchmark not present")
    spectrum, packets, scan = (tmp_path / name for name in ("spectrum.npz", "packets.npz", "scan"))
    cli.main(["spectrum", str(BENCH), str(spectrum)])
    lowest = np.load(spectrum)["ritz"][0]
    mist.cli.main(["packets", str(BENCH), str(spectrum), str(packets)])
    assert np.load(packets)["values"][0] >= lowest * (1 - 1e-9)
    mist.cli.main(["scan", str(BENCH), str(spectrum), str(scan), "--periods", "1", "--nt", "4", "--nz", "4"])
    data = np.load(scan / "scan.npz")
    assert data["global_lambda"] == lowest and np.all(data["stiffness"] >= lowest * (1 - 1e-9))
    assert "wrote" in capsys.readouterr().out
