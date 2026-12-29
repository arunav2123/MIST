"""Input file of mist2 (mist2.inputfile, ``mist2 run`` and ``mist2 template``): what a file sets, what it refuses, and
that every task gives the result of the command or function it stands for.

References that do not pass through the input file: ``mist2.cli`` with the same options as flags (spectrum),
``mist2.assemble`` with ``Resolution.rule``, ``assemble_sine`` and ``assemble_cosine`` (family n = 0 mod Nfp),
``mist2.wall.resistive_wall``, ``mist2.sensitivity.value_and_grad``, ``mist.ballooning.m_scan`` and ``mist.mrxbalo.run``
with an ``MRxBaloInput``.
"""
import math
from dataclasses import asdict, replace

import numpy as np
import pytest

import mist2
from mist import ballooning, mrxbalo
from mist2 import cli, inputfile, sensitivity
from mist2.wall import resistive_wall
from tests import mist2_reference as ref

TOKAMAK = ref.ROOT / ref.CASES["tokamak"]["path"]
NCSX = ref.ROOT / ref.CASES["ncsx_p1.00"]["path"]
WINDOW = "[window]\nn0 = 1\nm_range = [-4, 4]\nj_range = [0, 0]\ngrid = 64\n\n[wall]\nwall = 0.7\n"
FLAGS = ["--n0", "1", "--m-range", "-4", "4", "--j-range", "0", "0", "--grid", "64", "--wall", "0.7"]
RES = mist2.Resolution(n0=1, m_range=(-4, 4), j_range=(0, 0), grid=64, wall=0.7)


def write(folder, text, name="mist2.toml"):
    path = folder / name
    path.write_text(text)
    return path


def equilibrium(path):
    if not path.exists():
        pytest.skip(f"equilibrium {path.relative_to(ref.ROOT)} not present")
    return f'[equilibrium]\nfile = "{path}"\n\n'


def test_a_file_with_the_equilibrium_alone_gives_the_defaults(tmp_path):
    """Only ``[equilibrium] file`` is required. Its path is relative to the input file, the output prefix is the
    name of the input file without its extension, the task is the spectrum, and the resolution is
    ``mist2.Resolution()``, that of the commands without options."""
    inp = inputfile.read(write(tmp_path, '[equilibrium]\nfile = "runs/eq.h5"\n', "case7.toml"))
    assert inp.equilibrium == tmp_path / "runs/eq.h5" and inp.output == tmp_path / "case7"
    assert inp.tasks == ("spectrum",) and inp.parity == "both" and inp.gamma == 5 / 3
    assert inputfile.resolution(inp) == mist2.Resolution()
    assert (inp.outer, inp.blocks, inp.modes, inp.convergence, inp.progress, inp.show, inp.index) == (1.0, False, 6, 0, False, 6, 0)
    b = inp.ballooning
    assert b["interfaces"] == [] and b["theta0"] == [0.0] and b["zeta0"] == [0.0] and b["neighbours"] == "fixed"
    assert b["beltrami"] and b["divergence"] and (b["periods"], b["points_per_period"], b["k_w"], b["kth"]) == (20.0, 48, 10, 1)


def test_the_template_is_a_valid_file_with_the_defaults(tmp_path):
    """``inputfile.TEMPLATE``, which ``mist2 template`` writes, names every section and key and holds the defaults: read
    back, it is the file that names the equilibrium alone."""
    one = inputfile.read(write(tmp_path, inputfile.TEMPLATE, "a.toml"))
    two = inputfile.read(write(tmp_path, '[equilibrium]\nfile = "equilibrium.h5"\n', "a.toml"))
    assert asdict(one) == asdict(two)
    for section, keys in inputfile.KEYS.items():
        assert f"[{section}]" in inputfile.TEMPLATE
        assert all(key in inputfile.TEMPLATE for key in keys), section


def test_every_key_sets_its_field(tmp_path):
    text = """
[equilibrium]
file = "/data/eq.h5"
[run]
tasks = ["rwm", "grad", "ballooning"]
output = "out/scan3"
[window]
m0 = 4
n0 = 2
band = 1
m_range = [-2, 5]
j_range = [-1, 1]
grid = 40
parity = "cosine"
[radial]
order = 8
elements = 3
quad = 9
axis = "cut"
axis_order = 5
axis_quad = 20
axis_radius = 0.05
axis_elements = 4
region_batch = 2
element_memory = 0.5
[wall]
wall = 0.8
outer = 0.9
[mass]
mass_norm = "kinetic"
density = [1.0, 0.5, 0.25]
density_floor = 0.1
exb_pad = [2, 1]
gamma = 0.0
[spectrum]
blocks = true
modes = 3
convergence = 2
progress = true
[rwm]
show = 4
[grad]
index = 1
[ballooning]
interfaces = [1, 3]
m = [8, 16]
theta0 = [0.0, 90.0]
zeta0 = [0.0, 60.0]
periods = 12.0
points_per_period = 96
beltrami = false
divergence = false
neighbours = "far"
k_w = 4
kth = 2
"""
    inp = inputfile.read(write(tmp_path, text))
    assert inp.equilibrium.as_posix() == "/data/eq.h5" and inp.output == tmp_path / "out/scan3"
    assert inp.tasks == ("rwm", "grad", "ballooning") and inp.parity == "cosine" and inp.gamma == 0.0
    assert inputfile.resolution(inp) == mist2.Resolution(
        m0=4, n0=2, band=1, m_range=(-2, 5), j_range=(-1, 1), grid=40, wall=0.8, order=8, elements=3, quad=9, axis="cut",
        axis_order=5, axis_quad=20, axis_radius=0.05, axis_elements=4, region_batch=2, element_memory=0.5,
        mass_norm="kinetic", density=(1.0, 0.5, 0.25), density_floor=0.1, exb_pad=(2, 1))
    assert (inp.outer, inp.blocks, inp.modes, inp.convergence, inp.progress, inp.show, inp.index) == (0.9, True, 3, 2, True, 4, 1)
    assert inp.ballooning == dict(interfaces=[1, 3], m=[8, 16], theta0=[0.0, 90.0], zeta0=[0.0, 60.0], periods=12.0,
                                  points_per_period=96, beltrami=False, divergence=False, neighbours="far", k_w=4, kth=2)
    inf = inputfile.read(write(tmp_path, '[equilibrium]\nfile = "e.h5"\n[radial]\nelement_memory = inf\n', "b.toml"))
    assert inputfile.resolution(inf).element_memory == math.inf


@pytest.mark.parametrize("text, message", [
    ("[window]\nn0 = 1\n", "equilibrium"),  # no equilibrium
    ('[equilibrium]\nfile = "e.h5"\n[windows]\nn0 = 1\n', "windows"),  # a section that does not exist
    ('[equilibrium]\nfile = "e.h5"\n[window]\nmrange = [0, 4]\n', "mrange"),  # a key that does not exist
    ('[equilibrium]\nfile = "e.h5"\n[run]\ntasks = ["spectra"]\n', "spectra"),
    ('[equilibrium]\nfile = "e.h5"\n[window]\nparity = "even"\n', "parity"),
    ('[equilibrium]\nfile = "e.h5"\n[window]\nm_range = [0, 4, 8]\n', "m_range"),
    ('[equilibrium]\nfile = "e.h5"\n[radial]\nelements = "auto"\n', "elements"),
    ('[equilibrium]\nfile = "e.h5"\n[spectrum]\nmodes = 0\n', "modes"),
])
def test_what_a_file_may_not_hold(tmp_path, text, message):
    """A missing equilibrium, an unknown section, key or task and a value of the wrong kind are refused with a message
    that names them; nothing is ignored in silence."""
    with pytest.raises(ValueError, match=message):
        inputfile.read(write(tmp_path, text))


def test_the_spectrum_task_is_the_spectrum_command(tmp_path, capsys):
    """Tokamak, |m| <= 4, wall at 0.7: ``inputfile.run`` writes <prefix>_spectrum.npz with the entries of
    ``mist2 spectrum`` with the same options as flags, and prints its lines."""
    path = write(tmp_path, equilibrium(TOKAMAK) + WINDOW)
    out = inputfile.run(path)
    printed = capsys.readouterr().out
    assert out == {"spectrum": tmp_path / "mist2_spectrum.npz"} and "minimum_Ritz=" in printed
    cli.main(["spectrum", str(TOKAMAK), str(tmp_path / "flags.npz"), *FLAGS])
    a, b = np.load(out["spectrum"]), np.load(tmp_path / "flags.npz")
    assert set(a.files) == set(b.files)
    for key in a.files:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-11, atol=1e-13 * np.abs(b["H"]).max(), err_msg=key)


def test_elements_by_the_rule_and_the_element_memory(tmp_path, capsys):
    """Two settings that the flags do not reach: ``elements = "rule"`` is ``Resolution.rule`` in the equilibrium, which
    the resolution therefore needs, and ``element_memory = 0`` sums every element node after node: the same eigenvalues
    (1e-10 of the largest)."""
    text = equilibrium(TOKAMAK) + WINDOW + '\n[radial]\nelements = "rule"\nelement_memory = 0.0\n'
    eq = ref.load("tokamak")[0]
    inp = inputfile.read(write(tmp_path, text))
    assert inputfile.resolution(inp, eq) == replace(RES, element_memory=0.0).rule(eq)
    with pytest.raises(ValueError, match="rule"):
        inputfile.resolution(inp)
    out = inputfile.run(inp)
    capsys.readouterr()
    op = mist2.assemble(eq, RES.rule(eq))
    expected = np.asarray(mist2.spectrum(op.H, op.M).values)
    np.testing.assert_allclose(np.load(out["spectrum"])["ritz"], expected, rtol=0, atol=1e-10 * np.abs(expected).max())


def test_the_family_n0_zero_in_both_parities(tmp_path, capsys):
    """NCSX, n0 = 0: the spectrum task takes ``assemble_sine`` and ``assemble_cosine`` and writes one file for each
    parity, or for the one that ``parity`` names; the other tasks have no meaning in this family and are refused."""
    window = "[window]\nn0 = 0\nm_range = [-4, 4]\nj_range = [-1, 1]\ngrid = 48\n"
    path = write(tmp_path, equilibrium(NCSX) + window)
    eq = ref.load("ncsx_p1.00")[0]
    res = mist2.Resolution(n0=0, m_range=(-4, 4), j_range=(-1, 1), grid=48)
    out = inputfile.run(path)
    printed = capsys.readouterr().out
    assert set(out) == {"spectrum_sine", "spectrum_cosine"} and "sine" in printed and "cosine" in printed
    for parity, op in (("sine", mist2.assemble_sine(eq, res)), ("cosine", mist2.assemble_cosine(eq, res))):
        f = np.load(out[f"spectrum_{parity}"])
        expected = np.asarray(mist2.spectrum(op.H, op.M).values)
        np.testing.assert_allclose(f["ritz"], expected, rtol=0, atol=1e-9 * np.abs(expected).max())
        np.testing.assert_array_equal(f["labels"], np.asarray(op.labels))
        assert str(f["parity"]) == parity
    one = inputfile.run(write(tmp_path, equilibrium(NCSX) + window + 'parity = "cosine"\n', "c.toml"))
    assert set(one) == {"spectrum_cosine"}
    with pytest.raises(ValueError, match="rwm"):
        inputfile.run(write(tmp_path, equilibrium(NCSX) + window + '[run]\ntasks = ["rwm"]\n', "r.toml"))


def test_rwm_and_grad_tasks(tmp_path, capsys):
    """Tokamak: the rates of ``resistive_wall`` and the eigenvalue of ``value_and_grad`` of the index asked for, in
    <prefix>_rwm.npz and <prefix>_grad.npz."""
    text = equilibrium(TOKAMAK) + WINDOW + '\n[run]\ntasks = ["rwm", "grad"]\n[grad]\nindex = 1\n'
    out = inputfile.run(write(tmp_path, text))
    printed = capsys.readouterr().out
    assert list(out) == ["rwm", "grad"] and "growing wall modes" in printed and "lambda_1=" in printed
    eq = ref.load("tokamak")[0]
    rw = resistive_wall(eq, RES, 1.0)
    np.testing.assert_allclose(np.load(out["rwm"])["rates"], rw.rates, rtol=1e-9, atol=1e-12 * np.abs(rw.rates).max())
    value = float(sensitivity.value_and_grad(eq, RES, 1)[0])
    assert float(np.load(out["grad"])["value"]) == pytest.approx(value, rel=1e-10)


def test_the_ballooning_task_is_the_m_scan(tmp_path, capsys):
    """NCSX, second interface, m = 8 and 16 on the lines through theta_0 = 0 and 90 degrees: the rows of
    <prefix>_ballooning.csv are those of ``mist.ballooning.m_scan`` at the same angles in radians."""
    text = equilibrium(NCSX) + ('[run]\ntasks = ["ballooning"]\n[ballooning]\ninterfaces = [2]\nm = [8, 16]\n'
                               "theta0 = [0.0, 90.0]\nperiods = 4.0\npoints_per_period = 32\n")
    out = inputfile.run(write(tmp_path, text))
    capsys.readouterr()
    rows = np.loadtxt(out["ballooning"], delimiter=",", skiprows=1)
    eq = ref.load("ncsx_p1.00")[0]
    assert rows.shape == (2, 5)
    for row, theta0 in zip(rows, (0.0, 90.0)):
        expected = ballooning.m_scan(eq, 2, [8, 16], math.radians(theta0), 0.0, 4.0, 32)[0]
        assert tuple(row[:3]) == (2.0, theta0, 0.0)
        np.testing.assert_allclose(row[3:], expected, rtol=1e-9)


def test_the_mrxbalo_task_is_mrxbalo(tmp_path, capsys):
    """NCSX, two interfaces, two starting angles, m = 8: mrxbalo_grate.<prefix> holds the growth rates of
    ``mist.mrxbalo.run`` with the ``MRxBaloInput`` of the same numbers."""
    text = equilibrium(NCSX) + ('[run]\ntasks = ["mrxbalo"]\n[ballooning]\ninterfaces = [1, 2]\nm = [8]\n'
                               "theta0 = [0.0, 90.0]\nzeta0 = [0.0]\nk_w = 2\nkth = 1\n")
    out = inputfile.run(write(tmp_path, text))
    capsys.readouterr()
    assert out["mrxbalo"] == tmp_path / "mrxbalo_grate.mist2"
    (tmp_path / "ref").mkdir()
    inp = mrxbalo.MRxBaloInput(str(NCSX), k_w=2, kth=1, m=[8.0], zeta0=[0.0], theta0=[0.0, 90.0], surfaces=[1, 2])
    mrxbalo.run(inp, outdir=tmp_path / "ref", screen=False, ext="ref")
    assert (tmp_path / "ref" / "mrxbalo_grate.ref").read_text() == out["mrxbalo"].read_text()


def test_the_commands_run_and_template(tmp_path, capsys):
    """``mist2 template FILE`` writes ``inputfile.TEMPLATE`` and does not overwrite a file; ``mist2 run FILE`` is
    ``inputfile.run``."""
    template = tmp_path / "example.toml"
    cli.main(["template", str(template)])
    assert template.read_text() == inputfile.TEMPLATE
    with pytest.raises(SystemExit):
        cli.main(["template", str(template)])
    capsys.readouterr()
    path = write(tmp_path, equilibrium(TOKAMAK) + WINDOW)
    cli.main(["run", str(path)])
    assert "minimum_Ritz=" in capsys.readouterr().out and (tmp_path / "mist2_spectrum.npz").exists()


EXAMPLES = sorted(p.name for p in (ref.ROOT / "examples" / "mist2").glob("*.toml"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_the_input_files_of_the_examples_are_valid_and_their_windows_pass_the_checks(name):
    run = inputfile.read(ref.ROOT / "examples" / "mist2" / name)
    assert run.equilibrium.exists() and set(run.tasks) <= set(inputfile.TASKS)
    eq = mist2.load_equilibrium(str(run.equilibrium))
    res = inputfile.resolution(run, eq)
    assert len(res.labels(eq.nfp)) == {"ncsx.toml": 1794, "tokamak.toml": 21, "w7x.toml": 65}[name]
