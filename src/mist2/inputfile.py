"""Input file of mist2: one TOML file holds a run, as the input file of SPECTRE holds an equilibrium calculation.

    mist2 template [FILE]     write ``TEMPLATE``: every section and key with its default and a comment (mist2.toml)
    mist2 run FILE            carry out the tasks of the file; ``run(FILE)`` in Python

Sections (``KEYS``). Only ``[equilibrium] file`` is required; a section or a key that does not exist is an error.

    [equilibrium]  file: output of SPEC or SPECTRE, relative to the input file
    [run]          tasks, and the prefix of the files they write (default: the input file without its extension)
    [window]       Fourier window of the displacement and, for the family n = 0 (mod Nfp), the parity
    [radial]       spectral elements; ``elements = "rule"`` is ``Resolution.rule`` in the equilibrium
    [wall]         wall position and the conducting wall behind a resistive one
    [mass]         mass matrix, density, and the adiabatic index of the cosines of the family n = 0 (mod Nfp)
    [spectrum], [rwm], [grad]   options of these tasks
    [ballooning]   interface ballooning equation: field lines, mode numbers and model, for both of its tasks

Tasks and their files, <prefix> being ``[run] output``:

    spectrum    <prefix>_spectrum.npz, that of ``mist2 spectrum``. With n0 = 0 (family n = 0 mod Nfp):
                <prefix>_spectrum_sine.npz and <prefix>_spectrum_cosine.npz from ``assemble_sine`` and
                ``assemble_cosine`` (H, M, labels, ritz, vectors, parity; the cosines also volume, dV, dmu)
    rwm         <prefix>_rwm.npz, that of ``mist2 rwm --out``
    grad        <prefix>_grad.npz, that of ``mist2 grad``
    ballooning  <prefix>_ballooning.csv: lowest eigenvalue of the interface ballooning equation for every interface,
                starting point and m (``mist.ballooning.m_scan``; the eigenvalue per unit area of the other tasks)
    mrxbalo     mrxbalo_grate.<name of the prefix>: growth rates of ``mist.mrxbalo`` (its nine-line input file holds
                the same numbers)

The keys of [window], [radial], [wall] and [mass] are the fields of ``Resolution`` and the options of the commands;
the angles of [ballooning] are in degrees for both of its tasks.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

TASKS = ("spectrum", "rwm", "grad", "ballooning", "mrxbalo")
PARITIES = ("sine", "cosine", "both")
KEYS = {
    "equilibrium": ("file",),
    "run": ("tasks", "output"),
    "window": ("m0", "n0", "band", "m_range", "j_range", "grid", "parity"),
    "radial": ("order", "elements", "quad", "axis", "axis_order", "axis_quad", "axis_radius", "axis_elements",
               "region_batch", "element_memory"),
    "wall": ("wall", "outer"),
    "mass": ("mass_norm", "density", "density_floor", "exb_pad", "gamma"),
    "spectrum": ("blocks", "modes", "convergence", "progress"),
    "rwm": ("show",),
    "grad": ("index",),
    "ballooning": ("interfaces", "m", "theta0", "zeta0", "periods", "points_per_period", "beltrami", "divergence",
                   "neighbours", "k_w", "kth"),
}
# the fields of ``Resolution`` with their defaults (a test compares them with ``Resolution()``)
RESOLUTION = dict(m0=6, n0=-1, band=3, grid=48, m_range=None, j_range=None, wall=1.0, order=6, elements=2, quad=None,
                  axis="zernike", axis_order=None, axis_quad=None, axis_radius=1.0, axis_elements=0, region_batch=None,
                  element_memory=4.0, mass_norm="area", exb_pad=(6, 3), density="uniform", density_floor=0.0)
BALLOONING = dict(interfaces=[], m=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], theta0=[0.0], zeta0=[0.0], periods=20.0,
                  points_per_period=48, beltrami=True, divergence=True, neighbours="fixed", k_w=10, kth=1)

TEMPLATE = '''# Input file of mist2:  mist2 run mist2.toml
# Every key is shown with its default; a key that is left out keeps it. Only [equilibrium] file is required.

[equilibrium]
file = "equilibrium.h5"      # output of SPEC or SPECTRE, relative to this file

[run]
tasks = ["spectrum"]         # any of "spectrum", "rwm", "grad", "ballooning", "mrxbalo", in this order
# output = "mist2"           # prefix of the output files, relative to this file (default: the name of this file)

[window]                     # Fourier window of the displacement, n = n0 + j Nfp
n0 = -1                      # family n0 mod Nfp; n0 = 0 is the family n = 0 (mod Nfp), see parity
# m_range = [-10, 10]        # poloidal mode numbers (default: m0 - band ... m0 + band)
# j_range = [-3, 3]          # j of n = n0 + j Nfp (default: -band ... band)
m0 = 6
band = 3
grid = 48                    # angular points per direction; above twice the width of the window
parity = "both"              # n0 = 0 only: "sine", "cosine" or "both"

[radial]                     # spectral elements of the regions
order = 6                    # polynomial order of the elements of an annular region
elements = 2                 # elements per annular region, or "rule": from the largest |m| and the widest region
# quad = 6                   # Gauss points per annular element (default: the order)
axis = "zernike"             # axis region: "zernike" (regular at the axis) or "cut" (conducting core)
# axis_order = 8             # interior functions per harmonic of the axis element (default: follows the window)
# axis_quad = 16             # Gauss points of the axis element (default: follows the window)
axis_radius = 1.0            # radius of the axis element in the radial coordinate of the axis region
axis_elements = 0            # annular elements between axis_radius and 1
# region_batch = 1           # annular regions mapped at a time (default: all; fewer take less memory)
element_memory = 4.0         # GiB of device memory for the elements of a region taken at once; 0: node after node; inf: all

[wall]                       # free boundary
wall = 1.0                   # wall as radial coordinate of the vacuum region (1: computational boundary)
outer = 1.0                  # task rwm: conducting wall behind the resistive wall at "wall"

[mass]
mass_norm = "area"           # "area", "kinetic" (incompressible flow) or "exb" (E x B drift)
density = "uniform"          # with kinetic or exb: "uniform", "pressure", or one number per plasma region
density_floor = 0.0          # with density = "pressure": smallest density relative to the axis region
exb_pad = [6, 3]             # with exb: harmonics of the gauge function beyond the window, in m and in j
gamma = 1.6666666666666667   # n0 = 0, cosines: adiabatic index (0: fixed pressure)

[spectrum]
blocks = false               # large windows: keep the Hessian in blocks, count the unstable modes, lowest "modes"
modes = 6                    # with blocks: lowest modes kept; with kinetic or exb: eigenvalues printed
convergence = 0              # K > 0: also at the next finer radial setting, K lowest eigenvalues of both
progress = false             # with blocks: one line per call of the elements

[rwm]
show = 6                     # number of rates printed

[grad]
index = 0                    # eigenvalue whose gradient is taken (0: the lowest)

[ballooning]                 # interface ballooning equation, tasks "ballooning" and "mrxbalo"
interfaces = []              # interfaces, 1 = innermost (empty: all)
m = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]   # poloidal mode numbers; mrxbalo reports the most unstable
theta0 = [0.0]               # starting points of the field lines, poloidal angle in degrees
zeta0 = [0.0]                # and toroidal angle in degrees
periods = 20.0               # task ballooning: length of a line in field periods
points_per_period = 48       # task ballooning: nodes per field period
beltrami = true              # parallel-current terms of the regions
divergence = true            # convergence of the flux tubes in the normal field
neighbours = "fixed"         # "fixed": neighbouring interfaces and wall held fixed; "far": isolated interface
k_w = 10                     # task mrxbalo: helical wells in the integration domain
kth = 1                      # task mrxbalo: mode label (1: most unstable)
'''


@dataclass
class Input:
    """A run read from an input file: paths resolved against the folder of the file, values checked."""

    path: Path | None  # the input file
    equilibrium: Path
    tasks: tuple
    output: Path  # prefix of the output files
    fields: dict  # keywords of ``Resolution``, all of them; with the rule, "elements" is the default until it is applied
    rule: bool = False  # elements = "rule"
    parity: str = "both"
    gamma: float = 5 / 3
    outer: float = 1.0
    blocks: bool = False
    modes: int = 6
    convergence: int = 0
    progress: bool = False
    show: int = 6
    index: int = 0
    ballooning: dict = field(default_factory=lambda: {k: (list(v) if isinstance(v, list) else v) for k, v in BALLOONING.items()})


def _number(value, name, whole=False, least=None):
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        raise ValueError(f"{name} must be {'a whole number' if whole else 'a number'}, not {value!r}")
    if least is not None and value < least:
        raise ValueError(f"{name} must be at least {least}, not {value!r}")
    return int(value) if whole else float(value)


def _choice(value, name, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(repr(c) for c in choices)}, not {value!r}")
    return value


def _flag(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false, not {value!r}")
    return value


def _numbers(value, name, whole=False, count=None, least=None):
    if not isinstance(value, list) or (count is not None and len(value) != count):
        raise ValueError(f"{name} must be a list{'' if count is None else f' of {count} numbers'}, not {value!r}")
    return [_number(v, name, whole, least) for v in value]


def read(path) -> Input:
    """The run of an input file. ValueError for a missing equilibrium, an unknown section, key or task, and a value
    of the wrong kind; the message names it."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    for section, table in data.items():
        if section not in KEYS or not isinstance(table, dict):
            raise ValueError(f"{path}: unknown section [{section}]; the sections are {', '.join(KEYS)}")
        for key in table:
            if key not in KEYS[section]:
                raise ValueError(f"{path}: unknown key {key!r} in [{section}]; its keys are {', '.join(KEYS[section])}")
    folder = path.resolve().parent
    get = lambda section, key, default=None: data.get(section, {}).get(key, default)
    if not isinstance(get("equilibrium", "file"), str):
        raise ValueError(f'{path}: the file needs [equilibrium] file = "..."')
    tasks = get("run", "tasks", ["spectrum"])
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{path}: [run] tasks must be a list of tasks, not {tasks!r}")
    for task in tasks:
        _choice(task, "a task of [run] tasks", TASKS)
    output = get("run", "output", path.stem)
    if not isinstance(output, str) or not output:
        raise ValueError(f"{path}: [run] output must be a file prefix, not {output!r}")

    fields = dict(RESOLUTION)
    for key in ("m0", "n0", "band"):
        if get("window", key) is not None:
            fields[key] = _number(get("window", key), key, whole=True)
    for key in ("m_range", "j_range"):
        if get("window", key) is not None:
            fields[key] = tuple(_numbers(get("window", key), key, whole=True, count=2))
    if get("window", "grid") is not None:
        fields["grid"] = _number(get("window", "grid"), "grid", whole=True, least=1)
    parity = _choice(get("window", "parity", "both"), "parity", PARITIES)

    elements = get("radial", "elements", 2)
    rule = elements == "rule"
    if not rule:
        if isinstance(elements, str):
            raise ValueError(f'elements must be a whole number or "rule", not {elements!r}')
        fields["elements"] = _number(elements, "elements", whole=True, least=1)
    for key, least in (("order", 1), ("quad", 1), ("axis_order", 0), ("axis_quad", 1), ("axis_elements", 0), ("region_batch", 1)):
        if get("radial", key) is not None:
            fields[key] = _number(get("radial", key), key, whole=True, least=least)
    if get("radial", "axis") is not None:
        fields["axis"] = _choice(get("radial", "axis"), "axis", ("zernike", "cut"))
    for key in ("axis_radius", "element_memory"):
        if get("radial", key) is not None:
            fields[key] = _number(get("radial", key), key, least=0)
    if get("wall", "wall") is not None:
        fields["wall"] = _number(get("wall", "wall"), "wall")

    if get("mass", "mass_norm") is not None:
        fields["mass_norm"] = _choice(get("mass", "mass_norm"), "mass_norm", ("area", "kinetic", "exb"))
    density = get("mass", "density")
    if density is not None:
        fields["density"] = (_choice(density, "density", ("uniform", "pressure")) if isinstance(density, str)
                             else tuple(_numbers(density, "density")))
    if get("mass", "density_floor") is not None:
        fields["density_floor"] = _number(get("mass", "density_floor"), "density_floor")
    if get("mass", "exb_pad") is not None:
        fields["exb_pad"] = tuple(_numbers(get("mass", "exb_pad"), "exb_pad", whole=True, count=2, least=0))

    b = {k: (list(v) if isinstance(v, list) else v) for k, v in BALLOONING.items()}
    for key in data.get("ballooning", {}):
        value = data["ballooning"][key]
        if key == "interfaces":
            b[key] = _numbers(value, key, whole=True, least=1)
        elif key == "m":
            b[key] = _numbers(value, key, least=0)
            if not b[key]:
                raise ValueError("m of [ballooning] must hold at least one mode number")
            b[key] = [int(v) if v == int(v) else v for v in b[key]]
        elif key in ("theta0", "zeta0"):
            b[key] = _numbers(value, key)
            if not b[key]:
                raise ValueError(f"{key} of [ballooning] must hold at least one angle")
        elif key == "periods":
            b[key] = _number(value, key, least=0)
        elif key in ("points_per_period", "k_w", "kth"):
            b[key] = _number(value, key, whole=True, least=1)
        elif key in ("beltrami", "divergence"):
            b[key] = _flag(value, key)
        else:
            b[key] = _choice(value, key, ("fixed", "far"))

    return Input(
        path=path, equilibrium=folder / get("equilibrium", "file"), tasks=tuple(tasks), output=folder / output,
        fields=fields, rule=rule, parity=parity, gamma=_number(get("mass", "gamma", 5 / 3), "gamma", least=0),
        outer=_number(get("wall", "outer", 1.0), "outer"), blocks=_flag(get("spectrum", "blocks", False), "blocks"),
        modes=_number(get("spectrum", "modes", 6), "modes", whole=True, least=1),
        convergence=_number(get("spectrum", "convergence", 0), "convergence", whole=True, least=0),
        progress=_flag(get("spectrum", "progress", False), "progress"),
        show=_number(get("rwm", "show", 6), "show", whole=True, least=1),
        index=_number(get("grad", "index", 0), "index", whole=True), ballooning=b)


def resolution(inp: Input, eq=None):
    """``Resolution`` of the file. With ``elements = "rule"`` it is ``Resolution.rule`` in the equilibrium ``eq``,
    which then has to be given."""
    from .operator import Resolution

    res = Resolution(**inp.fields)
    if not inp.rule:
        return res
    if eq is None:
        raise ValueError('elements = "rule" follows the equilibrium: resolution(inp, eq)')
    return res.rule(eq)


def _file(inp: Input, end: str) -> Path:
    return inp.output.parent / (inp.output.name + end)


def _namespace(inp: Input, res, **more):
    """The options of a command of ``mist2.cli`` with the resolution of the file."""
    return argparse.Namespace(file=str(inp.equilibrium), resolution=res, mass_norm=res.mass_norm, density=res.density,
                              wall=res.wall, **more)


def _periodic(eq, res) -> bool:
    """Whether the window is that of the family n = 0 (mod Nfp), which the elimination of ``assemble`` cannot take.
    In an axisymmetric equilibrium the toroidal mode numbers decouple and only n0 = 0 belongs to it."""
    if res.n0 % eq.nfp != 0 or (eq.axisymmetric and res.n0 != 0):
        return False
    if res.n0 != 0:
        raise ValueError(f"n0 = {res.n0} is a multiple of Nfp = {eq.nfp}: the family n = 0 (mod Nfp) is entered with "
                         "n0 = 0 and its window with j_range")
    return True


def _spectrum_periodic(inp: Input, eq, res) -> dict:
    from . import assemble_cosine, assemble_sine, exb, spectrum

    out = {}
    for parity in ("sine", "cosine") if inp.parity == "both" else (inp.parity,):
        if parity == "sine":
            interior = exb.SpectreField(eq.meta["path"]) if res.mass_norm == "exb" else None
            op = assemble_sine(eq, res, field=interior)
            more = {}
        else:
            op = assemble_cosine(eq, res, gamma=inp.gamma)
            more = dict(volume=np.asarray(op.volume), dV=np.asarray(op.dV), dmu=np.asarray(op.dmu), gamma=inp.gamma)
        sp = spectrum(op.H, op.M)
        values = np.asarray(sp.values)
        out[f"spectrum_{parity}"] = file = _file(inp, f"_spectrum_{parity}.npz")
        np.savez_compressed(file, H=np.asarray(op.H), M=np.asarray(op.M), labels=np.asarray(op.labels), ritz=values,
                            vectors=np.asarray(sp.vectors), parity=parity, fold=np.asarray(op.fold),
                            defect=float(np.max(op.defect)), pressure=np.asarray(eq.pressure), **more)
        print(f"family n = 0 (mod Nfp), {parity}: interfaces={eq.regions - 1} dimension={values.size} "
              f"minimum_Ritz={values[0]:.8g} unstable_modes={int((values < 0).sum())}")
    return out


def _ballooning(inp: Input, eq) -> Path:
    from mist.ballooning import m_scan

    b, rows = inp.ballooning, []
    for j in b["interfaces"] or range(1, eq.regions):
        for theta0 in b["theta0"]:
            for zeta0 in b["zeta0"]:
                lam, c = m_scan(eq, j, b["m"], math.radians(theta0), math.radians(zeta0), b["periods"],
                                b["points_per_period"], b["beltrami"], b["neighbours"], b["divergence"])
                k = int(np.argmin(lam))
                rows.append([j, theta0, zeta0, *lam])
                print(f"interface {j} theta0={theta0:g} zeta0={zeta0:g}: min lambda={lam[k]:.6g} at m={b['m'][k]:g}  "
                      f"(D in [{float(c.drive.min()):+.3g}, {float(c.drive.max()):+.3g}])")
    file = _file(inp, "_ballooning.csv")
    np.savetxt(file, np.array(rows), delimiter=",", comments="",
               header="interface,theta0,zeta0," + ",".join(f"m{m:g}" for m in b["m"]))
    return file


def _mrxbalo(inp: Input, screen: bool) -> Path:
    from mist import mrxbalo

    b = inp.ballooning
    given = mrxbalo.MRxBaloInput(str(inp.equilibrium), k_w=b["k_w"], kth=b["kth"], m=[float(m) for m in b["m"]],
                                 zeta0=list(b["zeta0"]), theta0=list(b["theta0"]), surfaces=list(b["interfaces"]))
    result = mrxbalo.run(given, outdir=inp.output.parent, screen=screen, ext=inp.output.name, beltrami=b["beltrami"],
                         neighbours=b["neighbours"], divergence=b["divergence"])
    return Path(result["file"])


def run(source, screen: bool = True) -> dict:
    """Carry out the tasks of an input file (a path, or the ``Input`` of ``read``), in the order of ``[run] tasks``.
    Returns {task: file written}; the spectrum of the family n = 0 (mod Nfp) is "spectrum_sine", "spectrum_cosine".
    screen=False: nothing is printed."""
    inp = source if isinstance(source, Input) else read(source)
    if not screen:
        with contextlib.redirect_stdout(io.StringIO()):
            return run(inp)
    from . import cli, load_equilibrium

    if not inp.equilibrium.exists():
        raise FileNotFoundError(f"equilibrium file {inp.equilibrium} of {inp.path or 'the input'} does not exist")
    inp.output.parent.mkdir(parents=True, exist_ok=True)
    eq = load_equilibrium(str(inp.equilibrium))
    matrix = [t for t in inp.tasks if t in ("spectrum", "rwm", "grad")]
    res = resolution(inp, eq) if matrix else None
    periodic = bool(matrix) and _periodic(eq, res)
    if periodic and set(matrix) != {"spectrum"}:
        other = next(t for t in matrix if t != "spectrum")
        raise ValueError(f'task "{other}" is not available for the family n = 0 (mod Nfp): its task is "spectrum"')
    out = {}
    for task in inp.tasks:
        if task == "spectrum" and periodic:
            out.update(_spectrum_periodic(inp, eq, res))
        elif task == "spectrum":
            out[task] = _file(inp, "_spectrum.npz")
            cli.cmd_spectrum(_namespace(inp, res, out=str(out[task]), blocks=inp.blocks, modes=inp.modes,
                                        progress=inp.progress, convergence=inp.convergence or None))
        elif task == "rwm":
            out[task] = _file(inp, "_rwm.npz")
            cli.cmd_rwm(_namespace(inp, res, out=str(out[task]), outer=inp.outer, show=inp.show))
        elif task == "grad":
            out[task] = _file(inp, "_grad.npz")
            cli.cmd_grad(_namespace(inp, res, out=str(out[task]), index=inp.index))
        elif task == "ballooning":
            out[task] = _ballooning(inp, eq)
        else:
            out[task] = _mrxbalo(inp, screen)
    return out


def write_template(path="mist2.toml") -> Path:
    """Write ``TEMPLATE`` to ``path``; FileExistsError if it exists."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists: not overwritten")
    path.write_text(TEMPLATE)
    return path
