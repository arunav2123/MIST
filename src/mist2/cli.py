"""Command-line interface: ``mist2 <command> ...`` (or ``python -m mist2 <command> ...``).

``mist2 run FILE`` carries out the tasks of an input file, in which the options below are keys and which also
reaches the family n = 0 (mod Nfp), ``Resolution.rule``, ``element_memory`` and the interface ballooning equation
(``mist2.inputfile``); ``mist2 template`` writes such a file.

The commands of ``mist`` that solve the region problem, here with the spectral elements of ``mist2``: spectrum, rwm
and grad, with the output of ``mist``. The other commands of ``mist`` (packets, scan, symbol, rays, pressure,
ballooning, mrxbalo, cache) do not depend on the radial solver; ``mist packets`` and ``mist scan`` read the file
that ``mist2 spectrum`` writes without ``--blocks`` (the file of the block route holds the lowest modes, not H and
M).

``--mass-norm kinetic`` puts H on the kinetic matrix (``Resolution.mass_norm``), also with ``--blocks``: the
eigenvalues are omega^2 in units mu0 = rho = 1, the commands print gamma tau_A = sqrt(-lambda) tau_A of the lowest
(0 for a stable mode) and their files hold ``mass_norm`` and ``tau_A`` (``alfven_time``) beside the keys of the
area matrix, whose files do not change. The weights of a mode are v_a' (M v)_a of every interface a for both
matrices; they sum to 1. With the kinetic matrix, which couples neighbouring interfaces, that is the kinetic
energy of the mode with the coupling term of two interfaces shared evenly between them: a weight may be negative
or exceed 1 (tokamak reference case, lowest mode: 1.0085 and -0.0060 on the first two interfaces).

``--density pressure`` gives the plasma regions of the kinetic and the E x B matrix the density p_v / p_0 of the
stepped pressure (``Resolution.density``; ``--density-floor`` bounds it from below); tau_A is then the Alfven time at
the density of the axis region, and the files hold the profile as ``density``.

``--mass-norm exb`` puts H on the E x B matrix (``mist2.exb``), with the same lines and file entries under the
name "E x B matrix"; ``--exb-pad`` widens the harmonic window of its gauge function. It needs the vector potential
of the equilibrium file and is for ``spectrum`` without ``--blocks`` and for ``rwm``: the block route and ``grad``
refuse it. Both commands print how far the field of the file is from ``eq.bc`` on the faces of the regions
(``exb.check_field``) and their files hold it as ``exb_faces``.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

# set by the launchers of Open MPI, PMIx, MPICH (Hydra, also under srun) and Intel MPI in every rank they start
_MPI_LAUNCHER = ("OMPI_COMM_WORLD_SIZE", "PMIX_RANK", "PMI_RANK", "PMI_SIZE", "MPI_LOCALRANKID")


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _resolution(a):
    from .operator import Resolution

    if getattr(a, "resolution", None) is not None:  # of an input file (``mist2.inputfile``), which builds it itself
        return a.resolution
    return Resolution(
        m0=a.m0, n0=a.n0, band=a.band, grid=a.grid, wall=a.wall,
        m_range=tuple(a.m_range) if a.m_range else None, j_range=tuple(a.j_range) if a.j_range else None,
        order=a.order, elements=a.elements, quad=a.quad, axis=a.axis, axis_order=a.axis_order, axis_quad=a.axis_quad,
        axis_radius=a.axis_radius, axis_elements=a.axis_elements, region_batch=a.region_batch,
        mass_norm=a.mass_norm, exb_pad=tuple(a.exb_pad), density=a.density, density_floor=a.density_floor,
    )


def _add_res(p):
    p.add_argument("--m0", type=int, default=6)
    p.add_argument("--n0", type=int, default=-1,
                   help="toroidal mode; sector is n0 mod Nfp (must be nonzero; any n0 != 0 if axisymmetric)")
    p.add_argument("--band", type=int, default=3)
    p.add_argument("--m-range", type=int, nargs=2, metavar=("MMIN", "MMAX"))
    p.add_argument("--j-range", type=int, nargs=2, metavar=("JMIN", "JMAX"), help="n = n0 + j*Nfp")
    p.add_argument("--grid", type=int, default=48)
    p.add_argument("--wall", type=float, default=1.0,
                   help="free boundary: conducting wall as radial coordinate of the vacuum region "
                        "(1 = computational boundary)")
    p.add_argument("--order", type=int, default=6, help="polynomial order of the elements of an annular region")
    p.add_argument("--elements", type=int, default=2, help="uniform elements per annular region")
    p.add_argument("--quad", type=int, help="Gauss points per annular element (default: the order)")
    p.add_argument("--axis", choices=["zernike", "cut"], default="zernike",
                   help="axis region: element regular at the coordinate axis, or a conducting core of radius "
                        "--axis-radius")
    p.add_argument("--axis-order", type=int,
                   help="interior functions per harmonic of the axis element (default: it follows the window, "
                        "ceil(M / 2) + 4 from 8 to 16, M the largest |m|)")
    p.add_argument("--axis-quad", type=int,
                   help="Gauss points of the axis element (default: axis order + 4 + ceil(M / 2))")
    p.add_argument("--axis-radius", type=float, default=1.0,
                   help="radius of the axis element as radial coordinate of the axis region (below 1: --axis-elements)")
    p.add_argument("--axis-elements", type=int, default=0, help="annular elements between --axis-radius and 1")
    p.add_argument("--region-batch", type=int, help="annular regions mapped at a time (default: all; less memory)")
    p.add_argument("--mass-norm", choices=["area", "kinetic", "exb"], default="area",
                   help="mass matrix M of H v = lambda M v: area of the interfaces (lambda a stiffness per unit area), "
                        "kinetic energy of incompressible fluid of unit density in the plasma regions, or of unit "
                        "density that moves with the E x B drift of the response of the regions "
                        "(lambda = omega^2 with mu0 = rho = 1; gamma tau_A is printed)")
    p.add_argument("--density", choices=["uniform", "pressure"], default="uniform",
                   help="with --mass-norm kinetic or exb: density of the plasma regions, 1 everywhere or the stepped "
                        "pressure over that of the axis region (isothermal closure); tau_A is then that of the axis")
    p.add_argument("--density-floor", type=float, default=0.0,
                   help="with --density pressure: smallest density of a region, relative to the axis region")
    p.add_argument("--exb-pad", type=int, nargs=2, metavar=("DM", "DJ"), default=[6, 3],
                   help="with --mass-norm exb: harmonics that the window of the gauge function has more than the "
                        "window of the displacement on each side, in m and in j (j: not in axisymmetry)")


def _mass(a, eq):
    """Entries that the kinetic and the E x B matrix add to an output file: mass_norm and tau_A, and for the E x B
    matrix exb_faces, the difference of the field of the file from eq.bc (``exb.check_field``). Empty for the area
    matrix, whose files keep the keys of ``mist``."""
    from . import exb
    from .operator import alfven_time

    if a.mass_norm == "area":
        return {}
    faces = exb.check_field(eq, _resolution(a), exb.SpectreField(eq.meta["path"])) if a.mass_norm == "exb" else None
    out = dict(mass_norm=a.mass_norm, tau_A=alfven_time(eq), **({} if faces is None else dict(exb_faces=faces)))
    if a.density != "uniform":  # the files of the uniform density keep their keys
        from .operator import density_profile

        out["density"] = np.asarray(density_profile(eq, _resolution(a)))
    return out


def _report_growth(tau, eigenvalues, mass_norm="kinetic"):
    """Lines of the kinetic or the E x B matrix: tau_A, then every (label, lambda) with gamma tau_A =
    sqrt(-lambda) tau_A of the eigenvalue lambda = omega^2, 0 where it is stable."""
    print(f"{'E x B' if mass_norm == 'exb' else 'kinetic'} matrix: tau_A={tau:.8g}")
    for label, value in eigenvalues:
        print(f"  {label}={float(value):.8g} gamma_tau_A={np.sqrt(max(-float(value), 0.0)) * tau:.8g}")


def _report_field(mass):
    if "exb_faces" in mass:
        print(f"field of the file against eq.bc on the faces of the regions: {mass['exb_faces']:.3g} of rms |B|")


def _report_fold(fold):
    fold = np.asarray(fold)
    if not np.all(fold > 0):
        print(f"folded coordinates in region(s) {np.flatnonzero(~(fold > 0)).tolist()} (fold = {fold}): "
              "the operator has no meaning there")


def _report_convergence(conv):
    f = conv.resolution
    print(f"next finer radial setting: elements={f.elements} axis_order={f.zernike_order} "
          f"axis_elements={f.axis_elements}")
    for i, (value, finer, change) in enumerate(zip(conv.values, conv.finer, conv.change)):
        print(f"  lambda_{i}={value:.8g} finer={finer:.8g} relative_change={change:+.2e}")


def cmd_spectrum(a):
    from mist.eig import interface_weights
    from mist.pressure import energy_split

    from . import assemble, convergence, load_equilibrium, spectrum
    from .operator import check

    eq = load_equilibrium(a.file)
    res = _resolution(a)
    check(eq, res)
    if a.blocks:
        return _spectrum_blocks(a, eq, res)
    op = assemble(eq, res)
    sp = spectrum(op.H, op.M, blocks=eq.interfaces if res.mass_norm == "area" else None)  # block-diagonal area matrix
    v = sp.vectors[:, 0]
    split = energy_split(op, v)
    w = np.asarray(interface_weights(v, op.M, eq.regions - 1))
    conv = convergence(eq, res, a.convergence, values=sp.values) if a.convergence else None
    mass = _mass(a, eq)
    np.savez_compressed(
        a.out, H=np.asarray(op.H), M=np.asarray(op.M), H_bend=np.asarray(op.H_bend), H_curv=np.asarray(op.H_curv),
        mn=op.mn, ritz=np.asarray(sp.values), vectors=np.asarray(sp.vectors), skew=float(sp.skew),
        raw_residual=float(sp.raw_residual), weights=w, pressure=np.asarray(eq.pressure), fold=np.asarray(op.fold),
        defect=float(op.defect), **(dict(ritz_finer=conv.finer, ritz_change=conv.change) if conv else {}), **mass,
    )
    print(
        f"interfaces={eq.regions - 1} dimension={op.H.shape[0]} force={eq.meta.get('force_err')} "
        f"minimum_Ritz={float(sp.values[0]):.8g} skew={float(sp.skew):.3g} "
        f"raw_mode_residual={float(sp.raw_residual):.3g}"
    )
    print(f"lowest mode: bending={split['bending']:.6g} curvature={split['curvature']:.6g} weights={np.round(w, 4)}")
    if mass:
        _report_growth(mass["tau_A"], [(f"lambda_{i}", value) for i, value in enumerate(sp.values[: a.modes])],
                       a.mass_norm)
        _report_field(mass)
    _report_fold(op.fold)
    if conv:
        _report_convergence(conv)


def _communicator():
    """The communicator of the MPI ranks of the run, or None for one process. mpi4py is imported, which
    initialises MPI, only in a process that an MPI launcher started: a process started on its own inside a batch
    allocation cannot initialise MPI and would abort."""
    if not any(name in os.environ for name in _MPI_LAUNCHER):
        return None
    try:
        from mpi4py import MPI
    except ImportError:
        return None
    return MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None


def _spectrum_blocks(a, eq, res):
    """Large windows: block assembly shared among the MPI ranks of the run, count of unstable modes, lowest modes."""
    import time

    from . import blocks
    from .operator import Convergence

    comm = _communicator()
    t = time.perf_counter()
    op = blocks.assemble(eq, res, comm=comm, progress=a.progress)
    t_assemble = time.perf_counter() - t
    fine = blocks.assemble(eq, res.finer(), comm=comm, progress=a.progress) if a.convergence else None
    if op is None:  # not rank 0
        return
    red = blocks.reduce(op) if op.M_upper is None else op  # the kinetic matrix has no standard form by blocks
    negative = blocks.count_below(red, 0.0)
    sp = blocks.lowest(red, a.modes)
    v = sp.vectors[:, 0]
    Hv, Mv = blocks.apply(op, v), blocks.apply(op, v, "M")
    raw = float(np.linalg.norm(Hv - sp.values[0] * Mv) / max(np.linalg.norm(Hv), 1e-300))
    w = (v * Mv).reshape(eq.regions - 1, -1).sum(1)
    conv = None
    if fine is not None:
        k = a.convergence
        values = (sp if k <= len(sp.values) else blocks.lowest(red, k)).values[:k]
        finer = blocks.lowest(fine, k).values
        conv = Convergence(values, finer, (values - finer) / np.abs(finer), res.finer())
    mass = _mass(a, eq)
    np.savez_compressed(
        a.out, mn=op.mn, ritz=sp.values, vectors=sp.vectors, residual=sp.residual, negative=negative, skew=0.0,
        raw_residual=raw, weights=w / w.sum(), pressure=np.asarray(eq.pressure), fold=op.fold, defect=op.defect,
        **(dict(ritz_finer=conv.finer, ritz_change=conv.change) if conv else {}), **mass,
    )
    ranks = 1 if comm is None else comm.Get_size()
    print(
        f"interfaces={eq.regions - 1} dimension={v.size} force={eq.meta.get('force_err')} ranks={ranks} "
        f"assembly={t_assemble:.1f}s unstable_modes={negative} minimum_Ritz={sp.values[0]:.8g} skew=0 "
        f"raw_mode_residual={raw:.3g}"
    )
    print(f"lowest {len(sp.values)}: {np.array2string(sp.values, precision=6)}  weights={np.round(w / w.sum(), 4)}")
    if mass:
        _report_growth(mass["tau_A"], [(f"lambda_{i}", value) for i, value in enumerate(sp.values)])
    _report_fold(op.fold)
    if conv:
        _report_convergence(conv)


def cmd_rwm(a):
    from . import load_equilibrium
    from .wall import resistive_wall

    eq = load_equilibrium(a.file)
    rw = resistive_wall(eq, _resolution(a), a.outer)
    print(f"resistive wall at s = {a.wall} of the vacuum region, conducting wall at s = {a.outer}; "
          f"{len(rw.mn)} harmonics, skew = {rw.skew:.2g}")
    print(f"lowest eigenvalue, wall perfectly conducting: {rw.ideal_wall[0]:+.6e}")
    print(f"lowest eigenvalue, wall removed:              {rw.no_wall[0]:+.6e}")
    mass = _mass(a, eq)
    if mass:
        _report_growth(mass["tau_A"], [("lambda_ideal_wall", rw.ideal_wall[0]), ("lambda_no_wall", rw.no_wall[0])],
                       a.mass_norm)
        _report_field(mass)
    if not rw.valid:
        print("unstable with the wall perfectly conducting: an ideal mode, the wall-time rates below do not apply")
    print(f"growing wall modes: {rw.unstable}")
    print("gamma mu0 sigma d [1/length]   dominant (m, n) on the wall")
    for i in range(min(a.show, len(rw.rates))):
        l = int(np.argmax(np.abs(rw.flux[:, i])))
        print(f"  {rw.rates[i]:+.6e}              ({rw.mn[l, 0]}, {rw.mn[l, 1]})")
    if a.out:
        np.savez_compressed(a.out, rates=rw.rates, flux=rw.flux, eta=rw.eta, ideal_wall=rw.ideal_wall,
                            no_wall=rw.no_wall, skew=rw.skew, mn=rw.mn, wall=a.wall, outer=a.outer, **mass)


def cmd_grad(a):
    from . import load_equilibrium
    from .sensitivity import value_and_grad

    eq = load_equilibrium(a.file)
    val, g = value_and_grad(eq, _resolution(a), a.index)
    mass = _mass(a, eq)
    np.savez_compressed(a.out, value=float(val), d_rz=np.asarray(g.rz), d_bc=np.asarray(g.bc), d_mu=np.asarray(g.mu),
                        m=eq.m_np, n=eq.n_np, **mass,
                        **(dict(d_pressure=np.asarray(g.pressure)) if "density" in mass else {}))
    print(f"lambda_{a.index}={float(val):.8g}  |d/drz|={float(np.linalg.norm(g.rz)):.3e} "
          f"|d/dbc|={float(np.linalg.norm(g.bc)):.3e} d/dmu={np.asarray(g.mu)}")
    if mass:
        _report_growth(mass["tau_A"], [(f"lambda_{a.index}", val)])


def cmd_run(a):
    from .inputfile import run

    for task, file in run(a.input).items():
        print(f"{task}: {file}")


def cmd_template(a):
    from .inputfile import write_template

    try:
        print(f"wrote {write_template(a.file)}")
    except FileExistsError as err:
        raise SystemExit(str(err))


def _parser():
    p = argparse.ArgumentParser(prog="mist2", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("spectrum", help="assemble the global interface Hessian and its spectrum")
    s.add_argument("file"), s.add_argument("out"), _add_res(s), s.set_defaults(fn=cmd_spectrum)
    s.add_argument("--blocks", action="store_true",
                   help="large windows: keep the Hessian in blocks, share the assembly among the MPI ranks of the "
                        "run (mpirun -np P mist2 spectrum ...; without an MPI launcher one process), count the "
                        "unstable modes and return the lowest --modes. The file holds the modes, not H and M")
    s.add_argument("--modes", type=_positive, default=6,
                   help="with --blocks: number of lowest modes (all, if the window has fewer); with --mass-norm "
                        "kinetic or exb: number of lowest eigenvalues printed with their gamma tau_A")
    s.add_argument("--progress", action="store_true", help="with --blocks: one line per call of the elements and rank")
    s.add_argument("--convergence", type=_positive, metavar="K",
                   help="test of the radial setting: assemble also at the next finer one (twice the annular elements, "
                        "axis order + 4) and print the K lowest eigenvalues of both with their relative change")

    s = sub.add_parser("rwm", help="free boundary: growth rates with a thin resistive wall at --wall")
    s.add_argument("file"), _add_res(s)
    s.add_argument("--outer", type=float, default=1.0,
                   help="perfectly conducting wall behind the resistive one (1 = computational boundary)")
    s.add_argument("--show", type=_positive, default=6, help="number of rates printed")
    s.add_argument("--out", help="optional .npz with rates and modes"), s.set_defaults(fn=cmd_rwm)

    s = sub.add_parser("grad", help="autodiff gradient of an eigenvalue w.r.t. the equilibrium data")
    s.add_argument("file"), s.add_argument("out"), _add_res(s), s.add_argument("--index", type=int, default=0)
    s.set_defaults(fn=cmd_grad)

    s = sub.add_parser("run", help="carry out the tasks of an input file (mist2.toml; see mist2 template)")
    s.add_argument("input", help="input file with the equilibrium, the window, the radial setting and the tasks")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("template", help="write a commented input file with every key at its default")
    s.add_argument("file", nargs="?", default="mist2.toml"), s.set_defaults(fn=cmd_template)
    return p


def main(argv=None):
    a = _parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
