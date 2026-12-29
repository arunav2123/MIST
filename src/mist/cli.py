"""Command-line interface: ``mist <command> ...``."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _resolution(a):
    from .operator import Resolution

    return Resolution(
        m0=a.m0, n0=a.n0, band=a.band, steps=a.steps, grid=a.grid, cut=a.cut, wall=a.wall,
        m_range=tuple(a.m_range) if a.m_range else None, j_range=tuple(a.j_range) if a.j_range else None,
    )


def _add_res(p):
    p.add_argument("--m0", type=int, default=6)
    p.add_argument("--n0", type=int, default=-1, help="toroidal mode; sector is n0 mod Nfp (must be nonzero; any n0 != 0 if axisymmetric)")
    p.add_argument("--band", type=int, default=3)
    p.add_argument("--m-range", type=int, nargs=2, metavar=("MMIN", "MMAX"))
    p.add_argument("--j-range", type=int, nargs=2, metavar=("JMIN", "JMAX"), help="n = n0 + j*Nfp")
    p.add_argument("--steps", type=int, default=14)
    p.add_argument("--grid", type=int, default=48)
    p.add_argument("--cut", type=float, default=0.01)
    p.add_argument("--wall", type=float, default=1.0,
                   help="free boundary: conducting wall as radial coordinate of the vacuum region "
                        "(1 = computational boundary)")


def cmd_spectrum(a):
    from . import load_equilibrium, assemble, spectrum
    from .eig import interface_weights
    from .pressure import energy_split

    eq = load_equilibrium(a.file)
    res = _resolution(a)
    res.check(eq)
    if a.blocks:
        return _spectrum_blocks(a, eq, res)
    op = assemble(eq, res)
    sp = spectrum(op.H, op.M)
    v = sp.vectors[:, 0]
    split = energy_split(op, v)
    w = np.asarray(interface_weights(v, op.M, eq.regions - 1))
    np.savez_compressed(
        a.out, H=np.asarray(op.H), M=np.asarray(op.M), H_bend=np.asarray(op.H_bend), H_curv=np.asarray(op.H_curv),
        mn=op.mn, ritz=np.asarray(sp.values), vectors=np.asarray(sp.vectors), skew=float(sp.skew),
        raw_residual=float(sp.raw_residual), weights=w, pressure=np.asarray(eq.pressure),
    )
    print(
        f"interfaces={eq.regions - 1} dimension={op.H.shape[0]} force={eq.meta.get('force_err')} "
        f"minimum_Ritz={float(sp.values[0]):.8g} skew={float(sp.skew):.3g} raw_mode_residual={float(sp.raw_residual):.3g}"
    )
    print(f"lowest mode: bending={split['bending']:.6g} curvature={split['curvature']:.6g} weights={np.round(w, 4)}")


def _spectrum_blocks(a, eq, res):
    """Large windows: block assembly shared among the MPI ranks of the run, count of unstable modes, lowest modes."""
    import time

    from . import blocks

    comm = None
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD if MPI.COMM_WORLD.Get_size() > 1 else None
    except ImportError:
        pass
    t = time.perf_counter()
    op = blocks.assemble(eq, res, comm=comm, progress=a.progress)
    if op is None:  # not rank 0
        return
    t_assemble = time.perf_counter() - t
    red = blocks.reduce(op)
    negative = blocks.count_below(red, 0.0)
    sp = blocks.lowest(red, a.modes)
    v = sp.vectors[:, 0]
    Hv = blocks.apply(op, v)
    raw = float(np.linalg.norm(Hv - sp.values[0] * blocks.apply(op, v, "M")) / max(np.linalg.norm(Hv), 1e-300))
    w = np.real(v.conj() * blocks.apply(op, v, "M")).reshape(eq.regions - 1, -1).sum(1)
    skew = blocks.skew_ratio(op)
    np.savez_compressed(
        a.out, mn=op.mn, ritz=sp.values, vectors=sp.vectors, residual=sp.residual, negative=negative, skew=skew,
        raw_residual=raw, weights=w / w.sum(), pressure=np.asarray(eq.pressure), fold=op.fold,
    )
    ranks = 1 if comm is None else comm.Get_size()
    print(
        f"interfaces={eq.regions - 1} dimension={v.size} force={eq.meta.get('force_err')} ranks={ranks} "
        f"assembly={t_assemble:.1f}s unstable_modes={negative} minimum_Ritz={sp.values[0]:.8g} skew={skew:.3g} "
        f"raw_mode_residual={raw:.3g}"
    )
    print(f"lowest {len(sp.values)}: {np.array2string(sp.values, precision=6)}  weights={np.round(w / w.sum(), 4)}")


def cmd_rwm(a):
    from . import load_equilibrium
    from .wall import resistive_wall

    eq = load_equilibrium(a.file)
    rw = resistive_wall(eq, _resolution(a), a.outer)
    print(f"resistive wall at s = {a.wall} of the vacuum region, conducting wall at s = {a.outer}; "
          f"{len(rw.mn)} harmonics, skew = {rw.skew:.2g}")
    print(f"lowest eigenvalue, wall perfectly conducting: {rw.ideal_wall[0]:+.6e}")
    print(f"lowest eigenvalue, wall removed:              {rw.no_wall[0]:+.6e}")
    if not rw.valid:
        print("unstable with the wall perfectly conducting: an ideal mode, the wall-time rates below do not apply")
    print(f"growing wall modes: {rw.unstable}")
    print("gamma mu0 sigma d [1/length]   dominant (m, n) on the wall")
    for i in range(min(a.show, len(rw.rates))):
        l = int(np.argmax(np.abs(rw.flux[:, i])))
        print(f"  {rw.rates[i]:+.6e}              ({rw.mn[l, 0]}, {rw.mn[l, 1]})")
    if a.out:
        np.savez_compressed(a.out, rates=rw.rates, flux=rw.flux, eta=rw.eta, ideal_wall=rw.ideal_wall,
                            no_wall=rw.no_wall, skew=rw.skew, mn=rw.mn, wall=a.wall, outer=a.outer)


def cmd_cache(a):
    from . import cache

    if a.clear:
        print(f"removed {cache.clear()} files")
    d = cache.directory()
    files, size = cache.usage()
    print(f"compilation cache: {d if d else 'off'}" + (f"  ({files} files, {size / 1e6:.1f} MB)" if d else ""))


def cmd_symbol(a):
    from . import load_equilibrium
    from .symbol import symbol_on_grid

    eq = load_equilibrium(a.file)
    t, d, ar = symbol_on_grid(eq, [a.m, a.n], a.grid)
    np.savez_compressed(a.out, tension=np.asarray(t), normal_drive=np.asarray(d), area=np.asarray(ar), grid=a.grid,
                        k=[a.m, a.n])
    print("tension min/max per interface", np.asarray(t).min(1), np.asarray(t).max(1))


def cmd_packets(a):
    import jax.numpy as jnp

    from . import load_equilibrium
    from .packets import packet_spectrum

    eq = load_equilibrium(a.file)
    op = np.load(a.matrix)
    r = packet_spectrum(eq, jnp.asarray(op["H"]), jnp.asarray(op["M"]), op["mn"], a.carrier, a.center, a.side,
                        a.periods, a.grid, a.pitch)
    np.savez_compressed(a.out, periods=a.periods, nfp=eq.nfp, sector=op["mn"][0, 1] % eq.nfp,
                        **{k: np.asarray(v) for k, v in r._asdict().items()})
    print("packet Ritz minimum", float(r.values[0]), "full-space residual", float(r.raw_residual[0]),
          "capture range", float(r.captured.min()), float(r.captured.max()), "ordered", bool(r.ordered))


def cmd_rays(a):
    from . import load_equilibrium
    from .rays import trace

    eq = load_equilibrium(a.file)
    t, q, k, val = trace(eq, a.interface, a.q0, a.k0, a.t_end, a.nsteps)
    data = np.column_stack([t, q, k, val])
    np.savetxt(a.out, data, delimiter=",", header="ray_parameter,theta,zeta,k_theta,k_zeta,principal_stiffness",
               comments="")
    print("relative Hamiltonian drift", float(np.ptp(val) / abs(val[0])))


def cmd_scan(a):
    import jax.numpy as jnp

    from . import load_equilibrium
    from .packets import interface_scan

    eq = load_equilibrium(a.file)
    op = np.load(a.matrix)
    tflux = eq.meta.get("tflux")
    flux = np.asarray(tflux[: eq.regions]) / tflux[eq.regions - 1]
    if np.any(np.diff(np.r_[0, flux]) <= 0):
        raise ValueError("expected cumulative increasing normalized toroidal flux")
    out = interface_scan(eq, jnp.asarray(op["H"]), jnp.asarray(op["M"]), op["mn"], a.periods, a.nt, a.nz, a.grid,
                         a.carrier, a.side, a.pitch)
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    lam, res = np.asarray(out["stiffness"]), np.asarray(out["raw_residual"])
    M = op["M"]
    v = op["vectors"][:, 0]
    w = np.real(v.conj() * (M @ v)).reshape(eq.regions - 1, -1).sum(1)
    w /= w.sum()
    np.savez_compressed(folder / "scan.npz", theta=out["theta"], zeta=out["zeta"], normalized_flux=flux[:-1],
                        s=np.sqrt(flux[:-1]), stiffness=lam, raw_residual=res, global_weights=w,
                        global_lambda=op["ritz"][0], nfp=eq.nfp, sector=out["sector"], periods=a.periods,
                        carrier=a.carrier, side=a.side, ordered=np.asarray(out["ordered"]))
    with open(folder / "minima.csv", "w") as f:
        wr = csv.writer(f)
        wr.writerow("interface normalized_flux s stiffness_min theta_c_rad zeta_c_rad raw_residual global_weight".split())
        for j, v_ in enumerate(lam):
            t, z = np.unravel_index(v_.argmin(), v_.shape)
            wr.writerow([j + 1, flux[j], np.sqrt(flux[j]), v_[t, z], out["theta"][t], out["zeta"][z], res[j, t, z], w[j]])
    print("wrote", folder)


def cmd_pressure(a):
    from . import load_equilibrium
    from .pressure import force_balance, interface_beta

    eq = load_equilibrium(a.file)
    fb = force_balance(eq, a.grid)
    beta = interface_beta(eq, a.grid)
    print(f"regions={eq.regions} nfp={eq.nfp} pscale={eq.meta['pscale']} gamma={eq.meta['gamma']} ForceErr={eq.meta['force_err']:.3e}")
    print("p_i =", np.asarray(eq.pressure))
    print("local beta (inner, outer face) per region:\n", np.round(beta, 5))
    print(f"{'iface':>5} {'[[p]]':>12} {'<[[B2/2]]>':>12} {'rms[[p+B2/2]]':>14} {'rel':>9}")
    for j in range(eq.regions - 1):
        print(f"{j + 1:5d} {fb.pressure_jump[j]:12.4e} {fb.magnetic_jump_mean[j]:12.4e} {fb.residual_rms[j]:14.4e} {fb.relative_rms[j]:9.2e}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(beta=beta.tolist(), **{k: np.asarray(v).tolist() for k, v in fb._asdict().items()}), indent=1))


def cmd_grad(a):
    from . import load_equilibrium
    from .sensitivity import value_and_grad

    eq = load_equilibrium(a.file)
    res = _resolution(a)
    res.check(eq)
    val, g = value_and_grad(eq, res, a.index)
    np.savez_compressed(a.out, value=float(val), d_rz=np.asarray(g.rz), d_bc=np.asarray(g.bc), d_mu=np.asarray(g.mu),
                        m=eq.m_np, n=eq.n_np)
    print(f"lambda_{a.index}={float(val):.8g}  |d/drz|={float(np.linalg.norm(g.rz)):.3e} "
          f"|d/dbc|={float(np.linalg.norm(g.bc)):.3e} d/dmu={np.asarray(g.mu)}")


def cmd_ballooning(a):
    from . import load_equilibrium
    from .ballooning import m_scan

    eq = load_equilibrium(a.file)
    rows = []
    for j in a.interfaces or range(1, eq.regions):
        for t0 in a.theta0:
            lam, c = m_scan(eq, j, a.m, t0, a.zeta0, a.periods, a.points, not a.no_beltrami, a.neighbours,
                            not a.no_divergence)
            k = int(np.argmin(lam))
            rows.append([j, t0, *lam])
            print(f"interface {j} theta0={t0:.3f}: min lambda={lam[k]:.6g} at m={a.m[k]}  "
                  f"(D in [{float(c.drive.min()):+.3g}, {float(c.drive.max()):+.3g}])")
    if a.out:
        np.savetxt(a.out, np.array(rows), delimiter=",", comments="",
                   header="interface,theta0," + ",".join(f"m{m}" for m in a.m))


def cmd_mrxbalo(a):
    from .mrxbalo import run

    run(a.input, outdir=a.outdir, screen=not a.screen.upper().startswith("F"), beltrami=not a.no_beltrami,
        neighbours=a.neighbours, divergence=not a.no_divergence)


def main(argv=None):
    p = argparse.ArgumentParser(prog="mist", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("spectrum", help="assemble the global interface Hessian and its spectrum")
    s.add_argument("file"), s.add_argument("out"), _add_res(s), s.set_defaults(fn=cmd_spectrum)
    s.add_argument("--blocks", action="store_true",
                   help="large windows: keep the Hessian in blocks, share the assembly among the MPI ranks of the "
                        "run (mpirun -np P mist spectrum ...), count the unstable modes and return the lowest --modes")
    s.add_argument("--modes", type=int, default=6, help="with --blocks: number of lowest modes")
    s.add_argument("--progress", action="store_true", help="with --blocks: one line per radial piece and rank")

    s = sub.add_parser("rwm", help="free boundary: growth rates with a thin resistive wall at --wall")
    s.add_argument("file"), _add_res(s)
    s.add_argument("--outer", type=float, default=1.0,
                   help="perfectly conducting wall behind the resistive one (1 = computational boundary)")
    s.add_argument("--show", type=int, default=6, help="number of rates printed")
    s.add_argument("--out", help="optional .npz with rates and modes"), s.set_defaults(fn=cmd_rwm)

    s = sub.add_parser("cache", help="show (or --clear) the persistent compilation cache")
    s.add_argument("--clear", action="store_true"), s.set_defaults(fn=cmd_cache)

    s = sub.add_parser("symbol", help="leading short-wavelength symbol on every interface")
    s.add_argument("file"), s.add_argument("out")
    s.add_argument("--m", type=int, default=6), s.add_argument("--n", type=int, default=-1)
    s.add_argument("--grid", type=int, default=48), s.set_defaults(fn=cmd_symbol)

    s = sub.add_parser("packets", help="field-aligned packet Ritz values against a stored matrix")
    s.add_argument("file"), s.add_argument("matrix"), s.add_argument("out")
    s.add_argument("--carrier", type=int, default=6), s.add_argument("--center", type=float, default=0.0)
    s.add_argument("--side", choices=["minus", "plus"], default="minus")
    s.add_argument("--periods", type=int, default=1), s.add_argument("--grid", type=int, default=64)
    s.add_argument("--pitch", choices=["exact", "grid"], default="exact"), s.set_defaults(fn=cmd_packets)

    s = sub.add_parser("rays", help="Hamilton rays of the principal symbol (autodiff gradients)")
    s.add_argument("file"), s.add_argument("out"), s.add_argument("--interface", type=int, default=1)
    s.add_argument("--q0", type=float, nargs=2, default=[0.2, 0.1])
    s.add_argument("--k0", type=float, nargs=2, default=[36.0, -8.0])
    s.add_argument("--t-end", type=float, default=4.0), s.add_argument("--nsteps", type=int, default=160)
    s.set_defaults(fn=cmd_rays)

    s = sub.add_parser("scan", help="one-interface launch-angle Ritz scan")
    s.add_argument("file"), s.add_argument("matrix"), s.add_argument("out")
    s.add_argument("--periods", type=int, default=5), s.add_argument("--nt", type=int, default=24)
    s.add_argument("--nz", type=int, default=16), s.add_argument("--grid", type=int, default=64)
    s.add_argument("--carrier", type=int, default=6), s.add_argument("--side", choices=["minus", "plus"], default="minus")
    s.add_argument("--pitch", choices=["exact", "grid"], default="exact"), s.set_defaults(fn=cmd_scan)

    s = sub.add_parser("pressure", help="finite-pressure diagnostics: force balance and local beta")
    s.add_argument("file"), s.add_argument("--grid", type=int, default=48), s.add_argument("--json")
    s.set_defaults(fn=cmd_pressure)

    s = sub.add_parser("grad", help="autodiff gradient of an eigenvalue w.r.t. the equilibrium data")
    s.add_argument("file"), s.add_argument("out"), _add_res(s), s.add_argument("--index", type=int, default=0)
    s.set_defaults(fn=cmd_grad)

    s = sub.add_parser("ballooning", help="interface ballooning equation along field lines (m scan)")
    s.add_argument("file"), s.add_argument("--out")
    s.add_argument("--interfaces", type=int, nargs="+")
    s.add_argument("--m", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    s.add_argument("--theta0", type=float, nargs="+", default=[0.0])
    s.add_argument("--zeta0", type=float, default=0.0)
    s.add_argument("--periods", type=float, default=20.0), s.add_argument("--points", type=int, default=48)
    s.add_argument("--no-beltrami", action="store_true", help="drop the mu (parallel current) terms")
    s.add_argument("--no-divergence", action="store_true", help="drop div_s B from the perturbed normal field")
    s.add_argument("--neighbours", choices=["fixed", "far"], default="fixed",
                   help="fixed: neighbouring interfaces and wall held fixed; far: isolated interface")
    s.set_defaults(fn=cmd_ballooning)

    s = sub.add_parser("mrxbalo", help="MRxBalo: growth rates of the interface ballooning equation, in_mrxbalo -> mrxbalo_grate")
    s.add_argument("input", help="in_mrxbalo.<ext> file (nine lines)")
    s.add_argument("screen", nargs="?", default="T", help="F suppresses the screen table")
    s.add_argument("--outdir", default=".", help="directory of mrxbalo_grate.<ext>")
    s.add_argument("--no-beltrami", action="store_true"), s.add_argument("--no-divergence", action="store_true")
    s.add_argument("--neighbours", choices=["fixed", "far"], default="fixed")
    s.set_defaults(fn=cmd_mrxbalo)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
