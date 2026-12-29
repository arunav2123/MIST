"""Equilibrium tangents by the implicit function theorem, and SPECTRE equilibria as JAX functions.

SPECTRE determines the interface geometry x of a stepped-pressure equilibrium by least squares on the
real-space force residual of every interface (theta-zeta grid, stellarator-symmetric half),

    F(x, p) = [[B^2/2]](x) + pscale * [[pressure]],

where the field of every region is re-solved for the given x (Beltrami, with the Lconstraint conditions
fixing mu and the poloidal fluxes). With gamma = 0 the pressure is set by pscale alone, so
dF/dpscale = [[pressure]] exactly and x(p) = argmin |F(x, p)|^2. Differentiating the normal equations
J^T F = 0 at the minimizer,

    (J^T J + sum_i F_i H_i) dx/dp = -J^T dF/dp,        J = dF/dx  (SPECTRE's analytic Jacobian),

and dropping the curvature term (Gauss-Newton; F is the converged least-squares residual, ~1e-3 of the
pressure term) gives dx/dp = -J^+ dF/dp.

Weak directions. Sliding an interface along itself (reparametrizing its angles) changes F only through
discretization: with objective "freal" J has ~400 weak, >99% tangential singular directions
(sigma < 1e-3 sigma_max; NCSX cond ~ 3e6). The tangent used here is the exact Gauss-Newton derivative
-J^+ dF/dp of SPECTRE's discrete problem; no condensation or tangential penalty is added to it (a
tangential penalty changed the normal motion by 30-80%). In practice the least-squares valley along the
weak directions is so flat (curvature ~1e-8 of the strong directions, comparable to the neglected
F_i H_i terms) that neither SPECTRE's dogbox nor the corrector converges along it: independently converged
runs at the same pscale differ from the continuation branch by ~20% of a 0.1 step in normal surface
position. dlambda/dp is then the derivative along the smooth continuation branch (validated to 1e-3), and
eigenvalues that resolve low-m surface detail inherit an equilibrium-resolution uncertainty. Pinning the
parametrization in the equilibrium (SPECTRE objective "freal,len", or spectral condensation) removes the
valley; ``Family`` then uses that objective, whose gauge rows are part of the equilibrium residual only.
Condensation belongs to the equilibrium solver and never enters the stability matrix, which acts on the
normal displacement only (H eta = [[B.b]] + [[n.(B.grad)B]] eta).

The full state (interfaces, one-sided covariant field harmonics, mu) is a smooth function of x through one field solve; its derivative along dx is a central difference
with Richardson extrapolation (error estimate reported). Hence

    d eq/dp = (d state/dx) dx/dp + (d state/dp)_x,      (d state/dp)_x = pressure profile.

``equilibrium_fn`` wraps this as a JAX function pscale -> EquilibriumData with a custom JVP, so jax.jvp
and jax.grad of any stability quantity with respect to pscale run end to end: SPECTRE on the host CPU,
the stability operator on the accelerator. Away from a solved point the primal is found by continuation:
the IFT predictor x + dp dx/dp, then Gauss-Newton corrector steps with SPECTRE's Jacobian.
"""
from __future__ import annotations

import contextlib
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .io import EquilibriumData, from_arrays


def _import_spectre():
    try:
        from mpi4py import MPI  # noqa: F401  (OpenMPI must be loaded before SPECTRE's library)
        from spectre import SPECTRE
        from spectre.force_targets import freal_obj
        from spectre.utils import get_xinit_specwrap
    except ImportError as e:  # pragma: no cover
        raise ImportError("SPECTRE is required in this environment (see the installation section of the user guide)") from e
    return SPECTRE, freal_obj, get_xinit_specwrap


@dataclass
class Tangent:
    """d/dpscale of a converged equilibrium."""

    dx: np.ndarray  # SPECTRE interface vector (slot 0 unused)
    gauge: str  # "none": exact -J^+ dF/dp;  "tangential": penalized (diagnostic only)
    eq: EquilibriumData  # pytree tangent: d rz, d bc, d mu, d pressure
    linear_residual: float  # |J dx + dF/dp| / |dF/dp|  (least-squares consistency, ~ |F| / |dF/dp|)
    fd_error: float  # relative size of the O(h^2) term removed by Richardson extrapolation
    seconds: float


@dataclass
class Solution:
    pscale: float
    x: np.ndarray
    eq: EquilibriumData
    tangent: Tangent | None = None
    history: list = field(default_factory=list)  # corrector iterations: rms F, relative gradient, step


class Family:
    """SPECTRE equilibria in pscale around a converged run (host side, one MPI rank).

    ``toml`` is a converged SPECTRE input, e.g. ``runs/p1.00/ncsx_p1.00_opt.toml`` (its interfaces are the
    minimized ones). SPECTRE runs in a private work directory, so run directories are never touched.
    """

    def __init__(self, toml, workdir=None, verbose=False, step_damping=1e-3):
        self.step_damping = step_damping
        SPECTRE, freal_obj, get_xinit = _import_spectre()
        toml = Path(toml).resolve()
        self.workdir = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="mist_spectre_"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        shutil.copy(toml, self.workdir / toml.name)
        with contextlib.chdir(self.workdir):
            self.s = SPECTRE(toml.name, verbose=verbose)
        if self.s.comm.Get_size() != 1:
            raise RuntimeError("Family drives SPECTRE from one process: run it on a single MPI rank")
        mp, il = self.s.min_params, self.s.input_list_mod
        if mp.inface_repr != "fourier":
            raise NotImplementedError("only inface_repr = 'fourier' (identity interface DOFs)")
        if not bool(il.enforce_stell_sym):
            raise NotImplementedError("normal-gauge basis implemented for stellarator symmetry")
        if float(il.gamma) != 0.0:
            raise NotImplementedError("gamma != 0: pressure then depends on the region volumes")
        if bool(il.lfreebound):
            raise NotImplementedError("free boundary: the normal field on the computational boundary "
                                      "depends on the plasma, which this tangent does not include")
        # The run's own least-squares objective: "freal" (force only) or "freal,len" (force + SPECTRE's
        # chord-length targets, which pin the interface parametrization, i.e. the weak tangential
        # directions). Gauge-fixing rows are part of the equilibrium residual only; they do not depend on
        # pscale and never enter the stability operator.
        if mp.objective == "freal":
            self._f, self._jac = freal_obj(mp)
        elif mp.objective == "freal,len":
            from spectre.force_targets import freal_len_obj

            self._f, self._jac = freal_len_obj(mp, int(il.nfp))
        else:
            raise NotImplementedError(f"objective {mp.objective!r}")
        self.objective = mp.objective
        self.mvol = int(self.s.allglobal_mod.mvol)
        self.profile = np.array(il.pressure[: self.mvol], dtype=float)
        self.source = str(toml)
        x0 = np.array(get_xinit(self.s), dtype=float)
        p0 = float(il.pscale)
        self.base = Solution(p0, x0, self.state(x0, p0))
        self.solutions = {self._key(p0): self.base}

    # -- SPECTRE calls -------------------------------------------------------------------------------
    @staticmethod
    def _key(p):
        return round(float(p), 12)

    def _call(self, fn, *args):
        with contextlib.chdir(self.workdir):
            return fn(*args)

    def _set(self, p):
        self.s.input_list_mod.pscale = float(p)

    def residual(self, x, p):
        """Real-space force residual F(x, p) (SPECTRE's least-squares objective vector)."""
        self._set(p)
        return np.array(self._call(self._f, np.array(x, dtype=float, order="F"), self.s), dtype=float)

    def jacobian(self, x):
        """dF/dx (analytic, SPECTRE), without the unused slot 0."""
        J = self._call(self._jac, np.array(x, dtype=float, order="F"), self.s)
        return np.array(J[:, 1:], dtype=float)

    def state(self, x, p) -> EquilibriumData:
        """Equilibrium data for interfaces x: SPECTRE field solve with the Lconstraint conditions."""
        self._set(p)
        self._call(self.s.run, False, np.array(x, dtype=float, order="F"))
        ag, il = self.s.allglobal_mod, self.s.input_list_mod
        rz = np.stack([np.array(getattr(ag, k)).T for k in ("irbc", "irbs", "izbc", "izbs")], axis=-1)
        bc = np.stack([np.transpose(np.array(getattr(ag, k)), (2, 1, 0))
                       for k in ("btemn", "btomn", "bzemn", "bzomn")], axis=-1)
        meta = dict(path=self.source, pscale=float(p), gamma=0.0, force_err=float("nan"), source="spectre")
        return from_arrays(rz, bc, np.array(il.mu[: self.mvol]), p * self.profile, il.nfp,
                           np.array(ag.im), np.array(ag.in_), bool(il.lfreebound), meta)

    # -- gauge: tangential motion of the interfaces ---------------------------------------------------
    def tangential_operator(self, x, nt=32, nz=16):
        """T (rows, ngdof): x-displacement -> tangential displacement (R, phi, Z) of every interface on a grid."""
        from spectre.utils import infaces_unflatten

        key = np.asarray(x).tobytes()
        if getattr(self, "_T_key", None) == key:
            return self._T
        ag = self.s.allglobal_mod
        m, n, nfp = np.array(ag.im), np.array(ag.in_), int(self.s.input_list_mod.nfp)
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        ze = np.linspace(0, 2 * np.pi / nfp, nz, endpoint=False)
        ph = m[None, None, :] * th[:, None, None] - n[None, None, :] * ze[None, :, None]
        C, S = np.cos(ph).reshape(-1, len(m)), np.sin(ph).reshape(-1, len(m))
        r, z = infaces_unflatten(np.asarray(x, dtype=float), self.s, add_psifactor=True)
        nif, ng = r.shape[0], len(x) - 1
        # x -> (dR, dZ) harmonics is linear (psifactor scaling): columns from unit vectors
        basis = np.eye(ng + 1)[:, 1:]
        dr, dz = infaces_unflatten(basis.T, self.s, add_psifactor=True)  # (ng, nif, mn)
        rows = []
        for j in range(nif):
            R, Rt, Rz = C @ r[j], S @ (-m * r[j]), S @ (n * r[j])
            Zt, Zz = C @ (m * z[j]), C @ (-n * z[j])
            nrm = np.stack([-R * Zt, Zt * Rz - Rt * Zz, R * Rt])  # e_R, e_phi, e_Z of r_theta x r_zeta
            nrm /= np.linalg.norm(nrm, axis=0)
            dRg, dZg = C @ dr[:, j, :].T, S @ dz[:, j, :].T  # (grid, ng)
            dn = nrm[0][:, None] * dRg + nrm[2][:, None] * dZg
            rows += [dRg - nrm[0][:, None] * dn, -nrm[1][:, None] * dn, dZg - nrm[2][:, None] * dn]
        self._T_key, self._T = key, np.vstack(rows) / np.sqrt(len(th) * len(ze))
        return self._T

    def _gauged_lstsq(self, J, rhs, x, gauge):
        """min |J d - rhs|^2 (gauge "none": exact) or + mu^2 |T d|^2 ("tangential": damped corrector step)."""
        if gauge == "none":
            return np.concatenate([[0.0], np.linalg.lstsq(J, rhs, rcond=None)[0]])
        T = self.tangential_operator(x)
        mu = self.step_damping * np.linalg.norm(J, 2) / max(np.linalg.norm(T, 2), 1e-300)
        A = np.vstack([J, mu * T])
        b = np.concatenate([rhs, np.zeros(T.shape[0])])
        return np.concatenate([[0.0], np.linalg.lstsq(A, b, rcond=None)[0]])

    # -- implicit function theorem -------------------------------------------------------------------
    def tangent(self, sol: Solution | None = None, eps=1e-4, gauge="none") -> Tangent:
        """d eq/dpscale at a converged solution (default: the base run; ``refine`` it first).

        gauge "none" is the exact IFT derivative; "tangential" (penalized) is kept for diagnostics only.
        """
        sol = sol or self.base
        x, p = sol.x, sol.pscale
        t = time.time()
        F = self.residual(x, p)
        dF = self.residual(x, p + 1.0) - F  # exact: F is affine in pscale at fixed x (gamma = 0)
        J = self.jacobian(x)
        dx = self._gauged_lstsq(J, -dF, x, gauge)
        lin = float(np.linalg.norm(J @ dx[1:] + dF) / np.linalg.norm(dF))
        h = eps * max(np.abs(x).max(), 1.0) / np.abs(dx).max()

        def central(hh):
            plus, minus = self.state(x + hh * dx, p), self.state(x - hh * dx, p)
            return jax.tree_util.tree_map(lambda a, b: (np.asarray(a) - np.asarray(b)) / (2 * hh), plus, minus)

        d1, d2 = central(h), central(h / 2)
        d = jax.tree_util.tree_map(lambda a, b: (4 * b - a) / 3, d1, d2)
        err = max(float(np.abs(a - b).max() / max(np.abs(c).max(), 1e-300))
                  for a, b, c in zip(*(jax.tree_util.tree_leaves(z) for z in (d1, d2, d)))
                  if np.abs(c).max() > 0)
        d = jax.tree_util.tree_map(jnp.asarray, d).replace(pressure=jnp.asarray(self.profile))
        self.state(x, p)  # leave SPECTRE at the solution
        return Tangent(dx, gauge, d, lin, err, time.time() - t)

    def _correct(self, x, p, max_iter=12, gtol=1e-6, xtol=1e-10, ftol=1e-5, verbose=False):
        """Gauss-Newton on |F(x, p)|^2 with tangentially damped steps; returns (x, history).

        Stops when the relative gradient |J^T F| / (|J| |F|) < gtol, the step < xtol, or rms F changes by less
        than ftol (relative) in one step (the remaining motion is along the weak, tangential directions)."""
        F = self.residual(x, p)
        cost = 0.5 * F @ F
        hist = []
        for k in range(1, max_iter + 1):
            J = self.jacobian(x)
            g = float(np.linalg.norm(J.T @ F) / (np.linalg.norm(J, 2) * np.linalg.norm(F)))  # relative gradient
            hist.append(dict(it=k - 1, rms_F=float(np.sqrt(np.mean(F**2))), grad=g))
            if verbose:
                print(f"  corrector p={p:.4f} it {k - 1}: rms F {hist[-1]['rms_F']:.6e}  rel grad {g:.2e}")
            if g < gtol:
                break
            step = self._gauged_lstsq(J, -F, x, "tangential")
            a = 1.0
            while a >= 1 / 64:  # backtracking on the least-squares cost
                Fn = self.residual(x + a * step, p)
                if 0.5 * Fn @ Fn < cost:
                    break
                a /= 2
            else:
                break  # no decrease along the Gauss-Newton direction: converged to round-off
            cost_old = cost
            x, F, cost = x + a * step, Fn, 0.5 * Fn @ Fn
            hist[-1].update(step=float(a * np.linalg.norm(step) / np.linalg.norm(x)), damping=a)
            if hist[-1]["step"] < xtol or 1 - np.sqrt(cost / cost_old) < ftol:  # |F_new| / |F_old|
                break
        self.residual(x, p)
        return x, hist

    def refine(self, sol: Solution | None = None, **kw) -> Solution:
        """Converge a stored solution in the strong (physical) directions before taking its tangent.

        SPECTRE runs stopped by max_niter sit at |J^T F| ~ 1e-2..7e-2 (relative to sigma_max |F|); one or
        two Gauss-Newton steps reach ~1e-5. Motion along the weak, mostly tangential valley is not
        converged by this (nor by SPECTRE's dogbox) unless the objective pins the parametrization."""
        sol = sol or self.base
        x, hist = self._correct(sol.x, sol.pscale, **kw)
        new = Solution(sol.pscale, x, self.state(x, sol.pscale), history=hist)
        self.solutions[self._key(sol.pscale)] = new
        if sol is self.base:
            self.base = new
        return new

    def solve(self, p, start: Solution | None = None, verbose=False, **kw) -> Solution:
        """Equilibrium at pscale p by continuation: IFT predictor from ``start``, Gauss-Newton corrector."""
        start = start or self.nearest(p)
        if start.tangent is None:
            start.tangent = self.tangent(start)
        x, hist = self._correct(start.x + (p - start.pscale) * start.tangent.dx, p, verbose=verbose, **kw)
        sol = Solution(float(p), x, self.state(x, p), history=hist)
        self.solutions[self._key(p)] = sol
        return sol

    def write_h5(self, sol: Solution, path):
        """Write a solution with SPECTRE's own HDF5 writer (readable by ``load_equilibrium``)."""
        path = Path(path).resolve()
        name = f"mist_{abs(hash(path)) % 10**8}.h5"
        self._set(sol.pscale)
        self.s.allglobal_mod.filename_h5 = name
        self.s.input_list_mod.linitialize = 0
        self._call(self.s.run, True, np.array(sol.x, dtype=float, order="F"))
        shutil.move(self.workdir / name, path)
        self.s.allglobal_mod.filename_h5 = self.s.name + ".h5"
        return path

    def nearest(self, p) -> Solution:
        return min(self.solutions.values(), key=lambda s: abs(s.pscale - p))

    def at(self, p) -> Solution:
        """Solved equilibrium and its tangent at pscale p (cached)."""
        sol = self.solutions.get(self._key(p)) or self.solve(p)
        if sol.tangent is None:
            sol.tangent = self.tangent(sol)
        return sol


def _leaves(e: EquilibriumData):
    return tuple(np.asarray(v, dtype=np.float64) for v in (e.rz, e.bc, e.mu, e.pressure))


def equilibrium_fn(family: Family):
    """JAX function pscale -> EquilibriumData, differentiable by the implicit function theorem.

    Example (d lambda_min / d pscale, end to end)::

        eq_of = implicit.equilibrium_fn(implicit.Family("runs/p1.00/ncsx_p1.00_opt.toml"))
        lam = lambda p: mx.generalized_eigh(*(lambda o: (o.H, o.M))(mx.assemble(eq_of(p), res)))[0][0]
        jax.jvp(lam, (1.0,), (1.0,)),  jax.grad(lam)(1.0)
    """
    template = family.base.eq
    shapes = tuple(jax.ShapeDtypeStruct(v.shape, jnp.float64) for v in _leaves(template))

    def build(v):
        return template.replace(rz=v[0], bc=v[1], mu=v[2], pressure=v[3])

    def host_primal(p):
        return _leaves(family.at(float(p)).eq)

    def host_tangent(p):
        return _leaves(family.at(float(p)).tangent.eq)

    @jax.custom_jvp
    def eq_of(p):
        return build(jax.pure_callback(host_primal, shapes, p, vmap_method="sequential"))

    @eq_of.defjvp
    def _jvp(primals, tangents):
        (p,), (dp,) = primals, tangents
        t = jax.pure_callback(host_tangent, shapes, p, vmap_method="sequential")
        return eq_of(p), build(tuple(v * dp for v in t))

    return eq_of


def normal_displacement(eq: EquilibriumData, d_rz, nt=64, nz=32):
    """Normal component of an interface displacement on a grid: (interfaces, nt, nz).

    ``d_rz`` has the layout of ``eq.rz`` (e.g. a tangent's ``eq.rz``); stellarator-symmetric part only.
    Gauge (tangential) motion drops out, so this compares equilibrium tangents in different gauges.
    """
    rz, d_rz = np.asarray(eq.rz), np.asarray(d_rz)
    m, n = eq.m_np, eq.n_np
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    ze = np.linspace(0, 2 * np.pi / eq.nfp, nz, endpoint=False)
    ph = m[:, None, None] * th[None, :, None] - n[:, None, None] * ze[None, None, :]
    c, s = np.cos(ph), np.sin(ph)
    out = []
    for j in range(1, eq.regions):
        Rc, Zs = rz[j, :, 0], rz[j, :, 3]
        R = np.tensordot(Rc, c, 1)
        Rt, Rz = np.tensordot(-m * Rc, s, 1), np.tensordot(n * Rc, s, 1)
        Zt, Zz = np.tensordot(m * Zs, c, 1), np.tensordot(-n * Zs, c, 1)
        nrm = np.stack([-R * Zt, Zt * Rz - Rt * Zz, R * Rt])
        nrm /= np.linalg.norm(nrm, axis=0)
        out.append(np.tensordot(d_rz[j, :, 0], c, 1) * nrm[0] + np.tensordot(d_rz[j, :, 3], s, 1) * nrm[2])
    return np.array(out)


def save_tangent(t: Tangent, path):
    """Store a tangent (npz): the d eq leaves, dx and diagnostics."""
    np.savez(path, dx=t.dx, rz=np.asarray(t.eq.rz), bc=np.asarray(t.eq.bc), mu=np.asarray(t.eq.mu),
             pressure=np.asarray(t.eq.pressure), gauge=t.gauge, linear_residual=t.linear_residual,
             fd_error=t.fd_error, seconds=t.seconds)


def load_tangent(path, template: EquilibriumData) -> Tangent:
    """Read ``save_tangent`` output; ``template`` (the base equilibrium) supplies the static structure."""
    z = np.load(path)
    eq = template.replace(rz=jnp.asarray(z["rz"]), bc=jnp.asarray(z["bc"]), mu=jnp.asarray(z["mu"]),
                          pressure=jnp.asarray(z["pressure"]))
    return Tangent(z["dx"], str(z["gauge"]), eq, float(z["linear_residual"]), float(z["fd_error"]),
                   float(z["seconds"]))
