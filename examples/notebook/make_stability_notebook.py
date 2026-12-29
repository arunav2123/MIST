import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Interface stability of a stepped-pressure equilibrium

This notebook takes one SPEC or SPECTRE equilibrium file (HDF5, toroidal geometry, fixed boundary) and
answers: **is it stable to MRxMHD modes, and if not, where and at which wavelength?**

| step | what it computes | section |
|---|---|---|
| 1 | equilibrium summary, force balance $[[p + B^2/2]] = 0$, local $\beta$ | 2 |
| 2 | rotational transform on both sides of every interface | 3 |
| 3 | local pressure–curvature drive $D = [[\mathbf{n}\cdot(\mathbf{B}\cdot\nabla)\mathbf{B}]]$ | 4 |
| 4 | interface ballooning equation: $\lambda(m)$ on every interface | 5 |
| 5 | global spectrum $H v = \lambda M v$ in a centred and a field-aligned Fourier window | 6 |
| 6 | summary table and a JSON file with all numbers | 7 |

**Reading $\lambda$.** $\lambda$ is the second variation of the energy per unit interface area ($\mu_0 = 1$
units, $B^2$/length). **$\lambda < 0$ means unstable.** It is not $\omega^2$ and not a growth rate.

**Where to run.** The calculation uses JAX in double precision and should run on a GPU. Two ways:

* batch (writes the executed notebook and its result files to `examples/notebook/reports/<name>/`):
  `MIST_EQ=path/to/equilibrium.h5 python -m nbconvert --to notebook --execute examples/notebook/stability.ipynb`
* interactive: start the Jupyter session on a machine with a GPU and pick the kernel of the environment in
  which MIST is installed.

Set the equilibrium in the next cell, or through the environment variable `MIST_EQ`. Result files are
written to the directory in `MIST_OUT` (default: the working directory)."""))

cells.append(code(r"""%matplotlib inline
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import mist as mx
from mist import ballooning, mrxbalo, geometry, pressure, symbol
from mist.fieldline import pitch_from_face

ROOT = Path(mx.__file__).resolve().parents[2]
START = Path.cwd()                      # a relative MIST_EQ is relative to this folder
if os.environ.get("MIST_OUT"):          # result files (json, in_mrxbalo, mrxbalo_grate) go here
    Path(os.environ["MIST_OUT"]).mkdir(parents=True, exist_ok=True)
    os.chdir(os.environ["MIST_OUT"])
device = jax.devices()[0]
print(f"MIST {mx.__version__}, jax {jax.__version__}, device {device}")
if device.platform != "gpu":
    print("WARNING: no GPU found. The global spectrum will be slow; run this on a GPU.")"""))

cells.append(md(r"""## 1. Settings

Only `EQ` has to be changed for a new equilibrium. The other values are sensible starting points;
Section 7 says which ones to raise if a result is flagged."""))

cells.append(code(r"""# --- equilibrium -------------------------------------------------------------------------------
EQ = (START / os.environ.get("MIST_EQ", str(ROOT / "examples/ncsx_finite_beta/runs/p1.00/ncsx_p1.00_refined.h5"))).resolve()
EQ_REL = os.path.relpath(EQ)   # as the result files name it: relative to the folder they are written to
INTERFACES = None            # 1-based interface numbers to analyse, or None for all

# --- ballooning equation (short wavelength, one interface at a time) ----------------------------
MS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]            # carrier poloidal mode numbers
THETA0 = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]               # field-line launch angles at ZETA0
ZETA0 = 0.0
PERIODS = 20.0               # length of the field line in field periods
POINTS = 48                  # points per field period

# --- MRxBalo table (growth rate per interface and field line; angles in degrees) ------------
MRXBALO_M = [32.0]             # poloidal mode number(s); with several, the most unstable is reported
MRXBALO_KW = 10                # helical wells: line half length = pi (2 k_w - 1) / (2 Nfp |iota|)
MRXBALO_THETA0 = [0.0, 90.0, 180.0, 270.0]
MRXBALO_ZETA0 = [0.0]          # degrees; half a field period is 180 / Nfp

# --- global spectrum (all interfaces coupled, moderate wavelength) ------------------------------
RUN_GLOBAL = True
N0 = -1                      # Floquet sector: n = N0 + j*Nfp; needs N0 % Nfp != 0
M_CENTRED, J_CENTRED = 8, 2  # centred window: m in [-M, M], j in [-J, J]
M_ALIGNED = (10, 38)         # field-aligned window: this range of m, n chosen from the transform
STEPS, GRID = 10, 48         # radial collocation steps per region, angular grid (raised if needed)
WALL = 1.0                   # free boundary only: conducting wall as radial coordinate of the vacuum region
                             # (1 = computational boundary of the equilibrium, smaller = closer to the plasma)
NMODES = 6                   # lowest modes to describe per window

MARGIN = 5e-4                # |lambda| below MARGIN * <B^2> is called marginal (equilibrium accuracy)
SAVE = True                  # write <equilibrium name>_stability.json in the working directory"""))

cells.append(md(r"""## 2. The equilibrium

Stability results are only as good as the equilibrium. The interface operator assumes
$[[p + B^2/2]] = 0$ on every interface, so the relative force-balance residual below should be small
(the NCSX example runs have $10^{-5}$–$10^{-4}$)."""))

cells.append(code(r"""eq = mx.load_equilibrium(str(EQ))
N = eq.regions - 1
IFS = list(INTERFACES) if INTERFACES else list(range(1, N + 1))
meta = eq.meta
print(Path(EQ).name)
print(f"  field periods Nfp = {eq.nfp},  regions = {eq.regions},  internal interfaces = {N},  "
      f"free boundary = {eq.free}")
print(f"  Fourier resolution of the equilibrium: m <= {eq.m_np.max()}, |n| <= {np.abs(eq.n_np).max()}")
print(f"  SPEC/SPECTRE force error = {meta.get('force_err', float('nan')):.3e},  pscale = {meta.get('pscale')}")

fb = pressure.force_balance(eq)
beta = pressure.interface_beta(eq)
p, mu = np.asarray(eq.pressure), np.asarray(eq.mu)
print("\n region      mu        pressure   beta (inner / outer face)")
for i in range(eq.regions):
    print(f"   {i:2d}    {mu[i]:+.4f}    {p[i]:.5f}    {beta[i, 0]:.4f} / {beta[i, 1]:.4f}")
print("\n interface   [[p]]       <[[B^2/2]]>   residual rms / <B^2/2>")
for j in range(N):
    print(f"   {j + 1:2d}      {fb.pressure_jump[j]:+.5f}    {fb.magnetic_jump_mean[j]:+.5f}      {fb.relative_rms[j]:.2e}")
if fb.relative_rms.max() > 1e-3:
    print("\nWARNING: force-balance residual above 1e-3 on at least one interface: the equilibrium may not be "
          "converged,\n         or its stored field harmonics are truncated. Results near zero are then not reliable.")"""))

cells.append(md(r"""## 3. Rotational transform

Each interface has two field-line systems, one from the region inside it ($-$) and one from the region
outside ($+$). Their transforms differ when the equilibrium has a jump in transform across the
interface. Here $\iota = \langle d\theta/d\zeta\rangle$ in the angles of the equilibrium file, so its sign
follows the file's conventions. A harmonic $e^{i(m\theta + n\zeta)}$ is field aligned when
$m\iota + n \approx 0$; this is used to place the field-aligned window in Section 6."""))

cells.append(code(r"""def rotational_transform(eq, region, side, periods=60, points=48):
    # mean d(theta)/d(zeta) of the one-sided field line through theta = 0, RK4 over `periods` field periods
    pitch = pitch_from_face(eq, region, side)
    h = 2 * np.pi / eq.nfp / points
    f = lambda t, z: pitch(t, jnp.full_like(t, z))

    def step(carry, _):
        th, z = carry
        k1 = f(th, z)
        k2 = f(th + h / 2 * k1, z + h / 2)
        k3 = f(th + h / 2 * k2, z + h / 2)
        k4 = f(th + h * k3, z + h)
        return (th + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), z + h), None

    (th, _), _ = jax.lax.scan(step, (jnp.zeros(1), 0.0), None, length=periods * points)
    return float(th[0]) / (periods * points * h)


iota = {j: (rotational_transform(eq, j - 1, 1), rotational_transform(eq, j, 0)) for j in IFS}
print(" interface    iota-       iota+      jump")
for j, (a, b) in iota.items():
    print(f"   {j:2d}      {a:+.4f}    {b:+.4f}    {b - a:+.4f}")"""))

cells.append(md(r"""## 4. Local drive

$D = [[\mathbf{n}\cdot(\mathbf{B}\cdot\nabla)\mathbf{B}]] = [[B^2\kappa_n]]$ is the only term of the
interface operator that can be negative without a current: a pressure jump together with unfavourable
normal curvature. Where the two fields are parallel, $D = -2[[p]]\kappa_n$. **$D < 0$ somewhere is
necessary for a pressure-driven instability, but not sufficient**: field-line bending and misalignment
have to be overcome, which the ballooning equation decides. $\min D$ is a lower bound on $\lambda$ at
short wavelength."""))

cells.append(code(r"""G = 64
th, ze = geometry.angle_grid(eq.nfp, G)
drive = {}
for j in IFS:
    D, sigma, kc, da = (np.asarray(x) for x in symbol.interchange_threshold(eq, j, th, ze))
    fm, fp = geometry.interface_faces(eq, j, th, ze)
    drive[j] = dict(D=D.reshape(G, G), D_min=float(D.min()), D_max=float(D.max()),
                    B2=float(np.average(np.asarray(fm.B2 + fp.B2) / 2, weights=da)),
                    D_mean=float(np.average(D, weights=da)), negative_area=float(np.average(D < 0, weights=da)))

vmax = max(max(abs(d["D_min"]), abs(d["D_max"])) for d in drive.values()) or 1.0
ncol = min(len(IFS), 4)
nrow = int(np.ceil(len(IFS) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.9 * nrow), sharex=True, sharey=True,
                         layout="constrained", squeeze=False)
zz = np.arange(G) / G
tt = np.arange(G) / G * 2 * np.pi
for ax in axes.ravel()[len(IFS):]:
    ax.axis("off")
for ax, j in zip(axes.ravel(), IFS):
    im = ax.pcolormesh(zz, tt, drive[j]["D"], cmap="RdBu", vmin=-vmax, vmax=vmax, shading="nearest")
    ax.set_title(f"interface {j}: min D = {drive[j]['D_min']:+.2e}", fontsize=10)
for ax in axes[-1]:
    ax.set_xlabel(r"$\zeta$ / field period")
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\theta$")
fig.colorbar(im, ax=axes, label="D   (red: destabilizing)", shrink=0.8)
plt.show()

print(" interface    <B^2>        min D        mean D     area with D < 0")
for j in IFS:
    d = drive[j]
    print(f"   {j:2d}      {d['B2']:.3e}   {d['D_min']:+.3e}   {d['D_mean']:+.3e}      {100 * d['negative_area']:.0f} %")"""))

cells.append(md(r"""## 5. Ballooning equation

For $\eta = A(\zeta)\,e^{im\alpha}$ on one interface ($\alpha$ the field-line label of the inner side),
`mist.ballooning` minimizes

$$
E[A] = \int d\zeta\, w\Big\{\frac{c_-|B_-^\zeta A' + s_-A|^2 + c_+|m g A - i(B_+^\zeta A' + s_+A)|^2}{m|\nabla\alpha|}
 + \Big(D + \frac{\mu_+\tau_+ g}{|\nabla\alpha|}\Big)|A|^2
 + \frac{\mu_+\tau_+B_+^\zeta - \mu_-\tau_-B_-^\zeta}{m|\nabla\alpha|}\,\mathrm{Im}(A^*A')\Big\}
$$

over $N[A] = \int d\zeta\, w|A|^2$ (user guide, Sections 3.7–3.8). The neighbouring interfaces are held
fixed. It is asymptotic in $m$: trust it for $m \gtrsim 10$ and use the global spectrum below that.

The scan runs every interface, every launch angle in `THETA0` and every $m$ in `MS`."""))

cells.append(code(r"""t0 = time.time()
M_CHECK = list(range(M_ALIGNED[0], M_ALIGNED[1] + 1, 4))    # the m of the field-aligned window, for Section 6
m_all = sorted(set(MS) | set(M_CHECK))
scan, check = {}, {}
for j in IFS:
    lam = np.array([ballooning.m_scan(eq, j, m_all, t, ZETA0, PERIODS, POINTS)[0] for t in THETA0])
    scan[j] = lam[:, [m_all.index(m) for m in MS]]
    check[j] = float(lam[:, [m_all.index(m) for m in M_CHECK]].min())
    k = np.unravel_index(scan[j].argmin(), scan[j].shape)
    print(f"interface {j}: min lambda = {scan[j].min():+.3e} at m = {MS[k[1]]}, theta0 = {THETA0[k[0]]:.2f}")
print(f"({time.time() - t0:.0f} s)")

fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
for j in IFS:
    ax.semilogx(MS, scan[j].min(0), "o-", ms=4, label=f"interface {j}")
ax.axhline(0, c="k", lw=0.8)
ax.set(xlabel="m", ylabel=r"$\lambda$  (minimum over launch angles)", title="Interface ballooning equation")
ax.legend(fontsize=8, ncol=2)
plt.show()"""))

cells.append(md(r"""### The most unstable ballooning mode

The envelope $|A|$ should sit where $D$ is negative, should have decayed before the ends of the line
(otherwise raise `PERIODS`), and should span enough grid points (otherwise raise `POINTS`; the mode gets
narrower as $m$ grows)."""))

cells.append(code(r"""jb = min(IFS, key=lambda j: scan[j].min())
kb = np.unravel_index(scan[jb].argmin(), scan[jb].shape)
mb, tb = float(MS[kb[1]]), float(THETA0[kb[0]])
r = ballooning.solve(eq, jb, mb, theta0=tb, zeta0=ZETA0, periods=PERIODS, points_per_period=POINTS)
c = r.coefficients
zeta = np.asarray(c.zeta) * eq.nfp / (2 * np.pi)
A2 = np.abs(np.asarray(r.envelope)) ** 2
wgt = np.asarray(c.w) * A2
n_edge = max(len(zeta) // 50, 1)                       # outer 2 % of the line at each end
end_fraction = float((wgt[:n_edge].sum() + wgt[-n_edge:].sum()) / wgt.sum())
half_width_points = int((A2 > A2.max() / 2).sum())     # nodes where |A|^2 exceeds half its maximum

fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
ax.plot(zeta, np.asarray(c.drive), c="C1", lw=1)
ax.axhline(0, c="k", lw=0.6)
ax.set(xlabel=r"$\zeta$ / field period along the line", ylabel="D", title=f"interface {jb}, m = {mb:.0f}, "
       rf"$\theta_0$ = {tb:.2f}:  $\lambda$ = {float(r.values[0]):+.3e}")
ax2 = ax.twinx()
ax2.fill_between(zeta, np.sqrt(A2 / A2.max()), color="C0", alpha=0.35, lw=0)
ax2.set_ylabel("|A| (normalized)")
plt.show()
print(f"fraction of the mode in the outer 2 % of the line: {end_fraction:.1e}"
      + ("   <- touches the end of the line: raise PERIODS" if end_fraction > 0.01 else ""))
print(f"grid points across the half-maximum of |A|^2: {half_width_points}"
      + ("   <- under-resolved: raise POINTS" if half_width_points < 8 else ""))"""))

cells.append(md(r"""### MRxBalo table

The same equation reported by MRxBalo as one **growth rate** per
interface for every starting point $(\zeta_0, \theta_0)$ of the field line, at the mode numbers `MRXBALO_M`.
The files `in_mrxbalo.<name>` and `mrxbalo_grate.<name>` are written here.

* `GR. RATE` sign convention: **positive = unstable** ($+\sqrt{-\omega^2\tau_A^2}$), negative =
  stable ($-\sqrt{\omega^2\tau_A^2}$).
* The growth rate needs an inertia, which MRxMHD does not have: incompressible fluid of uniform density on
  both sides of the interface and $\tau_A = R_0\sqrt{\mu_0\rho}/B_0$ are assumed. Its sign is the sign of
  the energy; its size depends on $m$ (a sharp interface has no $m\to\infty$ limit of the growth rate).
* `IT`, `POINTS`, `OK?`: Richardson extrapolation along the line. `LAMBDA` is the stiffness per
  unit area of the same mode family (the quantity plotted above)."""))

cells.append(code(r"""tag = Path(EQ).stem
mrxbalo.write_input(f"in_mrxbalo.{tag}", mrxbalo.MRxBaloInput(equilibrium=EQ_REL, k_w=MRXBALO_KW, kth=1, m=MRXBALO_M,
                                                     zeta0=MRXBALO_ZETA0, theta0=MRXBALO_THETA0, surfaces=IFS))
mrxbalo_out = mrxbalo.run(f"in_mrxbalo.{tag}", outdir=".", base=".")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for z0 in MRXBALO_ZETA0:
    for t0 in MRXBALO_THETA0:
        pts = [(c["s"], c["grate"]) for c in mrxbalo_out["rows"] if c["zeta0"] == z0 % 360 and c["theta0"] == t0 % 360]
        ax.plot(*zip(*pts), "o-", ms=4, label=rf"$\zeta_0$={z0:g}°, $\theta_0$={t0:g}°")
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("normalized toroidal flux s of the interface")
ax.set_ylabel(r"growth rate $\gamma\tau_A$  (> 0 unstable)")
ax.set_title(f"MRxBalo growth rate, m = {MRXBALO_M}")
ax.legend(fontsize=7, ncol=2)
plt.show()"""))

cells.append(md(r"""## 6. Global spectrum

`mx.assemble` builds the interface operator with all interfaces coupled, in a window of harmonics
$e^{i(m\theta + n\zeta)}$, $n = N_0 + jN_{fp}$. Two windows are used:

* **centred**: $|m| \le$ `M_CENTRED`, the long-wavelength modes;
* **field aligned**: $m$ in `M_ALIGNED` with $n \approx -\iota m$, where the short-wavelength modes of
  Section 5 live. In this range of $m$ it should agree with the ballooning equation.

Checks printed for every window (see the user guide, Section 6):

* `raw residual`: below about 0.3 the lowest eigenpair is resolved; near 1 its sign is not reliable.
* `edge`: fraction of a mode in the highest or lowest $m$ of the window. Above about 0.1–0.2 the window
  cuts the mode off; widen it.
* a window eigenvalue is not a rigorous bound: repeat with a wider window before quoting it.

The last plot compares, interface by interface, the lowest global mode that sits on that interface and is
not at the window edge with the ballooning minimum over the same range of $m$. The two methods are
independent (coupled Fourier operator against a one-dimensional equation with fixed neighbours); they
sample different field lines, so agreement to within the spread between launch angles is what to expect."""))

cells.append(code(r"""def make_resolution(m_range, j_range):
    # angular grid large enough for the window and for the equilibrium harmonics
    need = 2 * max(m_range[1] - m_range[0], j_range[1] - j_range[0]) + 2
    grid = max(GRID, need, eq.min_grid())
    return mx.Resolution(n0=N0, steps=STEPS, grid=grid + grid % 2, m_range=tuple(m_range), j_range=tuple(j_range),
                         wall=WALL if eq.free else 1.0)


def window(res, nmodes=NMODES):
    t = time.time()
    op = mx.assemble(eq, res)
    sp = mx.spectrum(op.H, op.M)
    L = len(op.mn)
    mm = op.mn[:, 0]
    at_edge = (mm == mm.min()) | (mm == mm.max())
    modes = []
    for k in range(min(nmodes, len(sp.values))):
        v = sp.vectors[:, k]
        amp = (np.abs(np.asarray(v)) ** 2).reshape(N, L).sum(0)
        wj = np.asarray(mx.interface_weights(v, op.M, N))
        split = pressure.energy_split(op, v)
        modes.append(dict(value=float(sp.values[k]), interface=int(wj.argmax()) + 1, weight=float(wj.max()),
                          dominant_mn=op.mn[int(amp.argmax())].tolist(), edge=float(amp[at_edge].sum() / amp.sum()),
                          magnetic=split["bending"], curvature=split["curvature"]))
    # lowest mode that sits on each interface (> 50 % of its weight) and not at the window edge (< 20 %)
    clean = {}
    for k in range(min(60, len(sp.values))):
        v = sp.vectors[:, k]
        amp = (np.abs(np.asarray(v)) ** 2).reshape(N, L).sum(0)
        wj = np.asarray(mx.interface_weights(v, op.M, N))
        j = int(wj.argmax()) + 1
        if j not in clean and wj.max() > 0.5 and amp[at_edge].sum() / amp.sum() < 0.2:
            clean[j] = float(sp.values[k])
    return dict(m_range=list(res.m_range), j_range=list(res.j_range), grid=res.grid, harmonics=L,
                values=np.asarray(sp.values).tolist(), skew=float(sp.skew), raw_residual=float(sp.raw_residual),
                modes=modes, lowest_clean_mode_per_interface=clean, seconds=time.time() - t)


def report(name, w):
    print(f"\n{name} window: m {w['m_range'][0]}..{w['m_range'][1]}, n = {N0} + {eq.nfp}*j with j "
          f"{w['j_range'][0]}..{w['j_range'][1]}  ({w['harmonics']} harmonics x {N} interfaces, grid {w['grid']}, "
          f"{w['seconds']:.0f} s)")
    print(f"  skew {w['skew']:.1e}   raw residual of the lowest mode {w['raw_residual']:.2f}"
          + ("   <- not resolved" if w["raw_residual"] > 0.5 else ""))
    print("   lambda       interface (weight)   dominant (m, n)   edge    magnetic    curvature")
    for m_ in w["modes"]:
        print(f"  {m_['value']:+.3e}     {m_['interface']} ({m_['weight']:.2f})        "
              f"({m_['dominant_mn'][0]:3d},{m_['dominant_mn'][1]:4d})      {m_['edge']:.2f}   "
              f"{m_['magnetic']:+.3e}  {m_['curvature']:+.3e}" + ("   <- at window edge" if m_["edge"] > 0.2 else ""))


windows = {}
skip = None
if not RUN_GLOBAL:
    skip = "RUN_GLOBAL is False"
elif N0 % eq.nfp == 0 and not (eq.axisymmetric and N0 != 0 and J_CENTRED == 0):
    skip = (f"N0 = {N0} is a multiple of Nfp = {eq.nfp} (the field-period-preserving sector is not implemented; "
            "an axisymmetric equilibrium needs N0 != 0 and the J_* settings equal to 0)")
if skip:
    print("global spectrum skipped:", skip)
else:
    windows["centred"] = window(make_resolution((-M_CENTRED, M_CENTRED), (-J_CENTRED, J_CENTRED)))
    report("centred", windows["centred"])
    # field-aligned window: n = -iota*m for every transform found on the selected interfaces
    io = np.array([x for pair in iota.values() for x in pair])
    n_res = np.array([-i * m for i in (io.min(), io.max()) for m in M_ALIGNED])
    j_lo, j_hi = int(np.floor((n_res.min() - N0) / eq.nfp)), int(np.ceil((n_res.max() - N0) / eq.nfp))
    windows["aligned"] = window(make_resolution(M_ALIGNED, (j_lo, j_hi)))
    report("field-aligned", windows["aligned"])"""))

cells.append(code(r"""if windows:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for name, w in windows.items():
        ax[0].plot(np.arange(1, 31), w["values"][:30], "o-", ms=4, label=f"{name} window")
    ax[0].axhline(0, c="k", lw=0.8)
    ax[0].set(xlabel="mode number", ylabel=r"$\lambda$", title="Lowest 30 global eigenvalues")
    ax[0].legend(fontsize=8)
    # per interface: ballooning minimum over the m of the field-aligned window against the lowest global
    # mode on that interface that is not at the window edge (missing bar: no such mode among the lowest 60)
    x = np.arange(len(IFS))
    cl = windows["aligned"]["lowest_clean_mode_per_interface"]
    b1 = ax[1].bar(x - 0.2, [check[j] for j in IFS], 0.4)
    b2 = ax[1].bar(x + 0.2, [cl.get(j, np.nan) for j in IFS], 0.4)
    ax[1].axhline(0, c="k", lw=0.8)
    ax[1].set(xticks=x, xticklabels=[str(j) for j in IFS], xlabel="interface", ylabel=r"$\lambda$",
              title=f"m = {M_ALIGNED[0]}..{M_ALIGNED[1]}: two independent methods")
    fig.legend([b1, b2], ["ballooning equation", "global spectrum, field-aligned window"], loc="outside lower right",
               ncol=2, fontsize=8)
    plt.show()"""))

cells.append(md(r"""## 7. Summary

**How to read it**

* An interface is called **UNSTABLE** when its lowest ballooning eigenvalue is below
  $-$`MARGIN`$\,\langle B^2\rangle$, and *marginal* when it is negative but above that. The margin stands for
  the equilibrium's own accuracy: the zero-pressure NCSX case gives $\lambda/\langle B^2\rangle \approx -3\times10^{-4}$
  although nothing drives it.
* If the minimum sits at the largest $m$ of `MS`, $\lambda$ may still be falling: extend `MS` and raise
  `POINTS` (the mode gets narrower as $m$ grows).
* If the global windows are flagged (`raw residual` near 1, modes at the window edge), widen
  `M_CENTRED` / `M_ALIGNED` or increase `GRID` and `STEPS` before using their numbers.
* The ballooning equation holds the neighbouring interfaces fixed; the global spectrum does not. Where
  both are resolved and agree, the result is solid."""))

cells.append(code(r"""rows = []
print(" interface    [[p]]       iota-     iota+      min D      ballooning min  (m, theta0)   lambda/<B^2>   verdict")
for j in IFS:
    lam = scan[j]
    k = np.unravel_index(lam.argmin(), lam.shape)
    at_top = MS[k[1]] == max(MS)
    rel = float(lam.min()) / drive[j]["B2"]
    verdict = "stable" if rel >= 0 else ("marginal" if rel > -MARGIN else "UNSTABLE")
    rows.append(dict(interface=j, pressure_jump=float(fb.pressure_jump[j - 1]), iota_minus=iota[j][0], iota_plus=iota[j][1],
                     B2_mean=drive[j]["B2"], D_min=drive[j]["D_min"], D_negative_area=drive[j]["negative_area"],
                     ballooning_min=float(lam.min()), ballooning_m=int(MS[k[1]]), ballooning_theta0=float(THETA0[k[0]]),
                     ballooning_min_over_B2=rel, minimum_at_largest_m=bool(at_top), ballooning=lam.tolist(),
                     ballooning_min_in_aligned_window=check[j], verdict=verdict))
    print(f"   {j:2d}     {fb.pressure_jump[j - 1]:+.3e}   {iota[j][0]:+.4f}   {iota[j][1]:+.4f}   {drive[j]['D_min']:+.3e}    "
          f"{lam.min():+.3e}  ({MS[k[1]]:4d}, {THETA0[k[0]]:.2f})" + ("*" if at_top else " ") + f"   {rel:+.2e}     {verdict}")
if any(r_["minimum_at_largest_m"] for r_ in rows):
    print(" * minimum at the largest m scanned: lambda may still be falling with m")

worst = min(rows, key=lambda r_: r_["ballooning_min_over_B2"])
print(f"\nBallooning: lowest lambda = {worst['ballooning_min']:+.3e} on interface {worst['interface']} "
      f"(m = {worst['ballooning_m']}).")
for name, w in windows.items():
    flag = "" if w["raw_residual"] < 0.5 else "  [lowest mode not resolved: raw residual %.2f]" % w["raw_residual"]
    cl = w["lowest_clean_mode_per_interface"]
    best = min(cl.values()) if cl else float("nan")
    print(f"Global, {name} window: lowest lambda = {w['values'][0]:+.3e}, lowest mode away from the window edge = {best:+.3e}{flag}")
unstable = [r_["interface"] for r_ in rows if r_["verdict"] == "UNSTABLE"]
marginal = [r_["interface"] for r_ in rows if r_["verdict"] == "marginal"]
print("\nVERDICT:", f"unstable on interface(s) {unstable}" if unstable else
      "no interface is unstable beyond the marginal level in this scan",
      f"(marginal: {marginal})" if marginal else "")

if SAVE:
    out = Path(Path(EQ).stem + "_stability.json")
    out.write_text(json.dumps(dict(
        equilibrium=EQ_REL, mist=mx.__version__, nfp=eq.nfp, regions=eq.regions, mu=mu.tolist(), pressure=p.tolist(),
        force_balance_relative_rms=fb.relative_rms.tolist(),
        settings=dict(MS=MS, THETA0=list(map(float, THETA0)), ZETA0=ZETA0, PERIODS=PERIODS, POINTS=POINTS, N0=N0, MARGIN=MARGIN,
                      M_CENTRED=M_CENTRED, J_CENTRED=J_CENTRED, M_ALIGNED=list(M_ALIGNED), STEPS=STEPS, GRID=GRID),
        interfaces=rows, most_unstable_ballooning=dict(interface=jb, m=mb, theta0=tb, value=float(r.values[0]),
                                                      end_fraction=end_fraction, half_width_points=half_width_points),
        mrxbalo=dict(m=MRXBALO_M, k_w=MRXBALO_KW, R0=mrxbalo_out["R0"], B0=mrxbalo_out["B0"], rows=mrxbalo_out["rows"]),
        global_windows=windows), indent=1))
    print("wrote", out.name)"""))

nb = nbf.v4.new_notebook(cells=cells, metadata=dict(
    kernelspec=dict(display_name="Python 3 (MIST .venv)", language="python", name="python3"),
    language_info=dict(name="python")))
nbf.validate(nb)
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells")
