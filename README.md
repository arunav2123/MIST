# MIST

MIST (**M**RxMHD **I**nterface **ST**ability) computes the linear MHD stability of stepped-pressure,
multi-region relaxed MHD (MRxMHD) equilibria. It builds the Hessian of the second variation of the MRxMHD
energy for [SPEC][spec] and [SPECTRE][spectre] equilibria and solves for its spectrum, which contains the
global MHD modes of the equilibrium: ideal modes carried by the interfaces and tearing modes resonant
inside the relaxed volumes. It is written in Python and [JAX][jax]. Key design principles:

- **MRxMHD energy principle**: the operator is the fixed-helicity, fixed-flux Hessian of the MRxMHD
  energy with respect to the normal displacement of the interfaces, so no spectral condensation enters.
  The interfaces are ideal, the field inside each volume is free to reconnect, and the eigenvalue λ is
  the energy curvature per unit interface area (λ < 0 is unstable).
- **Global and local**: one code gives the global ideal and tearing eigenmodes in a Fourier window and,
  with MRxBalo, the short-wavelength ballooning limit along field lines that a truncated window cannot
  reach.
- **Fast and differentiable**: `jax.jit` on CPU and GPU, exact eigenvalue gradients with `jax.grad` and
  `jax.jvp`, and total derivatives through the SPECTRE equilibrium by the implicit function theorem.

Derivations, numerics, options and worked examples are in the [user guide][guide].

## Physics and numerics

- **Global MHD stability**
  - Interface Hessian `H` on the area matrix `M` in one Floquet sector ν = n mod Nfp ≠ 0, split into
    field-line bending and the normal-gradient (curvature) term that carries the finite-pressure drive.
  - Perturbed Beltrami field solved per region by Fourier convolution in the angles and 4th-order
    collocation in radius; regions are `vmap`ped.
  - **MIST 2.0** (`mist2`): the same Hessian with the region problem solved by Galerkin spectral
    elements in radius, an element regular at the coordinate axis, and real symmetric matrices, for
    stellarator-symmetric equilibria. `mist2.assemble_sine` and `mist2.assemble_cosine` add the sector ν = 0;
    the cosines change the region volumes, at conserved fluxes, helicity and p V^γ.
- **Short wavelength**
  - Interface ballooning equation along field lines, with the parallel-current (Beltrami) term, surface
    divergence and neighbouring interfaces, and the local interchange threshold.
  - **MRxBalo**: one growth rate per interface and field line, Richardson-extrapolated along the line.
  - Local symbol, field-aligned wave packets over several field periods, and Hamilton rays.
- **Equilibrium diagnostics and derivatives**
  - Force balance [[p + B²/2]] and local β on every interface.
  - Gradients of eigenvalues with respect to interface shapes, field harmonics and μ.
  - dλ/dp through the equilibrium: implicit-function-theorem tangent of the SPECTRE solution, wrapped as
    a JAX function with a custom JVP.
- **Scope**
  - Fixed-boundary and free-boundary equilibria. Free boundary: the vacuum region is included up to a
    perfectly conducting wall on, or inside, the computational boundary; there is no no-wall model.
  - Resistive wall: a thin wall of finite conductivity inside the vacuum region, giving the growth or
    decay rates of the wall modes in units of the wall time (`mist rwm`).
  - The sector ν = 0, the modes that keep the field periodicity, is computed by `mist2` only
    (`assemble_sine`, `assemble_cosine`); in an axisymmetric equilibrium every n ≠ 0 is in reach of both.
  - λ is a static energy curvature, not ω²: its sign decides stability, and a tearing growth rate would
    need resistive layer physics that MRxMHD does not contain. MRxBalo growth rates assume an incompressible fluid of uniform
    density, so their sign is physical and their size is a diagnostic.

## Installation

MIST requires Python 3.10 or newer. Install from a source checkout into a virtual environment:

```shell
git clone https://github.com/arunav2123/MIST.git
cd MIST
python -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/pip install -e ".[gpu]"           # optional: CUDA build of JAX for NVIDIA GPUs
.venv/bin/pip install -e ".[mpi]"           # optional: mpi4py, to share large windows among MPI ranks
```

Reading SPEC or SPECTRE output needs nothing else. Derivatives through the equilibrium (`mist.implicit`)
need a SPECTRE build in the same environment; see the installation section of the [user guide][guide].

## Quickstart

### Command line

```shell
mist pressure   EQ.h5                                   # force balance and local beta
mist spectrum   EQ.h5 matrix.npz --n0 -1 --m-range -8 8 --j-range -2 2 --steps 10
mist rwm        EQ.h5 --wall 0.5 --n0 1 --m-range -6 6  # free boundary: resistive wall modes
mist ballooning EQ.h5 --theta0 0 3.1416 --periods 20    # m scan on every interface
mist mrxbalo    in_mrxbalo.EXT                          # growth rates -> mrxbalo_grate.EXT
```

`mist -h` lists all commands (`symbol`, `packets`, `scan`, `rays`, `grad`, ...). An MRxBalo input file is
nine lines: equilibrium, field-line length, mode numbers, starting angles and interfaces; see
[examples/mrxbalo](examples/mrxbalo).

### Python API

```python
import mist as mx
from mist import pressure, sensitivity

eq  = mx.load_equilibrium("EQ.h5")                       # SPEC or SPECTRE HDF5
res = mx.Resolution(n0=-1, steps=10, grid=48, m_range=(-8, 8), j_range=(-2, 2))
res.check(eq)                                            # sector, aliasing and boundary guards
op  = mx.assemble(eq, res)                               # H, M, H_bend, H_curv
sp  = mx.spectrum(op.H, op.M)                            # eigenvalues and eigenvectors

pressure.force_balance(eq)                               # [[p + B^2/2]] on every interface
lam, grad = sensitivity.value_and_grad(eq, res)          # d lambda_min / d (shapes, field, mu)
```

### MIST 2.0: spectral elements (`mist2`)

`mist2` is installed with MIST and assembles the same Hessian with the region problem solved by Galerkin
spectral elements in radius instead of collocation: a few elements of high order per region, an element
regular at the coordinate axis in place of the conducting core, and real arithmetic. Its `H` is real
symmetric and equals the Hermitian part of MIST's `H`, so `skew` is zero. The equilibrium must be
stellarator symmetric. Equilibrium, window, eigen-solver and the layout of `H` and `M` are those of `mist`;
`steps` and `cut` are replaced by the order and the number of elements.

```python
import mist2

eq   = mist2.load_equilibrium("EQ.h5")
res  = mist2.Resolution(n0=-1, grid=48, m_range=(-8, 8), j_range=(-2, 2))  # 2 elements of order 6
op   = mist2.assemble(eq, res)                           # real symmetric H, M; checks res first
sp   = mist2.spectrum(op.H, op.M)                        # eigenvalues and eigenvectors
conv = mist2.convergence(eq, res, k=4)                   # change at the next finer radial setting
```

In the 45 cases of [examples/mist2](examples/mist2) (the SPEC benchmark and the windows and walls of the
free-boundary and NCSX examples below) both codes find the same number of unstable modes, and `mist2` at its default takes 0.81 to 1.20 times the time
of MIST's default. In windows with |m| ≤ 10 its `H` is one to four orders of magnitude closer to MIST at
112 radial steps than MIST's default is; windows with larger |m| need more elements (`res.rule(eq)`), and
`mist2.convergence` tests the setting. Derivatives (`mist2.sensitivity`), mode fields
(`mist2.mode_fields`), the resistive wall (`mist2.resistive_wall`), the block route under MPI
(`mist2.blocks`) and the commands `mist2 spectrum`, `mist2 rwm` and `mist2 grad` follow their counterparts
in `mist`. `Resolution(mass_norm=...)` chooses the matrix `M`: `"area"` (default, the area matrix of the
interfaces), `"kinetic"` (incompressible fluid in the plasma regions) or `"exb"` (mass moving with the E×B
drift); with the last two an eigenvalue is ω² of that model and `sqrt(-λ) * mist2.alfven_time(eq)` is γτ_A.
Their density is 1 in every plasma region, or with `density="pressure"` the stepped pressure over that of the
axis region, ρ_v = p_v / p_0 (isothermal closure; τ_A is then the Alfvén time at the density of the axis):

```python
res = mist2.Resolution(n0=1, m_range=(-10, 10), j_range=(0, 0), grid=64,
                       mass_norm="kinetic", density="pressure")
op  = mist2.assemble(eq, res)
lam = mist2.spectrum(op.H, op.M).values                  # omega^2 mu0 rho_0
```

A run can also be kept in one input file, as with SPECTRE. `mist2 template` writes a commented `mist2.toml` with
every key at its default, and `mist2 run mist2.toml` carries out its tasks (`spectrum`, `rwm`, `grad`, and the
interface ballooning equation as `ballooning` and `mrxbalo`). [examples/mist2](examples/mist2) has input files for the
tokamak, the W7-X-like field and NCSX; a short one:

```toml
[equilibrium]
file = "EQ.h5"

[run]
tasks = ["spectrum"]

[window]
n0 = -1
m_range = [-8, 8]
j_range = [-2, 2]

[radial]
elements = "rule"      # from the largest |m| and the widest region
```

`mist2.assemble` takes n0 that is not a multiple of Nfp. The modes that keep the field periodicity (n a multiple of
Nfp) and are sums of sines come from `mist2.assemble_sine`:

```python
res = mist2.Resolution(n0=0, m_range=(-10, 10), j_range=(-3, 3), grid=64)   # symmetric in m and in j
op  = mist2.assemble_sine(eq, res)                       # H, M; op.labels are the (m, n) of the sines
lam = mist2.spectrum(op.H, op.M).values
```

Formulation, resolution, validation and limits are in the section "MIST 2.0: spectral elements"
of the [user guide][guide].

### Speed

One stability calculation takes milliseconds once compiled: on an A100, 3–9 ms to assemble the Hessian
and about 4 ms for its eigenvalues on the free-boundary examples (130–168 unknowns); on 16 CPU threads
23–122 ms and 4–8 ms. The toroidal mode number and the wall position are runtime inputs and do not
recompile. Compiled programs are kept in `~/.cache/mist/jax` between runs (`MIST_CACHE=0` switches this
off, `mist cache --clear` empties it). Timings and the batched-scan pattern are in the user guide
(Performance) and [examples/batched_scan](examples/batched_scan).

Windows with tens of thousands of unknowns use the block form of the Hessian (`mist.blocks`,
`mist spectrum --blocks`): the assembly is shared among MPI ranks, one per GPU or per group of CPU cores,
and the number of unstable modes and the lowest modes come from a block factorization. 24,805 unknowns
take 197 s on one A100 and 54 s on eight, 42,665 take 186 s on eight; the dense route stops near 5,000. A wrapper that gives
every MPI rank its own GPU is in [examples/distributed](examples/distributed).

### Notebook

[examples/notebook](examples/notebook) analyses one equilibrium from start to finish (force balance,
drive, ballooning scan, MRxBalo growth rates, global windows, verdict):

```shell
MIST_EQ=EQ.h5 python -m nbconvert --to notebook --execute examples/notebook/stability.ipynb
```

### Tests

```shell
pytest -q tests -m "not slow and not spectre"
```

## Examples

| folder | content |
| --- | --- |
| [examples/ncsx_finite_beta](examples/ncsx_finite_beta) | NCSX pressure scan with SPECTRE: spectrum in a window of 1794 harmonics, interface ballooning equation and dλ/dp |
| [examples/ncsx_vacuum](examples/ncsx_vacuum) | vacuum NCSX field (`Lconstraint` 3 and 2) as a null test of the operators |
| [examples/free_boundary](examples/free_boundary) | free-boundary SPECTRE equilibria with the vacuum region and a conducting wall |
| [examples/batched_scan](examples/batched_scan) | a scan over mode number and wall position as one batched GPU call |
| [examples/distributed](examples/distributed) | block assembly of a large window over MPI ranks (GPUs or CPU cores), with timings |
| [examples/mist2](examples/mist2) | MIST 2.0 against MIST: eigenvalues, `H` and time in the windows of the other examples, convergence against time, mode fields, a large window over MPI ranks; input files for `mist2 run` (tokamak, W7-X, NCSX) |
| [examples/mrxbalo](examples/mrxbalo) | MRxBalo input and growth-rate files |
| [examples/notebook](examples/notebook) | stability notebook and reports for four equilibria |

## Data from other codes

The equilibria and reference results in `examples/` and `tests/data/` were computed with other codes; none of
their source is part of this repository.

- [SPEC][spec] (Hudson et al., Phys. Plasmas 19, 112502, 2012): `tests/data/G3V08L3Fi_compare.h5` is the output
  of its test case G3V08L3Fi.
- [SPECTRE][spectre]: the `*.toml` inputs and `*.h5` outputs of the NCSX and free-boundary examples.

## Citing

Cite the repository with the data of [CITATION.cff](CITATION.cff), and the codes above where their equilibria
or results are used.

## Author

Arunav Kumar, MIT Plasma Science and Fusion Center (arunavk@mit.edu)

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

[spec]: https://github.com/PrincetonUniversity/SPEC
[spectre]: https://gitlab.com/spectre-eq/spectre
[jax]: https://docs.jax.dev/
[guide]: docs/mist_user_guide.pdf
