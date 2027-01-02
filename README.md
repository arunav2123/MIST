# MIST

MIST (**M**RxMHD **I**nterface **ST**ability) computes the linear stability of the stepped-pressure equilibria
of multi-region relaxed MHD (MRxMHD) that [SPEC][spec] and [SPECTRE][spectre] produce. It is written in Python
and [JAX][jax]: it runs on CPUs and GPUs, and its eigenvalues are differentiable with respect to the equilibrium.

An equilibrium is stable if the second variation of its energy is positive for every normal displacement η of
its interfaces $`S_j`$,

```math
\delta^2F[\eta]=\frac12\sum_j\int_{S_j}\eta\,\mathcal H\eta\,\mathrm dS>0,\qquad
\mathcal H\eta=[\![\mathbf B\cdot\mathbf b]\!]+D\,\eta,\qquad D=[\![\mathbf n\cdot(\mathbf B\cdot\nabla)\mathbf B]\!],
```

where the perturbed field **b** of every region solves

```math
\nabla\times\mathbf b=\mu_i\mathbf b\ \text{ in } V_i,\qquad \mathbf b\cdot\mathbf n=\nabla_s\cdot(\eta\,\mathbf B)\ \text{ on } S_j .
```

MIST solves this in two ways:

| | formulation | equation | result |
| --- | --- | --- | --- |
| 1 | global spectrum by spectral-Galerkin elements | $`H\eta=\lambda M\eta`$ | eigenvalues and modes in a window of Fourier harmonics; unstable if λ < 0 |
| 2 | interface ballooning equation along a field line, $`\eta=A(\zeta)e^{im\Theta}`$ | $`-(\mathcal PA')'-i(\mathcal CA'+\tfrac12\mathcal C'A)+\mathcal QA=\lambda_mJ_\Theta A`$ | $`\lambda_m`$ at large poloidal mode number m; growth rates with MRxBalo |

The interfaces are ideal and the field inside a region is free to reconnect, so the spectrum holds the ideal
modes of the interfaces and the tearing modes that are resonant inside a region.

| feature | |
| --- | --- |
| mode families | $`n=n_0+j\,N_\mathrm{fp}`$ with $`n_0\not\equiv0`$; the family $`n\equiv0`$ (mod $`N_\mathrm{fp}`$) as sines and as cosines, at conserved fluxes, helicity and $`pV^{\gamma}`$ |
| boundary | fixed boundary; free boundary with the vacuum region and an ideal wall; thin resistive wall, rates $`\gamma\mu_0\sigma d`$ |
| inertia | area, incompressible flow or E×B drift; $`\gamma\tau_A=\sqrt{-\lambda}\,\tau_A`$ |
| derivatives | $`\mathrm d\lambda=\eta^{\mathsf T}(\mathrm dH-\lambda\,\mathrm dM)\,\eta`$ by automatic differentiation |
| large windows | block-tridiagonal Hessian shared among MPI ranks, one GPU per rank |

**Documentation: <https://arunav2123.github.io/MIST/>** (equations, numerical method, every key of the input
file, outputs and verification). The same content as a PDF: [user guide][guide].
The site is mirrored on Read the Docs: <https://mist-mrxmhd.readthedocs.io/>
[![Documentation Status](https://readthedocs.org/projects/mist-mrxmhd/badge/?version=latest)](https://mist-mrxmhd.readthedocs.io/en/latest/)

## Installation

Python 3.10 or newer:

```shell
git clone https://github.com/arunav2123/MIST.git
cd MIST
python -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/pip install -e ".[gpu]"           # optional: CUDA build of JAX for NVIDIA GPUs
.venv/bin/pip install -e ".[mpi]"           # optional: mpi4py, to share large windows among MPI ranks
.venv/bin/python -m pytest -q -m "not slow and not spectre"
```

## Quickstart

### Input file

`mist2 template` writes a commented input file with every key at its default; `mist2 run` carries it out.

```toml
[equilibrium]
file = "tests/data/tokamak_opt.h5"

[run]
tasks = ["spectrum", "rwm"]      # also "grad", "ballooning", "mrxbalo"

[window]
n0 = 1                           # n = n0 + j Nfp
m_range = [-10, 10]
j_range = [0, 0]
grid = 64

[wall]
wall = 0.5                       # radial coordinate of the vacuum region
```

```shell
mist2 run mist2.toml             # writes mist2_spectrum.npz and mist2_rwm.npz
```

[examples/mist2](examples/mist2) has input files for a tokamak, a W7-X-like vacuum field and NCSX.

### Command line

```shell
mist pressure   EQ.h5                                             # force balance [[p + B^2/2]]
mist2 spectrum  EQ.h5 out.npz --n0 -1 --m-range -8 8 --j-range -2 2 --convergence 4
mist2 rwm       EQ.h5 --wall 0.5 --n0 1 --m-range -10 10 --j-range 0 0 --grid 64
mist2 grad      EQ.h5 grad.npz
mist ballooning EQ.h5 --theta0 0 3.1416                           # lambda_m on every interface
mist mrxbalo    in_mrxbalo.EXT                                    # growth rates -> mrxbalo_grate.EXT
```

### Python

```python
import mist2

eq   = mist2.load_equilibrium("EQ.h5")                   # SPEC or SPECTRE
res  = mist2.Resolution(n0=-1, m_range=(-8, 8), j_range=(-2, 2), grid=48).rule(eq)
op   = mist2.assemble(eq, res)                           # real symmetric H and M
sp   = mist2.spectrum(op.H, op.M)                        # eigenvalues and eigenvectors
conv = mist2.convergence(eq, res, k=4)                   # change at the next finer radial setting
lam, grad = mist2.sensitivity.value_and_grad(eq, res)    # d lambda_min / d (shapes, field, mu)
```

A window that is too narrow cuts the modes and returns eigenvalues that are not converged: compare two windows
before reading a number of unstable modes as a result (user guide, section "Fourier window and resolution").

## Examples

| folder | content |
| --- | --- |
| [examples/mist2](examples/mist2) | input files for `mist2 run`; verification against an independent finite-difference solution in 45 cases; convergence against time; mode fields; a window of 24,805 unknowns over MPI ranks |
| [examples/mrxbalo](examples/mrxbalo) | MRxBalo input and growth-rate files |
| [examples/notebook](examples/notebook) | a notebook that analyses one equilibrium from start to finish, with reports for four equilibria |

## Data from other codes

The equilibria in `tests/data/` were computed with other codes; none of their source is part of this
repository.

- [SPEC][spec] (Hudson et al., Phys. Plasmas 19, 112502, 2012): `tests/data/G3V08L3Fi_compare.h5` is the output
  of its test case G3V08L3Fi.
- [SPECTRE][spectre]: the other files of `tests/data/`: the free-boundary tokamak and W7-X-like vacuum field,
  the vacuum NCSX field and the NCSX pressure scan.

## Citing

The code is archived on Zenodo. Cite all versions as [doi:10.5281/zenodo.25784182][zenodo-all]; version 2.5.0 is
[doi:10.5281/zenodo.25784183][zenodo-250]. Please also cite the paper:

```bibtex
@misc{kumar2026mist,
  author        = {Kumar, Arunav},
  title         = {{MIST}: a unified {3D} variational formulation for ideal and tearing modes
                   with perfectly conducting and resistive walls},
  year          = {2026},
  eprint        = {2612.48090},
  archivePrefix = {arXiv},
  primaryClass  = {physics.plasm-ph},
  doi           = {10.48550/arXiv.2612.48090}
}
```

The equilibria, input files, results and plotting scripts of the paper are at
[doi:10.5281/zenodo.25784478][zenodo-data]. Cite the codes above where their equilibria or results are used.

[zenodo-all]: https://doi.org/10.5281/zenodo.25784182
[zenodo-250]: https://doi.org/10.5281/zenodo.25784183
[zenodo-data]: https://doi.org/10.5281/zenodo.25784478

## Author

Arunav Kumar, MIT Plasma Science and Fusion Center (arunavk@mit.edu)

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

[spec]: https://github.com/PrincetonUniversity/SPEC
[spectre]: https://gitlab.com/spectre-eq/spectre
[jax]: https://docs.jax.dev/
[guide]: docs/mist_user_guide.pdf
