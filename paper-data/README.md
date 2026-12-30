# MIST paper: rerun and plot

A. Kumar, *MIST: a spectral-Galerkin code for the linear stability of multi-region relaxed magnetohydrodynamic
equilibria with ideal and resistive walls*.

## 1. Install

Download the four archives of this record into one empty folder. The code is MIST 2.5.0 (mist 0.7, mist2 2.5),
https://github.com/arunav2123/MIST, archived on Zenodo under "Related works" of this record.

```
git clone https://github.com/arunav2123/MIST.git
pip install -e "./MIST[gpu]" matplotlib
for f in paper-data*.zip; do unzip -o "$f"; done       # four archives, one folder
cd mist-paper-data                                     # all commands below run from here
```

## 2. Run

| command | writes | paper | time, one A100 |
| --- | --- | --- | --- |
| `mist2 run paper-data/inputs/tokamak.toml` | `tokamak_spectrum.npz`, `tokamak_rwm.npz` | section 5.1, figure 5 | seconds |
| `mist2 run paper-data/inputs/w7x.toml` | `w7x_spectrum.npz`, `w7x_rwm.npz` | section 5.1, figure 6 | seconds |
| `mist2 run paper-data/inputs/ncsx_p1.00.toml` | `ncsx_p1.00_spectrum.npz`, `ncsx_p1.00_ballooning.csv` | equations (75), (76) | 1 min |
| `python examples/vmec_desc_equilibria/mist_vs_converged.py p1_n12c_L2` | `converged.json` | table 1, figure 4 | 16 min |
| `python examples/vmec_desc_equilibria/mist_beta_scan.py p0.5_n12v_L2` | `scan.json` | figure 9 | 25 min |
| `python examples/vmec_desc_equilibria/mist_cosine_scan.py p0.5_n12v_L2` | `scan_cosine.json` | figure 9 | 9 min |
| `python examples/vmec_desc_equilibria/mist_modes.py p0.5_n12v_L2` | `modes.npz` | figures 10, 11 | not rerun |

- NCSX: one input file per pressure, `ncsx_p0.00.toml` to `ncsx_p1.10.toml` (beta = 0, 1.3, 2.1, 3.0, 3.8, 4.3, 4.7 %).
  At beta = 0 the pressure is zero and the toroidal current is the full one (177 kA): not a vacuum field.
- QAS3: one folder of `examples/vmec_desc_equilibria/spectre_runs` per equilibrium; several names can follow a command.
  Section 4.4: `p1`, `p1.5`, `p2`, `p3` `_n12c_L2` (beta = 2.6, 4.0, 5.4, 8.2 %). Section 6: `p0`, `p0.25`, `p0.5`, `p0.75`,
  `p1` `_n12v_L2` (beta = 0, 0.66, 1.33, 2.01, 2.70 %) and `p0_n24v_L2`, `p1_n24v_L2` (24 regions).
- `mist2 run` writes beside the input file. The QAS3 scripts write into the folder of the equilibrium, over the stored result.

Expected. `*_spectrum.npz`: `ritz` (eigenvalues, lowest first) and, for NCSX, `negative` (their number). `*_rwm.npz`:
`no_wall` (eigenvalues with the wall removed) and `rates` (wall modes).

| case | lowest eigenvalue | negative | other |
| --- | --- | --- | --- |
| tokamak, wall removed (`no_wall`) | -2.1459e-6, -8.9106e-7 | 2 | slowest wall mode -4.3449 |
| W7-X-like, wall removed (`no_wall`) | -2.1502e-5 | 1 | slowest wall mode -9.6484 |
| NCSX `p0.00` | -1.6788e-3 | 23 | ballooning, m = 32: -6.387e-4 |
| NCSX `p0.30` | -3.0930e-3 | 13 | -2.857e-3 |
| NCSX `p0.50` | -5.4274e-3 | 15 | -4.950e-3 |
| NCSX `p0.70` | -7.0766e-3 | 15 | -6.385e-3 |
| NCSX `p0.90` | -7.6901e-3 | 15 | -6.748e-3 |
| NCSX `p1.00` | -7.7168e-3 | 15 | -6.656e-3 |
| NCSX `p1.10` | -7.9339e-3 | 17 | -6.675e-3 |

Rerun on 2026-12-30: every row of the first table except the last gave the stored values to 8 digits or more.

## 3. Plot

```
python docs/paper/make_figures.py              # all eleven figures, into docs/paper/figures
python docs/paper/make_figures.py ncsx qas3    # names: convergence cylinder ballooning benchmark modes ncsx qas3
```

No MIST needed: `numpy`, `scipy`, `matplotlib`, `h5py`.

## Files

`FILES.md` lists every file by figure and table. `paper-data.zip` holds everything except the QAS3 mode files of
figures 10 and 11, which are in `paper-data-modes-1.zip` to `paper-data-modes-3.zip`.
