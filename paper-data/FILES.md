# Files of the archives, by figure and table

Paths are relative to the folder `mist-paper-data`, into which the four archives unpack. Section, figure, table and equation numbers are those of the
manuscript of 2026-12-28.

## Results

| paper | file |
| --- | --- |
| figure 1 | `examples/mist2/convergence.json` (entry `w7x_fixed`), `docs/paper/convergence_ncsx.json` |
| section 4.1, Galerkin against finite-difference operator in 45 cases | `examples/mist2/compare.json` |
| figure 2; sections 4.2 and 5.1, eigenvalues and rates of the wall modes | `docs/paper/galerkin_results.json` (entries `cylinder`, `tokamak`, `w7x_vacuum`) |
| equation (57) | `text_numbers/cylinder_R0.json` |
| figure 3 | `docs/paper/ballooning_cylinder.json` |
| table 1; figure 4 | `examples/vmec_desc_equilibria/spectre_runs/p{1,1.5,2,3}_n12c_L2/converged.json` (MIST and its overlap with TERPSICHORE); `examples/vmec_desc_equilibria/terpsichore_converged.json`, `.npz` (TERPSICHORE, 256 radial intervals); `terpsichore/runs_p*.jsonl` (every TERPSICHORE run) |
| figures 5 and 6 | `docs/paper/mode_fields.npz` |
| section 5.1, profiles of the tokamak | `text_numbers/tokamak_profiles.json` |
| equation (75), the table of section 5.2; figure 7 | `docs/paper/ncsx_wide.json` (entry `scan`; `balloon_limit` for figure 7(b)), `docs/paper/ncsx_ballooning.json` |
| figure 8 | `docs/paper/mode_fields_ncsx.npz` |
| equation (80), section 5.3 | `text_numbers/force_free_cylinders.json`, `text_numbers/tokamak_density.json` |
| figure 9 | `scan.json`, `scan_cosine.json` in `examples/vmec_desc_equilibria/spectre_runs/p{0,0.25,0.5,0.75,1}_n12v_L2` |
| figures 10 and 11 | `modes.npz`, `boozer_cuts.npz` in `p0.5_n12v_L2`, `p0.75_n12v_L2`, `p1_n12v_L2`, `p1_n24v_L2` of the same folder; the `modes.npz` are in `paper-data-modes-*.zip` |
| table 2 | `timings/*.jsonl`: one line per case; `cpu16`, `a100`, `b200` are the devices |
| the figures as in the paper | `docs/paper/figures/*.pdf` |

## Equilibria and input files

| case | equilibrium read by MIST | input files |
| --- | --- | --- |
| cylinders (sections 4.2, 4.3, 5.3) | none: closed-form fields | none |
| free-boundary tokamak | `examples/free_boundary/tokamak/tokamak_opt.h5` | `tokamak.toml`, `tokamak_opt.toml` beside it |
| W7-X-like vacuum field | `examples/free_boundary/w7x_vacuum/w7x_vacuum_opt.h5` | `w7x_vacuum.toml`, `w7x_vacuum_opt.toml` beside it |
| NCSX, beta = 0 to 4.7 % | `examples/ncsx_finite_beta/runs/p*/ncsx_p*_refined.h5` | `ncsx_p*.toml`, `ncsx_p*_opt.toml` beside them; `examples/ncsx_finite_beta/ncsx_fixb_base.toml` |
| QAS3, smooth equilibria (DESC) | `examples/vmec_desc_equilibria/desc_outputs/QAS3_p*.h5`, `wout_QAS3_p*.nc` | `examples/vmec_desc_equilibria/vmec_inputs/input.QAS3_fx_cur75_bench`, `examples/vmec_desc_equilibria/desc_inputs/desc_QAS3.txt` |
| QAS3, stepped-pressure equilibria | `examples/vmec_desc_equilibria/spectre_runs/*/qas3L2_refined.h5` | `qas3L2.toml`, `qas3L2_opt.toml` beside them |
| QAS3, TERPSICHORE | | `terpsichore/fort18_p*.257` (equilibria on 257 surfaces); `examples/vmec_desc_equilibria/terpsichore_qas3.zip` (wall and mode tables read by the MIST scripts) |

- `<name>.toml`: input of the SPECTRE run; `<name>_opt.toml`: the same with the final interfaces. Every `.h5` file of
  SPECTRE also holds its input parameters in the group `input`.
- NCSX: `p0.00`, `p0.30`, `p0.50`, `p0.70`, `p0.90`, `p1.00`, `p1.10` are beta = 0, 1.3, 2.1, 3.0, 3.8, 4.3, 4.7 %.
  At beta = 0 the pressure is zero and the toroidal current is the full one (177 kA): not a vacuum field.
- QAS3: `n12c` (section 4.4) `p1`, `p1.5`, `p2`, `p3` are beta = 2.6, 4.0, 5.4, 8.2 %; `n12v` and `n24v` (section 6, 12 and
  24 regions) `p0`, `p0.25`, `p0.5`, `p0.75`, `p1` are beta = 0, 0.66, 1.33, 2.01, 2.70 %.
- Input files of `mist2 run`: `paper-data/inputs/*.toml` (the settings of the paper) and `examples/mist2/*.toml` (the examples
  of the repository; `tokamak.toml` has the wall at 0.7).

## Scripts

| script | use |
| --- | --- |
| `docs/paper/make_figures.py` | draws the eleven figures |
| `examples/vmec_desc_equilibria/islands.py`, `plot_mist_modes.py`, `plot_terps_modes.py`, `plot_beta_scan.py` | QAS3 figures; read by `make_figures.py` |
| `examples/vmec_desc_equilibria/mist_vs_converged.py` | table 1: writes `converged.json` |
| `examples/vmec_desc_equilibria/mist_beta_scan.py`, `mist_cosine_scan.py` | figure 9: write `scan.json`, `scan_cosine.json` |
| `examples/vmec_desc_equilibria/mist_modes.py`, `surface_boozer.py` | figures 10 and 11: write `modes.npz`, `boozer_cuts.npz` |
| `examples/vmec_desc_equilibria/mist_stability.py`, `mist_families.py`, `mist_tables.py`, `mist_vs_terpsichore.py`, `interface_field.py` | read by the scripts above |
| `examples/vmec_desc_equilibria/spectre_from_desc.py`, `spectre_fixed_helicity.py`, `spectre_pressure_scan.py`, `spectre_more_regions.py` | set up and ran the SPECTRE equilibria of QAS3 |

Not in the archive: the scripts that computed the files of `docs/paper`; the `modes.npz` of the QAS3 states that no
figure shows; the input decks of TERPSICHORE, whose settings are in `terpsichore/runs_p*.jsonl`.
