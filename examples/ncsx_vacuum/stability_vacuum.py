"""Vacuum NCSX: refine the SPECTRE equilibria, check that they are vacuum fields, and test their stability.

    python examples/ncsx_vacuum/stability_vacuum.py refine L3 | refine L2 | analyze        (on a GPU)

    stability_vacuum.py refine L3|L2    Gauss-Newton refinement (mist.implicit), writes <stage>/ncsx_vac_refined.h5
                                        and the constrained quantities; for L2 also SPECTRE's energy Hessian
                                        (second variation at fixed helicity and fluxes, perturbations with the
                                        field periodicity of the equilibrium, n = 0 mod Nfp)
    stability_vacuum.py analyze         MIST on both refined equilibria: field, global windows in the
                                        n = -1 mod Nfp family, interface ballooning, MRxBalo table

A vacuum field minimizes int B^2 among all divergence-free fields tangent to the boundary with the same
toroidal flux, so every perturbation of the interfaces raises the energy: every eigenvalue must be >= 0.
Whatever negative value comes out measures the numerical error of the calculation.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def normal_operator(fam, x, nt=48, nz=24):
    """Nn: Hessian variables -> normal displacement of every interface on a grid, weighted by sqrt(dA), so that
    |Nn y|^2 = sum over interfaces of int eta^2 dA on one field period.

    SPECTRE's Hessian is ordered, per interface, as (R harmonics 1..mn, Z harmonics 2..mn) of the true
    Fourier coefficients (no psifactor; the position vector x interleaves R and Z instead). Its rows are
    Fourier projections, which weight the (0,0) harmonic by 1 and the others by 2, and the (0,0) column
    carries a factor 1/2: H = C^-1 S C^-1 / 2 with S the symmetric second derivative and
    C = diag(1, 1/2, 1/2, ...). The quadratic form is therefore 2 y.H.y with y = C dr, and the columns below
    are the displacement per unit y."""
    from spectre.utils import infaces_unflatten

    ag = fam.s.allglobal_mod
    m, n, nfp = np.array(ag.im), np.array(ag.in_), int(fam.s.input_list_mod.nfp)
    mn = len(m)
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    ze = np.linspace(0, 2 * np.pi / nfp, nz, endpoint=False)
    ph = m[None, None, :] * th[:, None, None] - n[None, None, :] * ze[None, :, None]
    C, S = np.cos(ph).reshape(-1, mn), np.sin(ph).reshape(-1, mn)
    r, z = infaces_unflatten(np.asarray(x, dtype=float), fam.s, add_psifactor=True)
    cinv = np.concatenate([[1.0], np.full(mn - 1, 2.0), np.full(mn - 1, 2.0)])
    cell = (2 * np.pi / nt) * (2 * np.pi / nfp / nz)
    blocks = []
    for j in range(r.shape[0]):
        R, Rt, Rz = C @ r[j], S @ (-m * r[j]), S @ (n * r[j])
        Zt, Zz = C @ (m * z[j]), C @ (-n * z[j])
        nrm = np.stack([-R * Zt, Zt * Rz - Rt * Zz, R * Rt])
        da = np.linalg.norm(nrm, axis=0)
        nrm = nrm / da
        dn = np.hstack([nrm[0][:, None] * C, nrm[2][:, None] * S[:, 1:]]) * cinv
        blocks.append(np.sqrt(da * cell)[:, None] * dn)
    lg = 2 * mn - 1
    Nn = np.zeros((len(blocks) * blocks[0].shape[0], len(blocks) * lg))
    for j, blk in enumerate(blocks):
        Nn[j * blk.shape[0]:(j + 1) * blk.shape[0], j * lg:(j + 1) * lg] = blk
    return Nn, mn


def hessian_report(fam, x, save=None):
    """SPECTRE's energy Hessian (Lconstraint = 2: helicity and fluxes fixed) reduced to the normal displacement."""
    from spectre.stability import calc_hessian

    H = np.array(calc_hessian(np.array(x, dtype=float, order="F"), fam.s))
    Nn, mn = normal_operator(fam, x)
    if save:
        np.savez_compressed(save, hessian=H, x=np.asarray(x), normal=Nn)
    lg = 2 * mn - 1
    nif = H.shape[0] // lg
    isR = np.tile(np.arange(lg) < mn, nif)
    rel = lambda A, B: float(np.linalg.norm(A - B) / max(np.linalg.norm(A), 1e-300))
    asym = dict(all=rel(H, H.T), RR=rel(H[np.ix_(isR, isR)], H[np.ix_(isR, isR)].T),
                ZZ=rel(H[np.ix_(~isR, ~isR)], H[np.ix_(~isR, ~isR)].T),
                RZ_vs_ZR=rel(H[np.ix_(isR, ~isR)], H[np.ix_(~isR, isR)].T))
    print(f"hessian: {H.shape[0]} geometric degrees of freedom; |H - H^T|/|H|: all {asym['all']:.2e}, R-R block "
          f"{asym['RR']:.2e}, Z-Z block {asym['ZZ']:.2e}, R-Z against Z-R {asym['RZ_vs_ZR']:.2e}")
    Hs = H + H.T  # = 2 * symmetric part: the factor 2 of the quadratic form 2 y.H.y
    raw = np.linalg.eigvalsh(Hs)
    _, S, Vt = np.linalg.svd(Nn, full_matrices=False)
    out = dict(ngdof=int(H.shape[0]), asymmetry=asym, raw_min=float(raw[0]), raw_max=float(raw[-1]),
               raw_negative=int((raw < 0).sum()), reduced=[])
    print(f"  raw spectrum (all R, Z harmonics; includes interface reparametrizations): min {raw[0]:+.3e}  "
          f"max {raw[-1]:+.3e}  negative {int((raw < 0).sum())}")
    # reparametrizations (no normal motion) must cost no energy at an equilibrium
    tang = Vt[S < 1e-2 * S[0]]
    if len(tang):
        q = np.einsum("ia,ab,ib->i", tang, Hs, tang)
        out["tangential"] = dict(directions=int(len(tang)), quadratic_form_max=float(np.abs(q).max()))
        print(f"  {len(tang)} directions with normal motion < 1e-2 of the largest: |t.H.t| <= {np.abs(q).max():.2e} "
              f"(largest eigenvalue {raw[-1]:.2e})")
    print("  reduced to the normal displacement, lambda = d2W / int eta^2 dA  (SPECTRE energy units per area):")
    for cut in (0.3, 0.1, 0.03, 0.01):
        keep = S > cut * S[0]
        V = Vt[keep].T / S[keep]
        lam = np.linalg.eigvalsh(V.T @ Hs @ V)
        print(f"    normal directions with singular value > {cut:4.2f} of the largest: {int(keep.sum()):4d} modes, "
              f"lambda min {lam[0]:+.3e}  next {lam[1]:+.3e} {lam[2]:+.3e}  median {np.median(lam):.3e}  "
              f"negative {int((lam < 0).sum())}")
        out["reduced"].append(dict(cut=cut, modes=int(keep.sum()), lowest=lam[:6].tolist(), median=float(np.median(lam)),
                                   negative=int((lam < 0).sum())))
    return out


def refine(stage):
    from mist import implicit

    run = HERE / stage
    fam = implicit.Family(run / "ncsx_vac_opt.toml")
    il = fam.s.input_list_mod
    nv = fam.mvol
    sol = fam.refine(max_iter=20)
    h = sol.history
    print(f"{stage}: Lconstraint = {int(il.lconstraint)}; refinement rms F {h[0]['rms_F']:.3e} -> {h[-1]['rms_F']:.3e}, "
          f"relative gradient {h[0]['grad']:.1e} -> {h[-1]['grad']:.1e} in {len(h) - 1} steps")
    fam.write_h5(sol, run / "ncsx_vac_refined.h5")
    fam.state(sol.x, sol.pscale)
    info = dict(stage=stage, lconstraint=int(il.lconstraint), refine=h,
                mu=np.array(il.mu[:nv]).tolist(), pflux=np.array(il.pflux[:nv]).tolist(),
                tflux=np.array(il.tflux[:nv]).tolist(), helicity=np.array(il.helicity[:nv]).tolist(),
                ivolume=np.array(il.ivolume[:nv]).tolist(), isurf=np.array(il.isurf[:nv]).tolist())
    for k in ("mu", "pflux", "helicity", "ivolume", "isurf"):
        print(f"  {k:9s}", " ".join(f"{v:+.6e}" for v in info[k]))
    if stage == "L2":
        info["hessian"] = hessian_report(fam, sol.x, save=run / "hessian.npz")
    (run / "refine.json").write_text(json.dumps(info, indent=1))


def analyze():
    import jax.numpy as jnp

    import mist as mx
    from mist import ballooning, mrxbalo, geometry, pressure

    summary = {}
    eqs = {s: mx.load_equilibrium(str(HERE / s / "ncsx_vac_refined.h5")) for s in ("L3", "L2")
           if (HERE / s / "ncsx_vac_refined.h5").exists()}
    if len(eqs) == 2:
        d = np.asarray(eqs["L2"].rz - eqs["L3"].rz)
        print(f"L2 against L3: max |d(R,Z harmonics)| = {np.abs(d).max():.2e}, max |d mu| = "
              f"{float(jnp.abs(eqs['L2'].mu - eqs['L3'].mu).max()):.2e}\n")
    for stage, eq in eqs.items():
        N = eq.regions - 1
        print(f"=== {stage} (Lconstraint = {eq.meta['lconstraint']}) ===")
        print("pressure", np.asarray(eq.pressure).tolist())
        print("mu      ", " ".join(f"{v:+.2e}" for v in np.asarray(eq.mu)))
        fb = pressure.force_balance(eq, 64)
        th, ze = geometry.angle_grid(eq.nfp, 64)
        r = mrxbalo.Runner(eq, k_w=10)
        print("interface  iota      <B^2>   [[B^2/2]] rms/<B^2/2>   rms D     min D     max angle(B-,B+) deg   |n x [[B]]| rms/|B|")
        rows = []
        for j in range(1, N + 1):
            fm, fp = geometry.interface_faces(eq, j, th, ze)
            da, met = np.asarray(fm.da), np.asarray(fm.metric)
            D = np.asarray(fp.grad - fm.grad)
            dB = np.asarray(fp.B - fm.B)
            Bm = np.sqrt(np.asarray(fm.B2))
            jump = np.sqrt(np.einsum("pa,pab,pb->p", dB, met, dB))
            dot = np.einsum("pa,pab,pb->p", np.asarray(fm.B), met, np.asarray(fp.B))
            ang = np.degrees(np.arccos(np.clip(dot / np.sqrt(np.asarray(fm.B2) * np.asarray(fp.B2)), -1, 1)))
            row = dict(interface=j, iota=r.iota(j), B2=float(np.average(Bm**2, weights=da)),
                       force_rel=float(fb.relative_rms[j - 1]), D_rms=float(np.sqrt(np.average(D**2, weights=da))),
                       D_min=float(D.min()), angle_max=float(ang.max()),
                       sheet_rms=float(np.sqrt(np.average((jump / Bm) ** 2, weights=da))))
            rows.append(row)
            print(f"   {j}     {row['iota']:+.4f}   {row['B2']:.3f}      {row['force_rel']:.2e}          {row['D_rms']:.2e}  "
                  f"{row['D_min']:+.2e}      {row['angle_max']:.4f}               {row['sheet_rms']:.2e}")
        B2 = float(np.mean([w["B2"] for w in rows]))

        MS = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
        TH = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2]
        print("\ninterface ballooning, lowest stiffness per unit area over m = 4..1024 and four launch angles")
        ball = []
        for j in range(1, N + 1):
            best = (np.inf, None, None)
            for t in TH:
                lam, _ = ballooning.m_scan(eq, j, MS, t, 0.0, 20.0, 48)
                k = int(lam.argmin())
                if lam[k] < best[0]:
                    best = (float(lam[k]), MS[k], float(t))
            ball.append(dict(interface=j, lam=best[0], m=best[1], theta0=best[2]))
            print(f"   interface {j}: lambda min {best[0]:+.3e}  (m = {best[1]}, theta0 = {best[2]:.2f})   lambda/<B^2> = {best[0] / B2:+.1e}")

        wins = []
        for label, res in [("centred window m -8..8, n = -1 + 3j, j -2..2",
                            mx.Resolution(n0=-1, steps=10, grid=48, m_range=(-8, 8), j_range=(-2, 2))),
                           ("centred window m -14..14, j -4..4",
                            mx.Resolution(n0=-1, steps=10, grid=64, m_range=(-14, 14), j_range=(-4, 4)))]:
            op = mx.assemble(eq, res)
            sp = mx.spectrum(op.H, op.M)
            L = len(op.mn)
            mm = op.mn[:, 0]
            edge = (mm == mm.min()) | (mm == mm.max())
            print(f"\n{label}: raw residual {float(sp.raw_residual):.2e}, {N * L} modes, "
                  f"negative eigenvalues {int((np.asarray(sp.values) < 0).sum())}")
            modes = []
            for k in range(5):
                v = sp.vectors[:, k]
                amp = (np.abs(np.asarray(v)) ** 2).reshape(N, L).sum(0)
                w = np.asarray(mx.interface_weights(v, op.M, N))
                s = pressure.energy_split(op, v)
                modes.append(dict(lam=float(sp.values[k]), interface=int(w.argmax()) + 1, mn=op.mn[int(amp.argmax())].tolist(),
                                  edge=float(amp[edge].sum() / amp.sum()), magnetic=s["bending"], curvature=s["curvature"]))
                print(f"      lambda {modes[-1]['lam']:+.3e}  interface {modes[-1]['interface']}  dominant (m,n) {modes[-1]['mn']}  "
                      f"edge {modes[-1]['edge']:.2f}   magnetic {s['bending']:+.2e}  curvature {s['curvature']:+.2e}")
            wins.append(dict(label=label, raw_residual=float(sp.raw_residual), modes=modes,
                             negative=int((np.asarray(sp.values) < 0).sum())))

        print()
        inp = mrxbalo.MRxBaloInput(equilibrium=f"{stage}/ncsx_vac_refined.h5", k_w=10, kth=1, m=[32.0],
                               zeta0=[0.0, 60.0], theta0=[0.0, 90.0, 180.0], surfaces=list(range(1, N + 1)))
        mrxbalo.write_input(HERE / f"in_mrxbalo.ncsx_vac_{stage}", inp)
        res = mrxbalo.run(HERE / f"in_mrxbalo.ncsx_vac_{stage}", outdir=HERE)
        summary[stage] = dict(mu=np.asarray(eq.mu).tolist(), interfaces=rows, ballooning=ball, windows=wins,
                              mrxbalo=res["rows"], B2=B2)
        print()
    (HERE / "vacuum_stability.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "refine":
        refine(sys.argv[2])
    else:
        analyze()
