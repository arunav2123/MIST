"""Field-aligned envelope packets on each interface, projected on the full interface operator.

Each trial is exp(i c alpha) exp(1.5 (cos(alpha - alpha_c) - 1)) times one of three tapered
envelopes along zeta, continued along the one-sided field line over an odd number of field periods,
folded into the matrix Floquet sector with exp(-2 pi i l nu / Nfp) for a copy shifted by l periods,
and Fourier-projected. The Ritz values are variational upper bounds on the lowest eigenvalue of the
Hermitian part of H; they are not eigenvalues unless the raw residual is small.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import block_diag

from . import fieldline
from . import geometry as geo
from .eig import generalized_eigh, ritz
from .io import EquilibriumData


def packet_basis(mn, theta, zeta, samples):
    """Fourier coefficients in exp[i(m theta + n zeta)] of samples (npts, npacket) on a uniform grid."""
    mn = jnp.asarray(mn)
    phase = jnp.ravel(theta)[:, None] * mn[:, 0] + jnp.ravel(zeta)[:, None] * mn[:, 1]
    return jnp.exp(-1j * phase).T @ samples.reshape(phase.shape[0], -1) / phase.shape[0]


def envelopes(periods: int, grid: int):
    """sin^4 taper over the unwrapped interval and its first harmonics, shape (grid*periods, 3)."""
    u = 2 * np.pi * np.arange(periods * grid) / (grid * periods)
    win = np.sin(u / 2) ** 4
    return jnp.asarray(np.stack([win, win * np.sin(u), win * np.cos(u)], axis=-1))


def fold(samples, periods: int, grid: int, sector: int, nfp: int):
    """Fold extended samples (grid, grid*periods, k) into one period with Floquet weights."""
    shifts = np.arange(periods) - periods // 2
    weights = jnp.asarray(np.exp(-2j * np.pi * shifts * sector / nfp))
    return jnp.einsum("tpza,p->tza", samples.reshape(grid, periods, grid, -1), weights)


class PacketResult(NamedTuple):
    values: jnp.ndarray
    modes: jnp.ndarray
    raw_residual: jnp.ndarray
    captured: jnp.ndarray  # fraction of the folded packet norm represented in the matrix basis
    sin_angle_rms: jnp.ndarray  # area-weighted RMS sine of the angle between B_- and B_+
    ordered: jnp.ndarray  # field-line maps stayed monotone on every interface


def localized_basis(eq: EquilibriumData, mn, carrier: int, center: float, side: str = "minus",
                    periods: int = 1, grid: int = 64, pitch: str = "exact"):
    """Block-diagonal packet trial matrix T (N L, 3 N) and diagnostics."""
    if periods < 1 or periods % 2 == 0:
        raise ValueError("use a positive odd number of field periods to keep the same launch section")
    mn = np.asarray(mn)
    sectors = np.unique(mn[:, 1] % eq.nfp)
    if len(sectors) != 1:
        raise ValueError("matrix must contain a single Floquet sector")
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    env = envelopes(periods, grid)
    blocks, mis, cap, ordered = [], [], [], []
    for j in range(1, eq.regions):
        fm, fp = geo.interface_faces(eq, j, theta, zeta)
        region, face_side = (j - 1, 1) if side == "minus" else (j, 0)
        f = fm if side == "minus" else fp
        if pitch == "exact":
            pfun = fieldline.pitch_from_face(eq, region, face_side)
        else:
            pfun = fieldline.pitch_from_grid(f.B, grid, eq.nfp)
        alpha, ok = fieldline.trace_labels(pfun, grid, eq.nfp, (periods // 2) * grid + grid // 2, periods)
        gram = fm.metric
        length = lambda B: jnp.sqrt(jnp.einsum("pi,pij,pj->p", B, gram, B))
        sine = jnp.abs(fm.B[:, 0] * fp.B[:, 1] - fm.B[:, 1] * fp.B[:, 0]) * fm.da / (length(fm.B) * length(fp.B))
        mis.append(jnp.sqrt(jnp.average(sine**2, weights=fm.da)))
        wave = jnp.exp(1j * carrier * alpha + 1.5 * (jnp.cos(alpha - center) - 1))
        folded = fold(wave[:, :, None] * env[None], periods, grid, int(sectors[0]), eq.nfp)
        coeff = packet_basis(mn, theta, zeta, folded)
        cap.append(jnp.sum(jnp.abs(coeff[:, 0]) ** 2) / jnp.mean(jnp.abs(folded[:, :, 0]) ** 2))
        blocks.append(coeff)
        ordered.append(ok)
    return block_diag(*blocks), jnp.stack(mis), jnp.stack(cap), jnp.all(jnp.stack(ordered))


def packet_spectrum(eq: EquilibriumData, H, M, mn, carrier: int = 6, center: float = 0.0, side: str = "minus",
                    periods: int = 1, grid: int = 64, pitch: str = "exact") -> PacketResult:
    T, mis, cap, ok = localized_basis(eq, mn, carrier, center, side, periods, grid, pitch)
    val, modes, res = ritz(H, M, T)
    return PacketResult(val, modes, res, cap, mis, ok)


def interface_scan(eq: EquilibriumData, H, M, mn, periods: int = 5, nt: int = 24, nz: int = 16, grid: int = 64,
                   carrier: int = 6, side: str = "minus", pitch: str = "exact"):
    """One-interface constrained Ritz scan over launch angles (theta_c, zeta_c).

    For each interface j and launch point, three packets restricted to interface j give the lowest
    constrained Ritz stiffness of the Hermitian part; the raw residual is measured against the full
    coupled H (including traction on the other interfaces). Returns dict of arrays (N, nt, nz).
    """
    mn = np.asarray(mn)
    L = len(mn)
    N = eq.regions - 1
    if H.shape != (N * L, N * L):
        raise ValueError("matrix/interface count mismatch")
    if periods < 1 or periods % 2 == 0 or grid % 2 or grid % nz:
        raise ValueError("odd period count and even grid divisible by zeta count required")
    nu = int(mn[0, 1] % eq.nfp)
    if np.any(mn[:, 1] % eq.nfp != nu):
        raise ValueError("mixed sectors")
    period = 2 * np.pi / eq.nfp
    theta_c = jnp.asarray(2 * np.pi * np.arange(nt) / nt)
    zeta_c = period * np.arange(nz) / nz
    shifts = np.arange(nz) * (grid // nz) - grid // 2
    q = jnp.asarray(period * np.arange(grid) / grid)
    env = envelopes(periods, grid)
    Hh = (H + H.conj().T) / 2
    rows = jnp.asarray(mn[:, 0] % grid)
    cols = jnp.asarray(((mn[:, 1] - nu) // eq.nfp) % grid)
    n_lab = jnp.asarray(mn[:, 1])
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    lam, res, ordered = [], [], []
    for j in range(N):
        sl = slice(j * L, (j + 1) * L)
        K, G, Hcol, Mcol = Hh[sl, sl], M[sl, sl], H[:, sl], M[:, sl]
        region, face_side = (j, 1) if side == "minus" else (j + 1, 0)
        if pitch == "exact":
            pfun = fieldline.pitch_from_face(eq, region, face_side)
        else:
            pfun = fieldline.pitch_from_grid(geo.face(eq, region, face_side, theta, zeta).B, grid, eq.nfp)

        def per_zeta(shift):
            alpha, ok = fieldline.trace_labels(pfun, grid, eq.nfp, (periods // 2) * grid + grid // 2, periods,
                                               zeta_shift=shift * period / grid)
            carrier_wave = jnp.exp(1j * carrier * alpha)
            phase = jnp.exp(-1j * n_lab * shift * period / grid)[:, None]

            def per_theta(tc):
                wave = carrier_wave * jnp.exp(1.5 * (jnp.cos(alpha - tc) - 1))
                folded = fold(wave[:, :, None] * env[None], periods, grid, nu, eq.nfp)
                fft = jnp.fft.fft2(folded * jnp.exp(-1j * nu * q)[None, :, None], axes=(0, 1)) / grid**2
                T = fft[rows, cols] * phase
                A, B = T.conj().T @ K @ T, T.conj().T @ G @ T
                v, c = generalized_eigh(A, (B + B.conj().T) / 2)
                mode = T @ c[:, 0]
                force = Hcol @ mode
                r = jnp.linalg.norm(force - v[0] * (Mcol @ mode)) / jnp.maximum(jnp.linalg.norm(force), 1e-30)
                return v[0], r

            v, r = jax.vmap(per_theta)(theta_c)
            return v, r, ok

        v, r, ok = jax.lax.map(per_zeta, jnp.asarray(shifts))
        lam.append(v.T)
        res.append(r.T)
        ordered.append(jnp.all(ok))
    return dict(theta=np.asarray(theta_c), zeta=zeta_c, stiffness=jnp.stack(lam), raw_residual=jnp.stack(res),
                ordered=jnp.stack(ordered), periods=periods, carrier=carrier, side=side, sector=nu)
