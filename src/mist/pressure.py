"""Finite-pressure diagnostics for stepped-pressure equilibria (mu0 = 1).

* ``force_balance``: pointwise [[p + B^2/2]] on every internal interface from the one-sided fields
  stored by SPEC/SPECTRE; this is the equilibrium condition the interface Hessian assumes.
* ``interface_beta``: local beta 2 p / <B^2> on both faces of each region.
* ``energy_split``: Rayleigh quotients of the bending ([[B.b]]) and normal-gradient
  ([[n.(B.grad)B]]) parts of H for a given mode; the second is where the pressure jump drives.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from . import geometry as geo
from .io import EquilibriumData
from .operator import Operator


class ForceBalance(NamedTuple):
    pressure_jump: np.ndarray  # [[p]] = p_plus - p_minus per interface
    magnetic_jump_mean: np.ndarray  # area mean of [[B^2/2]]
    residual_rms: np.ndarray  # area RMS of [[p + B^2/2]]
    residual_max: np.ndarray
    relative_rms: np.ndarray  # residual_rms / <B^2/2>


def force_balance(eq: EquilibriumData, grid: int = 48) -> ForceBalance:
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    p = np.asarray(eq.pressure)
    rows = []
    for j in range(1, eq.regions):
        fm, fp = geo.interface_faces(eq, j, theta, zeta)
        da = np.asarray(fm.da)
        mag = np.asarray(fp.B2 - fm.B2) / 2
        total = p[j] - p[j - 1] + mag
        mean_b = np.average(np.asarray(fm.B2 + fp.B2) / 4, weights=da)
        rms = np.sqrt(np.average(total**2, weights=da))
        rows.append((p[j] - p[j - 1], np.average(mag, weights=da), rms, np.abs(total).max(), rms / mean_b))
    return ForceBalance(*(np.array(c) for c in zip(*rows)))


def interface_beta(eq: EquilibriumData, grid: int = 48) -> np.ndarray:
    """(regions, 2) local beta 2p/<B^2> on the inner and outer face (inner face of region 0 = nan)."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    out = np.full((eq.regions, 2), np.nan)
    for i in range(eq.regions):
        for side in (0, 1):
            if i == 0 and side == 0:
                continue
            f = geo.face(eq, i, side, theta, zeta)
            out[i, side] = 2 * float(eq.pressure[i]) / np.average(np.asarray(f.B2), weights=np.asarray(f.da))
    return out


def energy_split(op: Operator, v) -> dict:
    """Rayleigh quotients of H, H_bend and H_curv for the mode v (normalized by v^H M v)."""
    norm = jnp.real(jnp.vdot(v, op.M @ v))
    q = lambda A: float(jnp.real(jnp.vdot(v, (A + A.conj().T) / 2 @ v)) / norm)
    return dict(total=q(op.H), bending=q(op.H_bend), curvature=q(op.H_curv))
