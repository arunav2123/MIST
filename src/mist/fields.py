"""Perturbed magnetic field of a mode inside the regions (plasma volumes and vacuum).

The eigenvector of the interface Hessian is the normal displacement eta of every interface. Inside a
region there is no displacement: the region answers with a perturbed Beltrami field b (curl b = mu b,
curl b = 0 in vacuum), fixed by the normal flux that the moving interfaces impose on its two faces.
``mode_fields`` repeats the radial solve of ``assemble`` for one mode and keeps b at every radial node.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import geometry as geo
from .io import EquilibriumData
from .operator import Resolution, _collocation_states, _face_terms, _region_ops, _spectral


class RegionField(NamedTuple):
    """Harmonics exp[i(m theta + n zeta)] of the perturbed field on the radial nodes of one region."""

    region: int
    r: np.ndarray  # (K,) radial coordinate of the region (0 inner face, 1 outer face)
    P: np.ndarray  # (K, L) J b^r
    Jbt: np.ndarray  # (K, L) J b^theta
    Jbz: np.ndarray  # (K, L) J b^zeta


def mode_fields(eq: EquilibriumData, res: Resolution, eta, wall_flux=None, outer: float = 1.0) -> list[RegionField]:
    """Perturbed field of the interface displacement ``eta`` (N L,) in every region.

    Conducting wall at s = res.wall of the vacuum region (or the fixed boundary). With ``wall_flux`` (L,)
    the surface s = res.wall is a resistive wall carrying that normal flux, and the vacuum continues to
    a conducting wall at s = outer; the vacuum region then comes back as two entries.
    """
    sp = _spectral(res, eq.nfp)
    grid, L, R = res.grid, sp.dt.shape[0], eq.regions
    N = R - 1
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    w = geo.wave(eq, theta, zeta)
    e = jnp.concatenate([jnp.zeros((1, L), complex), jnp.asarray(eta, complex).reshape(N, L), jnp.zeros((1, L), complex)])
    out = []

    def segment(i, nodes, P0, P1):
        inner, outer_rz, mu, power = eq.rz[i], eq.rz[i + 1], eq.mu[i], geo.radial_power(eq, i)
        fn = lambda r: _region_ops(eq, sp, grid, w, inner, outer_rz, power, mu, r)
        nodes = jnp.asarray(nodes)
        A, _, f0, f1 = jax.vmap(fn)(nodes)
        Am = jax.vmap(fn)((nodes[1:] + nodes[:-1]) / 2)[0]
        x = _collocation_states(A, Am, nodes, P0[:, None], P1[:, None])[..., 0]
        out.append(RegionField(i, np.asarray(nodes), np.asarray(x[:, :L]), np.asarray(jnp.einsum("kij,kj->ki", f0, x)),
                               np.asarray(jnp.einsum("kij,kj->ki", f1, x))))

    def drive(i, side, r):
        return _face_terms(eq, sp, grid, w, eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), eq.mu[i], eq.bc[i, side], r)[0]

    zero = jnp.zeros(L, complex)
    for i in range(R):
        last = i == R - 1
        P0 = zero if i == 0 else drive(i, 0, 0.0) @ e[i]
        if i == 0:
            segment(0, np.geomspace(res.cut, 1, 2 * res.steps + 1), P0, drive(0, 1, 1.0) @ e[1] if R > 1 else zero)
        elif not last:
            segment(i, np.linspace(0, 1, res.steps + 1), P0, drive(i, 1, 1.0) @ e[i + 1])
        elif eq.free and wall_flux is not None:
            Pw = jnp.asarray(wall_flux, complex)
            segment(i, np.linspace(0, res.wall, res.steps + 1), P0, Pw)
            segment(i, np.linspace(res.wall, outer, res.steps + 1), Pw, zero)
        else:
            segment(i, np.linspace(0, res.wall if eq.free else 1.0, res.steps + 1), P0, zero)
    return out
