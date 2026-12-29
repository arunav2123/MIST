"""Equilibrium data from SPEC or SPECTRE HDF5 output, as a differentiable JAX pytree.

Units are the normalized magnetic units of SPEC/SPECTRE (mu0 = 1): the force balance across an
ideal interface reads [[p + B^2/2]] = 0, with p = pscale * pressure from ``input/physics``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import h5py
import jax
import jax.numpy as jnp
import numpy as np


class _Opaque:
    """Metadata carried in a pytree's static part without affecting structure or jit caching.

    All instances compare equal: the metadata never enters a computation, so equilibria loaded from
    different files share one tree structure (needed for tangents eq_plus - eq_minus and jvp).
    """

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, _Opaque)


@dataclass(frozen=True)
class EquilibriumData:
    """Stepped-pressure equilibrium in toroidal R,Z geometry (Igeometry=3).

    Differentiable leaves
    ---------------------
    rz : (regions+1, mn, 4)  interface harmonics (Rbc, Rbs, Zbc, Zbs); index 0 is the magnetic axis.
    bc : (regions, 2, mn, 4) covariant field harmonics (Btemn, Btomn, Bzemn, Bzomn) on the inner (0)
         and outer (1) face of each region.
    mu : (regions,)          Beltrami multipliers.
    pressure : (regions,)    p_i = pscale * pressure_i (mu0 = 1).

    Static
    ------
    nfp, regions, m, n (SPEC convention: phase m*theta - n*zeta, n includes Nfp), free.

    Free boundary (``free = True``): the last region is the vacuum region between the plasma boundary
    (the last interface, which moves) and the computational boundary (``rz[regions]``, fixed). It has
    mu = 0 and p = 0 and is treated like every other region; the computational boundary, or a coordinate
    surface inside the vacuum region (``Resolution.wall``), is a perfectly conducting wall for the
    perturbation.
    """

    rz: Any
    bc: Any
    mu: Any
    pressure: Any
    nfp: int
    regions: int
    m: tuple
    n: tuple
    free: bool = False
    info: _Opaque = field(default_factory=lambda: _Opaque({}))

    @property
    def interfaces(self) -> int:
        return self.regions - 1

    @property
    def plasma_regions(self) -> int:
        """Number of plasma regions (the vacuum region of a free-boundary equilibrium is not counted)."""
        return self.regions - 1 if self.free else self.regions

    @property
    def axisymmetric(self) -> bool:
        """True if the equilibrium has no toroidal harmonics (toroidal mode numbers then decouple)."""
        return not np.any(self.n_np)

    @property
    def m_np(self) -> np.ndarray:
        return np.asarray(self.m, dtype=int)

    @property
    def n_np(self) -> np.ndarray:
        return np.asarray(self.n, dtype=int)

    @property
    def meta(self) -> dict:
        return self.info.value

    def replace(self, **kw) -> "EquilibriumData":
        return replace(self, **kw)

    def fixed_boundary(self) -> "EquilibriumData":
        """The plasma regions alone, with the plasma boundary held fixed (the wall on the plasma).

        For a free-boundary equilibrium this drops the vacuum region; otherwise it returns self.
        """
        if not self.free:
            return self
        R = self.regions - 1
        return replace(self, rz=self.rz[: R + 1], bc=self.bc[:R], mu=self.mu[:R], pressure=self.pressure[:R],
                       regions=R, free=False)

    def min_grid(self) -> int:
        """Smallest angular grid that does not alias the equilibrium harmonics."""
        return int(2 * max(self.m_np.max(), np.abs(self.n_np).max() / self.nfp)) + 1


def _flatten(e: EquilibriumData):
    return (e.rz, e.bc, e.mu, e.pressure), (e.nfp, e.regions, e.m, e.n, e.free, e.info)


def _unflatten(aux, leaves):
    nfp, regions, m, n, free, info = aux
    rz, bc, mu, pressure = leaves
    return EquilibriumData(rz, bc, mu, pressure, nfp, regions, m, n, free, info)


jax.tree_util.register_pytree_node(EquilibriumData, _flatten, _unflatten)


def _scalar(ds, default=None):
    if ds is None:
        return default
    return np.ravel(ds[()])[0]


def from_arrays(rz, bc, mu, pressure, nfp, m, n, free=False, meta=None) -> EquilibriumData:
    """Build EquilibriumData from arrays in the layout of ``load_equilibrium`` (e.g. a live SPECTRE).

    With ``free=True`` the last entry of every array is the vacuum region (mu = 0, p = 0) and the last
    row of ``rz`` the computational boundary.
    """
    regions = len(np.ravel(mu))
    if free and (float(np.ravel(mu)[-1]) != 0.0 or float(np.ravel(pressure)[-1]) != 0.0):
        raise ValueError("free boundary: the last region is the vacuum region and needs mu = 0, p = 0")
    return EquilibriumData(
        rz=jnp.asarray(rz)[: regions + 1],
        bc=jnp.asarray(bc)[:regions],
        mu=jnp.asarray(np.ravel(mu)),
        pressure=jnp.asarray(np.ravel(pressure)),
        nfp=int(nfp),
        regions=regions,
        m=tuple(int(x) for x in m),
        n=tuple(int(x) for x in n),
        free=bool(free),
        info=_Opaque(dict(meta or {})),
    )


def load_equilibrium(path: str) -> EquilibriumData:
    """Read native SPEC or SPECTRE HDF5 output."""
    with h5py.File(path, "r") as h:
        p, o = h["input/physics"], h["output"]
        if int(_scalar(p["Igeometry"])) != 3:
            raise ValueError("toroidal R,Z geometry (Igeometry=3) required")
        nfp = int(_scalar(p["Nfp"]))
        nvol = int(_scalar(p["Nvol"]))
        free = bool(_scalar(p["Lfreebound"]))
        regions = nvol + 1 if free else nvol  # free boundary: the vacuum region is the last region
        mu = np.array(np.ravel(o["mu"][()]), dtype=float)
        if len(mu) < regions:
            mu = np.r_[mu, np.zeros(regions - len(mu))]
        if free:
            mu[nvol] = 0.0  # curl-free field outside the plasma
        m, n = np.ravel(o["im"][()]).astype(int), np.ravel(o["in"][()]).astype(int)
        rz = np.stack([o[k][()] for k in ("Rbc", "Rbs", "Zbc", "Zbs")], axis=-1)
        bc = np.stack([o[k][()] for k in ("Btemn", "Btomn", "Bzemn", "Bzomn")], axis=-1)
        pscale = float(_scalar(p.get("pscale"), 1.0))
        pressure = np.zeros(regions)
        if "pressure" in p:
            pressure[:nvol] = pscale * np.ravel(p["pressure"][()])[:nvol]
        if rz.shape[0] < regions + 1 or bc.shape[0] < regions:
            raise ValueError("free-boundary output without the vacuum region: Rbc/Btemn are too short")
        meta = dict(
            path=str(path),
            pscale=pscale,
            gamma=float(_scalar(p.get("gamma"), 0.0)),
            adiabatic=np.ravel(p["adiabatic"][()]) if "adiabatic" in p else None,
            tflux=np.ravel(o["tflux"][()]) if "tflux" in o else None,
            pflux=np.ravel(o["pflux"][()]) if "pflux" in o else None,
            force_err=float(_scalar(o.get("ForceErr"), np.nan)),
            volume=np.ravel(o["volume"][()]) if "volume" in o else None,
            phiedge=float(_scalar(p.get("phiedge"), np.nan)),
            lconstraint=int(_scalar(p.get("Lconstraint"), -1)),
        )
    return EquilibriumData(
        rz=jnp.asarray(rz[: regions + 1]),
        bc=jnp.asarray(bc[:regions]),
        mu=jnp.asarray(mu[:regions]),
        pressure=jnp.asarray(pressure),
        nfp=nfp,
        regions=regions,
        m=tuple(int(x) for x in m),
        n=tuple(int(x) for x in n),
        free=free,
        info=_Opaque(meta),
    )
