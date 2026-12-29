"""The family n = 0 (mod Nfp), sine parity (``mist2.assemble_sine``), as the limit n0 -> 0.

  rigid motion       a shift along Z and a rotation about Z are sines of this family: an interface whose two regions move
                     with it feels no force, and the kinetic energy of the shift is the volume of the plasma;
  limit              the result does not depend on eps; the sines are an orthonormal basis;
  refusals           windows that do not hold (-m, -n) with (m, n), n0 != 0, eps out of range.
"""
from dataclasses import replace

import numpy as np
import pytest

import mist2
from mist import geometry as geo
from mist2 import periodic
from tests import mist2_exb_reference as xr
from tests import mist2_reference as ref
from tests.test_mist2_exb import torus

NCSX = dict(n0=0, m_range=(-10, 10), j_range=(-3, 3), grid=64)


def rigid(eq, res, S, rotation=False, grid=128):
    """Coefficients (N, K) of eta = n.e_Z, or R n.e_phi, in the sines, the factor i left out."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    th, ze = np.asarray(theta), np.asarray(zeta)
    mn = res.labels(eq.nfp)
    basis = np.exp(-1j * (np.outer(th, mn[:, 0]) + np.outer(ze, mn[:, 1]))) / len(th)
    out = []
    for a in range(1, eq.regions):
        normal = np.asarray(geo.face(eq, a - 1, 1, theta, zeta).normal)
        R = np.cos(np.outer(th, eq.m_np) - np.outer(ze, eq.n_np)) @ np.asarray(eq.rz[a])[:, 0]
        c = (R * normal[:, 1] if rotation else normal[:, 2]) @ basis
        assert np.linalg.norm(c - S @ (S.T @ c)) < 1e-12 * np.linalg.norm(c)  # odd parity
        out.append((S.T @ c).imag)
    return np.array(out)


def test_rigid_motion_of_ncsx_feels_no_force():
    eq, _ = ref.load("ncsx_p1.00")
    res = mist2.Resolution(**NCSX)
    op = mist2.assemble_sine(eq, res)
    N, K = eq.regions - 1, op.basis.shape[1]
    H = op.H.reshape(N, K, N, K)
    for rotation in (False, True):
        v = rigid(eq, res, op.basis, rotation)
        single = np.einsum("iajb,jb->ija", H, v)  # force on interface i of the motion of interface j alone
        force = np.linalg.norm(single.sum(1), axis=1) / np.sqrt((np.linalg.norm(single, axis=2) ** 2).sum(1))
        assert np.all(force[:-1] < 2e-2)  # the last interface faces the fixed boundary
        assert force[-1] > 0.1


def test_vertical_shift_of_a_torus_carries_its_volume():
    """A free-boundary plasma in a uniform axial field on a torus, shifted along Z: potential flow, int |xi|^2 dV = V."""
    eq, field, _, _ = torus(1e2, uniform=True, free=True)
    res = mist2.Resolution(n0=0, m_range=(-4, 4), j_range=(0, 0), grid=64, order=8, elements=3, axis_order=12,
                           mass_norm="kinetic")
    op = mist2.assemble_sine(eq, res)
    v = rigid(eq, res, op.basis).ravel()
    volume = xr.perpendicular_shift(eq, field)[1] / 2
    assert abs(v @ op.M @ v / volume - 1) < 1e-6


def test_limit_and_basis():
    eq, _ = ref.load("ncsx_p1.00")
    res = mist2.Resolution(**{**NCSX, "m_range": (-5, 5), "j_range": (-1, 1), "grid": 32, "mass_norm": "kinetic"})
    a, b = (mist2.assemble_sine(eq, res, eps=e) for e in (0.01, 0.02))
    assert ref.rel(b.H, a.H) < 1e-7 and ref.rel(b.M, a.M) < 1e-6
    assert a.H.shape == ((eq.regions - 1) * len(a.labels),) * 2 and len(a.labels) == 16
    assert np.allclose(a.basis.T @ a.basis, np.eye(16)) and np.linalg.eigvalsh(a.M).min() > 0
    # the projection of the operator at a small n0 itself, without the extrapolation
    direct = periodic.project(mist2.assemble(eq, res, n0=1e-3).H, a.basis)
    assert ref.rel(direct, a.H) < 1e-6


def test_refusals():
    eq, _ = ref.load("ncsx_p1.00")
    res = mist2.Resolution(**{**NCSX, "m_range": (-5, 5), "j_range": (-1, 1), "grid": 32})
    for bad, kw in ((replace(res, n0=1), {}), (replace(res, m_range=(-4, 5)), {}), (replace(res, j_range=(0, 1)), {}),
                    (res, dict(eps=0.3)), (res, dict(eps=0.0))):
        with pytest.raises(ValueError):
            mist2.assemble_sine(eq, bad, **kw)
    with pytest.raises(ValueError):
        mist2.assemble(eq, res)  # assemble itself refuses the family
