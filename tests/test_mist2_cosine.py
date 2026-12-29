"""The family n = 0 (mod Nfp), cosine parity (``mist2.assemble_cosine``): regions change their volume.

  cylinder           every harmonic of a cylinder in a torus of large major radius against the exact response; (0, 0):
                     the nonlinear solution at conserved fluxes, helicity and p V^gamma (``tests.cylinder_uniform``);
  dilation           a uniform dilation is a cosine of this family that conserves the fluxes and the helicities, so the
                     force on every interface follows from the scaling of B^2 and p alone, in any geometry, and mu from
                     that of a length;
  sine parity        the same elements for sines give the limit n0 -> 0 of ``assemble`` (``assemble_sine``);
  equilibrium field  the field of the elements has the fluxes of the file and the field of the file on the faces;
  refusals           windows, mass matrices and parameters that the operator cannot take.
"""
from dataclasses import replace

import numpy as np
import pytest

import mist2
from mist import geometry as geo
from mist2 import cosine
from tests import cylinder as cyl
from tests import mist2_exb_reference as xr
from tests import mist2_reference as ref
from tests.cylinder_uniform import uniform_matrix
from tests.test_mist2_exb import REGIONS, torus

NCSX = dict(n0=0, m_range=(-10, 10), j_range=(-3, 3), grid=64)
WINDOW = dict(n0=0, m_range=(-3, 3), j_range=(-1, 1), grid=32, order=8, elements=3, axis_order=12)


def by_harmonic(H, N):
    """(K, N, N) diagonal blocks of the harmonics of H (N K, N K)."""
    K = H.shape[0] // N
    return np.einsum("iaja->aij", H.reshape(N, K, N, K))


@pytest.mark.parametrize("free", (False, True))
@pytest.mark.parametrize("mirror", (False, True))
def test_cylinder(mirror, free):
    R0 = 1e4
    eq, _, _, radii = torus(R0, mirror=mirror, free=free)
    res = mist2.Resolution(**WINDOW)
    N = eq.regions - 1
    area = R0 * radii[:N, None]
    for gamma in (0.0, 5 / 3):
        op = mist2.assemble_cosine(eq, res, gamma=gamma)
        got = by_harmonic(op.H, N)
        for l, (m, n) in enumerate(op.labels):
            if (m, n) == (0, 0):
                h, dmu = uniform_matrix(radii, REGIONS, np.asarray(eq.pressure), gamma, free, h=1e-3)
                # the chart of positive or negative Jacobian: mu of the file is that of the cylinder in both
                assert ref.rel(op.dmu.reshape(N + 1, N, -1)[:, :, l], dmu) < 1e-6
            else:
                m, k = xr.physical_harmonic(m, n, R0, mirror)
                h = cyl.exact_matrix(m, k or 1e-7, radii, REGIONS)[0]
            assert ref.rel(got[l], area * h) < 1e-6, (m, n)


def dilation(eq, res, S, weight=None, grid=128):
    """Coefficients (N, K) of eta = n.x of every interface in the cosines; weight (N,): of weight dA / dtheta dzeta."""
    theta, zeta = geo.angle_grid(eq.nfp, grid)
    th, ze = np.asarray(theta), np.asarray(zeta)
    mn = res.labels(eq.nfp)
    basis = np.exp(-1j * (np.outer(th, mn[:, 0]) + np.outer(ze, mn[:, 1]))) / len(th)
    phase = np.outer(th, eq.m_np) - np.outer(ze, eq.n_np)
    out = []
    for a in range(1, eq.regions):
        F = geo.face(eq, a - 1, 1, theta, zeta)
        rz, normal = np.asarray(eq.rz[a]), np.asarray(F.normal)
        f = (np.cos(phase) @ rz[:, 0]) * normal[:, 0] + (np.sin(phase) @ rz[:, 3]) * normal[:, 2]
        c = (f if weight is None else weight[a - 1] * np.asarray(F.da)) @ basis
        assert np.linalg.norm(c - S @ (S.T @ c)) < 1e-12 * np.linalg.norm(c)  # even parity
        out.append((S.T @ c).real)
    return np.array(out)


TOKAMAK = dict(n0=0, m_range=(-16, 16), j_range=(0, 0), grid=80)


@pytest.mark.parametrize("name, window", (("ncsx_p1.00", NCSX), ("tokamak", TOKAMAK)))
def test_dilation(name, window):
    """x -> (1 + e) x: B ~ 1 / (1 + e)^2 and p ~ (1 + e)^(-3 gamma), so d [[p + B^2 / 2]] = (4 - 3 gamma) [[p]]."""
    eq, _ = ref.load(name)
    res = mist2.Resolution(**window)
    N = eq.regions - 1
    jump = np.diff(np.asarray(eq.pressure))
    for gamma in (4 / 3, 5 / 3):
        op = mist2.assemble_cosine(eq, res, gamma=gamma)
        K = op.basis.shape[1]
        v = dilation(eq, res, op.basis)
        single = np.einsum("iajb,jb->ija", op.H.reshape(N, K, N, K), v)  # force on i of the motion of j alone
        force = single.sum(1) - (4 - 3 * gamma) * dilation(eq, res, op.basis, jump)
        size = np.sqrt((np.linalg.norm(single, axis=2) ** 2).sum(1))
        error = np.linalg.norm(force, axis=1) / size
        assert np.all(error[:-1] < 2e-2)  # the last interface faces the fixed boundary
        assert error[-1] > 0.1
        # volumes ~ (1 + e)^3 in the regions whose faces all move
        assert np.allclose((op.dV @ v.ravel() / op.volume)[:-1], 3, rtol=1e-3)


def test_dilation_changes_mu_at_fixed_helicity():
    """mu ~ 1 / (1 + e): d mu = -mu in every region. The two faces of a thin region nearly cancel in d mu, so the
    field of the file (m <= 4, 1e-5 to 4e-4 off on the faces) is not enough: that of the elements is used."""
    file, _ = ref.load("tokamak")
    res = mist2.Resolution(**TOKAMAK)
    more = range(file.m_np.max() + 1, res.m_range[1] + 1)
    wide = lambda x: np.concatenate([x, np.zeros((*x.shape[:-2], len(more), 4))], axis=-2)
    eq = replace(file, rz=wide(np.asarray(file.rz)), bc=wide(np.asarray(file.bc)), m=(*file.m, *more),
                 n=(*file.n, *(0 for _ in more)))
    faces = np.asarray(cosine.fixed_mu(eq, res).faces)[:, :, :, eq.m_np]
    bc = np.array(eq.bc)
    bc[:, :, :, ::2] = np.swapaxes(faces, 2, 3) * np.where(eq.m_np > 0, 2**0.5, 1)[:, None]
    bc[0, 0], bc[-1, 1] = np.asarray(eq.bc)[0, 0], np.asarray(eq.bc)[-1, 1]  # the axis; the wall
    eq = replace(eq, bc=bc)
    op = mist2.assemble_cosine(eq, res)
    assert np.all(op.field[:-1] < 1e-14)
    dmu, mu = op.dmu @ dilation(eq, res, op.basis).ravel(), np.asarray(eq.mu)
    assert np.allclose(dmu[:-1] / mu[:-1], -1, rtol=1e-6)


@pytest.mark.parametrize("name", ("ncsx_p1.00", "tokamak"))
def test_sine_parity_is_the_limit_of_assemble(name):
    eq, _ = ref.load(name)
    res = mist2.Resolution(n0=0, m_range=(-5, 5), j_range=(-1, 1) if name != "tokamak" else (0, 0), grid=48)
    limit = mist2.assemble_sine(eq, res, eps=3e-3)
    direct = cosine.fixed_mu(eq, res, parity="sine")
    assert ref.rel(np.asarray(direct.H), limit.H) < 1e-7
    assert ref.rel(np.asarray(direct.M), limit.M) < 1e-12


def test_equilibrium_field():
    eq, _ = ref.load("ncsx_p1.00")
    op = mist2.assemble_cosine(eq, mist2.Resolution(**{**NCSX, "j_range": (-6, 6)}))  # the file has |n| <= 18
    assert np.all(op.field < 5e-4)
    # toroidal flux of every region against the file: cumulative and normalised to that of the plasma
    flux = np.abs(op.flux[:, 0])
    file = np.diff(np.concatenate([[0.0], eq.meta["tflux"]]))
    assert np.allclose(flux / flux.sum(), file / file.sum(), rtol=1e-4)


def test_structure():
    eq, _ = ref.load("ncsx_p1.00")
    res = mist2.Resolution(**{**NCSX, "m_range": (-5, 5), "j_range": (-1, 1), "grid": 32})
    op = mist2.assemble_cosine(eq, res)
    assert op.H.shape == op.M.shape == ((eq.regions - 1) * 17,) * 2 and len(op.labels) == 17
    assert tuple(op.labels[0]) == (0, 0)
    assert np.allclose(op.basis.T @ op.basis, np.eye(17))
    assert np.array_equal(op.H, op.H.T) and np.linalg.eigvalsh(op.M).min() > 0
    assert op.fold > 0 and op.defect < 1e-10
    batched = mist2.assemble_cosine(eq, replace(res, region_batch=2))
    assert ref.rel(batched.H, op.H) < 1e-12


def test_refusals():
    eq, _ = ref.load("ncsx_p1.00")
    res = mist2.Resolution(**{**NCSX, "m_range": (-5, 5), "j_range": (-1, 1), "grid": 32})
    for bad, kw in ((replace(res, n0=1), {}), (replace(res, m_range=(-4, 5)), {}), (replace(res, j_range=(0, 1)), {}),
                    (replace(res, mass_norm="kinetic"), {}), (replace(res, mass_norm="exb"), {}),
                    (replace(res, axis="cut", axis_radius=1e-2, axis_elements=2), {}), (res, dict(gamma=-1.0)),
                    (res, dict(wall=0.5)), (replace(res, grid=16), {})):
        with pytest.raises(ValueError):
            mist2.assemble_cosine(eq, bad, **kw)
