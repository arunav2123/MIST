"""Projections, node matrices, face maps and region blocks of mist2 against MIST.

The reference is the regional collocation solve of MIST with 112 radial steps (tests/mist2_reference.py): its own
error is 5.5e-12 to 3.3e-10 of an annular block and up to 1.1e-8 of the axis block. mist2 is compared with the
Hermitian part. The region blocks of mist2 are read off assemblies in which every second region carries no field,
so they pass through the public ``assemble``. Negative controls: the same comparison without the gauge term, with
the wall or the conducting core at another position, or without the commutator part must fail by a large factor.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
from mist import geometry as geo
from mist import operator as mop
from mist2 import fourier, node, region
from tests import mist2_reference as ref

herm, rel, local = ref.herm, ref.rel, ref.local


def _context(name):
    """Equilibrium, harmonics, angular grid and waves of a case, for mist2 and for MIST."""
    eq, window = ref.load(name)
    res = ref.resolution(name)
    n0 = jnp.asarray(float(window["n0"]))
    theta, zeta, grid = fourier.angles(eq, res)
    sp = mop._spectral(mx.Resolution(**window), eq.nfp, n0)
    return eq, fourier.modes(res, eq.nfp, n0), sp, grid, geo.wave(eq, theta, zeta), res.labels(eq.nfp)


@pytest.mark.parametrize("name", ["ncsx_p1.00", "tokamak"])  # (grid, grid) points, and (grid, 1) for axisymmetry
def test_project_matches_mist(name):
    eq, md, sp, grid, w, mn = _context(name)
    np.testing.assert_array_equal(mn, mx.Resolution(**ref.load(name)[1]).labels(eq.nfp))
    np.testing.assert_array_equal(np.asarray(md.m), mn[:, 0])
    np.testing.assert_array_equal(np.asarray(md.n), mn[:, 1])
    rng = np.random.default_rng(0)
    series = np.asarray(w) @ rng.standard_normal((w.shape[1], 3))  # cosine + i sine series of the equilibrium harmonics
    a = np.concatenate([series.real.T, series.imag.T, rng.standard_normal((2, w.shape[0]))])
    P = np.asarray(fourier.project(md, grid, jnp.asarray(a)))
    Pm = np.asarray(mop._project(sp, grid, jnp.asarray(a)))
    scale = np.abs(Pm).max(axis=(1, 2), keepdims=True)
    assert P.shape == (8, len(mn), len(mn)) and np.all(np.abs(P - Pm) <= 1e-14 * scale)
    even, odd, transpose = P[:3], P[3:6], lambda x: x.transpose(0, 2, 1)
    assert np.all(np.abs(even.imag) <= 1e-14 * scale[:3])  # even functions: real symmetric
    assert np.all(np.abs(even.real - transpose(even.real)) <= 1e-14 * scale[:3])
    assert np.all(np.abs(odd.real) <= 1e-14 * scale[3:6])  # odd functions: i times real antisymmetric
    assert np.all(np.abs(odd.imag + transpose(odd.imag)) <= 1e-14 * scale[3:6])


@pytest.mark.parametrize("name", ref.params())
def test_face_maps_match_mist(name):
    """T against -Im(drive) / n, the gauge matrix against -sym(C_t T), curvature and area: faces that enter H.
    Measured: at most 9.2e-16 of the largest entry."""
    eq, md, _, grid, w, mn = _context(name)
    b = ref.reference(name).blocks[1.0, ref.CUTS[0]]
    R, n = eq.regions, mn[:, 1].astype(float)
    close = lambda x, y, scale: np.abs(x - y).max() <= 1e-14 * np.abs(scale).max()
    for i in range(R):
        for side in ((1,) if i == 0 else (0,) if i == R - 1 else (0, 1)):
            T, G, curv, area, defect = (np.asarray(x) for x in region.face_maps(
                eq, md, grid, w, eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), eq.bc[i, side], float(side)))
            Tm = -b.drive[i, side].imag / n[:, None]
            Gm = -b.Ct[i, side].real @ Tm
            assert close(T, Tm, Tm), (i, side)
            assert close(G, (Gm + Gm.T) / 2, Gm), (i, side)
            assert close((1 - 2 * side) * curv, b.Cloc[i, side].real, b.Cloc), (i, side)
            assert close(area, b.Mloc[i - 1 + side].real, b.Mloc), (i, side)  # inner face: outer face of region i - 1
            assert defect < 2e-14, (i, side)  # measured <= 1.5e-15
    if name in ref.FAST:  # control: the field of the other side of the interface (measured 7.8e-3 to 2.2e-2)
        T = region.face_maps(eq, md, grid, w, eq.rz[1], eq.rz[2], geo.radial_power(eq, 1), eq.bc[0, 1], 0.0)[0]
        Tm = -b.drive[1, 0].imag / n[:, None]
        assert np.abs(np.asarray(T) - Tm).max() > 1e-3 * np.abs(Tm).max()


@pytest.mark.parametrize("name", ref.params(("cylinder", "cylinder_mirror", "ncsx_p1.00", "tokamak", "g3v08"),
                                            fast=("cylinder", "ncsx_p1.00")))
def test_node_matrices_reproduce_the_radial_equations_of_mist(name):
    """The energy density alpha_r' Q11 alpha_r + 2 alpha_r' Q10 alpha + alpha' Q00 alpha has the Hamiltonian system
    d/dr (P, b_zeta) = [[-N R N^-1, -i N D], [i Y N^-1, R']] (P, b_zeta), P = -i N alpha, b_zeta = sJ (Q11 alpha_r +
    Q10 alpha), with Q11 = (sJ D)^-1, Q10 = Q11 R, Q00 = sJ Y + R' Q10. MIST integrates this system: its matrix
    A(r) gives D, R and Y, in the axis region, in an annular region and on the outer face of the last region.
    Measured: 6.2e-15 for Q11, 8.9e-16 for Q10, 2.7e-16 for Q00 and 3.1e-16 for its symmetry; defect 3.0e-16."""
    eq, md, sp, grid, w, mn = _context(name)
    n, L = mn[:, 1].astype(float), len(mn)
    orientation = -1.0 if name == "cylinder" else 1.0  # sign of the Jacobian
    for i, r in ((0, 0.3), (1, 0.5), (eq.regions - 1, 1.0)):
        args = (eq.rz[i], eq.rz[i + 1], geo.radial_power(eq, i), eq.mu[i], jnp.asarray(r))
        Q00, Q10, Q11, sJ, fold, defect = (np.asarray(x) for x in node.node_matrices(eq, md, grid, w, *args))
        A = np.asarray(mop._region_ops(eq, sp, grid, w, *args)[0])
        D = (1j * A[:L, L:] / n[:, None]).real
        Rm = -(A[:L, :L] * n[None, :] / n[:, None]).real
        Y = (-1j * A[L:, :L] * n[None, :]).real
        assert sJ == orientation and fold > 0 and defect < 1e-14, (i, sJ, fold, defect)
        assert np.abs(Q11 @ (sJ * D) - np.eye(L)).max() < 5e-14, i
        assert np.abs(sJ * D @ Q10 - Rm).max() < 1e-14 * np.abs(Rm).max(), i
        assert np.abs(Q00 - sJ * Y - Rm.T @ Q10).max() < 3e-15 * np.abs(Q00).max(), i
        assert np.abs(Q00 - Q00.T).max() < 3e-15 * np.abs(Q00).max() and np.linalg.eigvalsh((Q11 + Q11.T) / 2).min() > 0
        if float(eq.mu[i]) != 0:  # control: without the terms in mu (measured 7.6e-3 to 1.0)
            A0 = np.asarray(mop._region_ops(eq, sp, grid, w, *args[:3], 0.0, args[4])[0])
            assert np.abs(sJ * D @ Q10 + (A0[:L, :L] * n[None, :] / n[:, None]).real).max() > 1e-3 * np.abs(Rm).max()
    # control: an interface harmonic that breaks the stellarator symmetry (Rbs at 1e-6 of the largest harmonic) is
    # reported as the defect (measured 5.4e-6 to 2.0e-4 in region 1)
    rz = np.array(eq.rz)
    rz[1, 1, 1] = 1e-6 * np.abs(rz).max()
    args = (jnp.asarray(rz[1]), jnp.asarray(rz[2]), geo.radial_power(eq, 1), eq.mu[1], jnp.asarray(0.5))
    assert float(node.node_matrices(eq, md, grid, w, *args)[5]) > 1e-6


# largest gauge term mu sJ G of an annular region relative to its block (measured on the MIST blocks)
GAUGE = {"cylinder": 3.7e-2, "cylinder_mirror": 3.8e-2, "ncsx_p1.00": 1.1e-2, "tokamak": 1.9e-2, "g3v08": 2.1e-4}


@pytest.mark.parametrize("name", ref.params())
def test_annular_blocks_match_mist(name):
    """Every annular region, walls 1 and 0.5. (E, p, q) = (2, 6, 6): own error <= 8.4e-9; (2, 8, 8): <= 6.0e-11,
    the difference is then the error of MIST at 112 steps, <= 3.3e-10."""
    r = ref.reference(name)
    eq, R = r.eq, r.eq.regions
    mist = {wall: [herm(local(r.blocks[wall, ref.CUTS[0]].Hloc, i)) for i in range(R)] for wall in ref.walls(eq)}
    for wall in ref.walls(eq):
        for setting, tol in (("default", 5e-8), ("reference", 1e-9)):
            H2 = ref.blocks(name, setting, wall)[0]
            err = [rel(local(H2, i), mist[wall][i]) for i in range(1, R)]
            assert max(err) < tol, (setting, wall, err)
    H2 = ref.blocks(name)[0]
    if name in GAUGE:  # controls: no gauge term; the other sign of sJ in it
        b = r.blocks[1.0, ref.CUTS[0]]
        gauge = ref.gauge_part(r.mn, eq.mu, b.sJ, b.Ct, b.Cz)
        for factor in (1, 2):
            err = max(rel(local(H2 - factor * gauge, i), mist[1.0][i]) for i in range(1, R))
            assert err > 0.5 * factor * GAUGE[name], (factor, err)
    if eq.free:  # control: the wall position counts (measured 1.1)
        assert rel(local(ref.blocks(name, "default", 0.5)[0], R - 1), mist[1.0][R - 1]) > 0.1


@pytest.mark.parametrize("name", ref.params(fast=("cylinder",)))
def test_mist_converges_to_mist2_at_fourth_order(name):
    """Herm(MIST) with 14, 28, 56 steps against mist2 (E, p, q) = (4, 8, 8): measured orders 3.96 to 4.01."""
    R = ref.load(name)[0].regions
    H2 = ref.blocks(name, "fine")[0]
    err = []
    for steps in (14, 28, 56):
        Hm = ref.reference(name, steps).blocks[1.0, ref.CUTS[0]].Hloc
        err.append(max(rel(herm(local(Hm, i)), local(H2, i)) for i in range(1, R)))
    orders = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert np.all(np.abs(orders - 4.0) < 0.15), (err, orders)


# largest commutator part mu sJ [C_t, C_z] / 2 of an annular face relative to the block of its region (measured)
COMMUTATOR = {"ncsx_p1.00": 1.6e-4, "tokamak": 1.7e-5, "g3v08": 1.2e-6}


@pytest.mark.parametrize("name", ref.params())
def test_raw_mist_blocks_are_mist2_and_the_commutator_part(name):
    """Diagonal blocks of the annular regions: raw MIST = mist2 -/+ mu sJ [C_t, C_z] / 2 on the inner / outer face.
    Measured: 6.3e-15 to 1.5e-11 for the anti-Hermitian part of MIST alone; with mist2 (2, 8, 8) 3.4e-12 to 5.5e-11,
    which is MIST's own error."""
    r = ref.reference(name)
    eq, R = r.eq, r.eq.regions
    b = r.blocks[1.0, ref.CUTS[0]]
    H2 = ref.blocks(name, "reference")[0]
    part = ref.commutator_part(eq.mu, b.sJ, b.Ct.real, b.Cz.real)
    err = without = 0.0
    for i in range(1, R):
        scale = np.linalg.norm(local(b.Hloc, i))
        for f in ((0,) if i == R - 1 else (0, 1)):
            err = max(err, np.linalg.norm(b.Hloc[i, f, f] - H2[i, f, f] - part[i, f]) / scale)
            without = max(without, np.linalg.norm(b.Hloc[i, f, f] - H2[i, f, f]) / scale)
    assert err < 5e-10, err
    if name in COMMUTATOR:  # control
        assert without > 0.5 * COMMUTATOR[name], without


# error of MIST's axis block at 112 steps, growing as the cut shrinks: measured <= 6.7e-10, 3.4e-9, 1.1e-8 (g3v08)
CUT_TOLERANCE = {1e-2: 3e-9, 1e-3: 1e-8, 1e-4: 3e-8}


@pytest.mark.parametrize("name, cut", [
    pytest.param(name, cut, marks=() if name in ref.FAST and cut == 1e-4 else pytest.mark.slow)
    for name in ref.CASES for cut in ref.CUTS])
def test_axis_block_with_a_conducting_core_matches_mist(name, cut):
    """mist2 with MIST's closure (conducting core of radius ``cut``, 8 geometric elements of degree 10)."""
    r = ref.reference(name)
    H2 = ref.blocks(name, f"cut{cut:g}")[0][0, 1, 1]
    assert rel(H2, herm(r.blocks[1.0, cut].Hloc[0, 1, 1])) < CUT_TOLERANCE[cut]
    if name != "g3v08":  # control: the radius of the core changes the block where |m| <= 1 is in the window
        other = ref.CUTS[1] if cut == ref.CUTS[0] else ref.CUTS[0]
        assert rel(H2, herm(r.blocks[1.0, other].Hloc[0, 1, 1])) > 1e-5  # measured 8.6e-5 to 1.0e-4


def test_elements_outside_a_conducting_core_are_in_geometric_progression():
    """Conducting core of radius 1e-2 and two elements of degree 6 on the cylinder. With the boundaries 1e-2, 1e-1, 1
    the block is that of MIST to 1.1e-10 (MIST's own error is 7.7e-11); with uniform boundaries only to 1.6e-8."""
    r = ref.reference("cylinder")
    H2 = ref.blocks("cylinder", "coarse core")[0][0, 1, 1]
    assert rel(H2, herm(r.blocks[1.0, ref.CUTS[0]].Hloc[0, 1, 1])) < 1e-9


# Axis block against the limit of a vanishing core, bounds (default, "accurate", "reference"). Default: Zernike
# element of order 8 on the whole axis region, spectral where the window-truncated system is regular (measured
# 8.8e-15 to 6.9e-13, the second being the error of the limit itself on the tokamak) and about N^-1.7 otherwise
# (3.8e-7 to 8.0e-7). "accurate": disc of radius 0.1 of order 6 and 3 uniform elements of degree 6, measured 1.0e-14
# (cylinder), 2.4e-13 (g3v08), 2.7e-11 (tokamak; 5.1e-9 with elements in geometric progression) and 5.9e-9 to 1.3e-8,
# the error of the disc. "reference": disc of radius 0.03 and 4 elements of degree 8, measured 8.6e-16 to 6.9e-13 and
# 5.2e-10 to 1.2e-9.
AXIS_TOLERANCE = {"g3v08": (1e-12, 2e-12, 1e-12), "tokamak": (7e-12, 2e-10, 7e-12),
                  "cylinder": (1e-12, 1e-12, 1e-12), "cylinder_mirror": (1e-12, 1e-12, 1e-12),
                  "w7x_vacuum": (2e-6, 3e-8, 3e-9), "ncsx_vac": (2e-6, 4e-8, 4e-9), "ncsx_p1.00": (2e-6, 5e-8, 5e-9)}


@pytest.mark.parametrize("name", ref.params())
def test_axis_block_against_the_limit_of_a_vanishing_core(name):
    """Reference: conducting core of radius 1e-7, 14 geometric elements of degree 10."""
    limit = ref.blocks(name, "limit")[0][0, 1, 1]
    err = [rel(ref.blocks(name, s)[0][0, 1, 1], limit) for s in ("default", "accurate", "reference")]
    assert all(e < tol for e, tol in zip(err, AXIS_TOLERANCE[name])), err
    if AXIS_TOLERANCE[name][0] > 1e-10:  # control: the limit resolves the settings (measured ratio 63 to 65)
        assert err[0] > 10 * err[1], err


@pytest.mark.slow
@pytest.mark.parametrize("name", ["w7x_vacuum", "ncsx_vac", "ncsx_p1.00"])
def test_zernike_floor_falls_with_the_order(name):
    """Order 12 against order 8 where the convergence is algebraic: measured ratio 0.50 to 0.52."""
    limit = ref.blocks(name, "limit")[0][0, 1, 1]
    e8, e12 = (rel(ref.blocks(name, setting)[0][0, 1, 1], limit) for setting in ("zernike8", "zernike12"))
    assert 0.3 * e8 < e12 < 0.65 * e8, (e8, e12)


@pytest.mark.slow
def test_error_of_the_disc_is_quadratic_in_its_radius():
    """Zernike disc of radius r0 and annular elements outside, W7-X: measured 3.4e-8 (r0 = 0.3) and 3.3e-10
    (r0 = 0.03), a ratio of 103."""
    limit = ref.blocks("w7x_vacuum", "limit")[0][0, 1, 1]
    wide, narrow = (rel(ref.blocks("w7x_vacuum", setting)[0][0, 1, 1], limit) for setting in ("disc0.3", "disc0.03"))
    assert wide < 3e-7 and 30 < wide / narrow < 300, (wide, narrow)
