"""Interface Hessian of a stepped-pressure (MRxMHD) equilibrium by Galerkin spectral elements, in real arithmetic.

The operator is the one of ``mist.assemble``. For a normal displacement eta of the ideal interfaces in one
nontrivial Floquet sector,

    H eta = [[ B.b ]] + [[ n.(B.grad)B ]] eta = (H_bend + H_curv) eta      on the area matrix M,

where b is the linearised Beltrami field (curl b = mu b; mu = 0 in the vacuum region) with which each region
answers the normal flux that its moving faces impose. Only the region problem is solved differently: MIST
integrates the radial equations by collocation, here b = curl a is the stationary point of the region energy
2W = sJ int (|b|^2 - mu a.b) J dr (sJ = sign J) in a polynomial basis.

Mass matrix (``Resolution.mass_norm``). "area", the default: M = int eta^2 dA on the interfaces, block diagonal;
no density enters and an eigenvalue of H v = lambda M v is a stiffness per unit area. "kinetic": every plasma
region is filled with incompressible fluid of one density rho_v, 1 unless ``Resolution.density`` gives another
(the vacuum region of a free-boundary equilibrium has no inertia), and v' M v = sum over the plasma regions of
rho_v int |xi|^2 dV, xi the displacement of least kinetic energy with n.xi = eta on the faces: the potential flow,
which is the stationary field of the region energy at mu = 0, on the same elements (``region``). M is then block
tridiagonal, symmetric positive definite, and lambda = omega^2 in units mu0 = rho_0 = 1, rho_0 the density of the
axis region: gamma tau_A = sqrt(-lambda) tau_A with ``alfven_time``. This is the inertia of ``mist.ballooning``
(mass = "inertia") and MRxBalo, for the whole region in place of a layer on each side of one interface. The
matrices give the same number of negative eigenvalues and the same marginal point; the size and the order of the
eigenvalues and the modes differ. H, H_bend and H_curv are those of the area matrix to
rounding (2.7e-16 of the largest entry). The assembly takes 1.21 to 1.24 times that with the area matrix in the
reference windows of 21 to 35 harmonics and 1.75 times with 261 harmonics, where the second Schur complement of
every element is the cost; value and gradient of an eigenvalue 1.13 to 1.15 times. "exb": the mass of a plasma
region moves with the E x B drift, v' M v = sum over the plasma regions of min over psi of
int |(a + grad psi)_perp|^2 / B^2 dV with a the static response that defines H and psi the time-integrated
electrostatic potential, free inside the region (``exb``). M is block tridiagonal, symmetric positive definite and
lambda = omega^2 in the same units, with the same ``alfven_time``. It needs the equilibrium field inside the
regions, which is read from the file of the equilibrium, and is computed outside the compiled program: H, H_bend,
H_curv, fold and defect are those of the area matrix, bit for bit, and nothing of this matrix is traced. On its
lowest mode it is 0.99 (tokamak), 0.89 (W7-X vacuum) and 1.19 (NCSX at full pressure) times the kinetic matrix,
and between 1e-4 and 7 times over all displacements of the reference windows. The assembly takes 58 ms, 108 ms
and 416 ms in these windows (21 to 35 harmonics of eta, 33 to 209 of psi) against 3 to 6 ms with the other two
matrices, at 0.13 to 0.26 GB of device memory (A100, call after the first).

What the growth rates are (``exb``, where the assumptions, the cases and the numbers are; tests/test_mist2_exb.py).
An eigenvalue on the kinetic or the E x B matrix is omega^2 of that model, not of ideal MHD. The E x B matrix
assumes the perpendicular Ohm's law with the parallel electric field free, one density in every region and the
static response; the kinetic matrix assumes a fluid that the field does not hold. Measured with this module on
smooth zero-pressure cylinders stepped into N regions, lowest mode: the E x B rate comes down towards the growth
rate of ideal MHD of the smooth cylinder as the regions multiply and tends to a limit 0.003 % to 0.58 % below it,
that of the static response; the kinetic rate is above the E x B rate at every N and ends 1.3 % to 11.7 % above the
ideal one; the area matrix has the sign and no rate. With few regions both rates are far from the ideal one (E x B:
+51 % to +535 % at 2 regions, or stable, and +2.8 % to +140 % at 8). A mode that exists through reconnection inside
a region has under either matrix a rate that follows the width of that region and the place of the resonant surface
in it, down to the smallest width measured, and such a mode also appears beside the ideal one (a second negative
eigenvalue in 24 of 79 stepped equilibria). A rate was shown to approach the ideal one only at zero pressure, in a
cylinder, with one harmonic, for a mode that ideal MHD has, and with many regions (16 or more for a few per cent in
three of the five cases, 32 and 64 in the other two). With pressure, in a torus and in three dimensions no rate of
this module has been compared with an ideal one: the rates of the tokamak of the repository (finite pressure, 8
regions, both unstable modes led by a harmonic that is resonant inside a region next to its interface) are numbers
of the model on that file, and on NCSX at finite beta the number of negative eigenvalues itself depends on the
window (0 to 10 at full pressure), so that neither matrix gives a growth rate or a marginal pressure there.

Numerics. In the gauge a_zeta = 0 the components a_r, b_theta and b_zeta are eliminated at every radial Gauss
node, which leaves a quadratic form in the coefficients alpha(r) of a_theta and their radial derivative
(``node``). alpha is continuous: integrated Legendre functions on the elements of an annular region, a
Zernike-type basis regular at the coordinate axis in the axis region (``radial``). The unknowns interior to the
elements are condensed and the elements merged (``element``), which gives the Schur complement of the region
energy on the values of alpha on the two faces; a displaced face fixes alpha there and adds a gauge term
(``region``). The blocks of the regions are scattered into H as in MIST.

Hermitian part of MIST. MIST evaluates B.b da on the faces from the collocation solution, and its H is not
Hermitian. In a finite window the diagonal blocks of a region keep, however fine the radial steps, the
anti-Hermitian part -/+ mu sJ (Ct Cz - Cz Ct) / 2 (inner / outer face, Ct and Cz the face matrices of ``region``;
up to 2e-4 of the block in the reference cases); the rest of the skew part is of the size of the radial
truncation error (1e-6 at 14 steps, 3e-10 at 112). ``generalized_eigh`` uses (H + H^dagger) / 2, and this module
assembles that Hermitian part directly: the annular blocks agree with those of MIST at 112 steps to MIST's own
error, 3e-12 to 3e-10 (the axis block: see ``Resolution``). A quantity read from MIST's raw H (skew ratio, raw
residual) has no counterpart here: H - H' and M - M' vanish identically.

Stellarator symmetry is assumed: the columns Rbs, Zbc of ``rz`` and Btomn, Bzomn of ``bc`` vanish. Then the
convolution matrices of the even functions (J h^ab, schur / J, the face matrices) are real symmetric and those
of the odd ones (v^a) are i times real antisymmetric, alpha and eta have real coefficients and H is real
symmetric. The parts that symmetry requires to vanish are discarded and their size is returned as ``defect``.
``Resolution.check`` refuses other equilibria; under tracing it cannot. At a stellarator-symmetric equilibrium
the first derivatives with respect to the odd columns vanish to rounding; H itself depends on them at second
order and lacks the imaginary part that MIST keeps at first order. Tangents must be stellarator symmetric.

``convergence`` tests the radial setting of a calculation against the next finer one. Beside this module: the
perturbed field of a mode inside the regions (``fields.mode_fields``), the thin resistive wall in the vacuum
region (``wall.resistive_wall``, ``wall.wall_blocks``), the block form of H for large windows with the assembly
shared among MPI ranks (``blocks``), the derivatives of the eigenvalues (``sensitivity``) and the command line
(``cli``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mist.io import EquilibriumData
from mist.mrxbalo import normalization

from . import radial
from .eig import generalized_eigh
from .fourier import window
from .node import sym
from .region import annulus_blocks, axis_blocks, element_batch, kinetic_blocks, tables


def _traced(a) -> bool:
    return isinstance(a, jax.core.Tracer)


@dataclass(frozen=True)
class Resolution:
    """Harmonic window and radial discretisation of the interface operator.

    Harmonics are exp[i(m theta + n zeta)] with m in [m_min, m_max] and n = n0 + j Nfp, j in [j_min, j_max];
    by default m0 +- band and j in [-band, band]. ``grid`` angular points per direction.

    wall: free-boundary equilibria only. Position of the perfectly conducting wall as the radial coordinate of
    the vacuum region: 1 is the computational boundary, smaller values the coordinate surface that fraction of
    the way from the plasma boundary. The block of the plasma boundary grows as 1 / wall and rounding with it: the
    lowest eigenvalue of the tokamak reference case is within 2e-8 of its fixed-boundary limit at wall = 1e-4 and
    7e-9 at 1e-5, and off by 7e-7, 5e-6, 7e-5, 7e-4 at 1e-6 to 1e-9 (W7-X: 3e-7 at 1e-6 and 1e-7, 1e-4 at 1e-9).
    For a wall on the plasma boundary use ``eq.fixed_boundary()``.

    order, elements, quad: polynomial order, number of uniform elements and Gauss points per element (None:
    ``order``) of an annular region.

    axis: "zernike", one element of ``axis_order`` interior functions per harmonic on 0 <= r <= axis_radius,
    followed by ``axis_elements`` uniform annular elements between axis_radius and 1 if axis_radius < 1; or "cut",
    a conducting core of radius axis_radius and the annular elements alone, in geometric progression.
    axis_order: None, the default, follows the window: min(16, max(8, ceil(M / 2) + 4)) functions, M the largest
    |m| (``zernike_order``). A number is used as given.
    axis_quad: Gauss points in r^2 of the Zernike element, at least the default zernike_order + 4 + ceil(M / 2),
    which integrates the element matrix to rounding.

    region_batch: None maps the annular regions in one batch; k maps them k at a time (less memory).

    element_memory: device memory in GiB (default 4) that the elements of a region taken at once may use, by the
    estimate of six matrices of the size of an element matrix, (functions per harmonic x harmonics)^2. The annular
    elements of a region are taken together while they fit, otherwise as many at a time as do. An element that does
    not fit alone (the Zernike element first: 17 functions on 975 harmonics) is summed one radial node after the
    other and its interior functions are eliminated by blocks, as in ``mist2.blocks``: the same matrices to
    rounding, differentiable, from about a fifth of the memory of that element. 0 takes every element that way,
    math.inf none. The memory is that of one region: with ``region_batch`` = k (or None) it is taken k (or regions)
    times.

    mass_norm: "area" (default), "kinetic" or "exb", the mass matrix M of H v = lambda M v (module docstring).
    It is part of the compiled program; with "exb" H comes from the program of the area matrix and M from ``exb``,
    which needs axis = "zernike".

    density, density_floor: the density of the plasma regions in the kinetic and the E x B matrix, one number per
    region relative to the axis region (``density_profile``); the area matrix has none. "uniform" (default): 1 in
    every region. "pressure": rho_v = p_v / p_0, the stepped pressure of the equilibrium over that of the axis
    region, not below density_floor: the isothermal closure p = n T with one temperature. A tuple: the numbers
    themselves, one per plasma region, positive. M = sum over the plasma regions of rho_v M_v, M_v the matrix of the
    region at density 1, and an eigenvalue is omega^2 mu0 rho_0, rho_0 the density of the axis region: gamma tau_A
    = sqrt(-lambda) tau_A with ``alfven_time``, the Alfven time at that density. With "pressure" the profile does
    not depend on the pressure scale, and gamma = sqrt(-lambda / p_0) c_s with c_s^2 = p / rho the sound speed of
    the closure, p_0 = ``eq.pressure[0]`` (mu0 = 1). A region without pressure has no mass: an equilibrium with
    p_v = 0 in a plasma region needs density_floor > 0, and one without pressure in the axis region is refused.
    The number of negative eigenvalues does not depend on the density; rates and the order of the modes do
    (NCSX at full pressure: p_v / p_0 = 1, 0.92, 0.76, 0.54, 0.26, 0.041; the tokamak: 1 down to 0.12).

    exb_pad: mass_norm = "exb" only. Harmonics (in m, in j; two non-negative whole numbers) that the window of the
    gauge function psi has more than the window of eta on each side; those in j are not added in an axisymmetric
    equilibrium, where toroidal mode numbers decouple (``exb_window``). The grid must exceed twice the largest
    difference of the harmonics of psi. Six lowest eigenvalues against the pad (12, 6), relative to the largest of
    them, on the tokamak (|m| <= 10), W7-X vacuum (|m| <= 3, |j| <= 2) and NCSX at full pressure (|m| <= 5, |j| <= 1):
    2.3e-7, 1.3e-2 and 4.8e-3 with (3, 2); 2.8e-9, 7.8e-4 and 8.0e-4 with the default (6, 3); 1.3e-10, 1.7e-4 and
    2.6e-4 with (8, 4). Fewer harmonics of psi give a larger M and eigenvalues nearer to zero. ``convergence`` tests
    the radial setting, not this pad.

    H against the Hermitian part of MIST at 112 radial steps and cut 1e-4 (relative Frobenius norm, seven
    reference equilibria with |m| <= 10, where the default axis order is 8, and 9 on the tokamak):

        default                                                      3e-11 to 2e-9; 3e-8 to 2e-7 on W7-X and NCSX
        axis_order=6, axis_radius=0.1, axis_elements=3               <= 6.4e-9
        order=8, axis_order=6, axis_radius=0.03, axis_elements=4     <= 3.8e-9

    Wide windows, against converged blocks: error of H and of the four lowest eigenvalues at the default, beside
    it at axis_order=8, and the time of the default over that of axis_order=8.

        NCSX in vacuum, |m| <= 14, |j| <= 4 (261 harmonics, axis order 11)   3.1e-8, 2.2e-6   2.1e-7, 1.1e-3   1.07
        NCSX in vacuum, |m| <= 20, |j| <= 6 (533, 14)                        1.0e-7, 1.4e-5   9.6e-6, 8.5e-3   1.21
        NCSX in vacuum, |m| <= 26, |j| <= 6 (689, 16)                        4.6e-7, 2.6e-5   3.4e-5, 4.4e-3   1.35
        W7-X, |m| <= 20, |j| <= 6 (533, 14)                                  4.2e-6, 5.1e-5   4.2e-6, 5.2e-5   1.40

    In nine windows with M from 14 to 40 (261 to 689 harmonics; NCSX in vacuum and at finite beta, W7-X) the
    default leaves at most 2e-5 of H and 6e-5 of an eigenvalue, at 1.07 to 1.53 times the time of axis_order=8.
    On W7-X the annular elements hold the error, not the axis element. Their number for a window, as ``rule``
    sets it (a: mean minor radius of the two faces of a region, ``minor_radii``):

        elements = M ln(a_out / a_in) / 4, at least 2

    With the default axis order it leaves at most 2e-7 of H and 1.4e-5 of an eigenvalue in 22 windows of 33 to
    689 harmonics with M up to 40 (those above, a tokamak and G3V08; the W7-X window of the table with its five
    elements: 1.3e-7 and 6.9e-7, at 2.35 times the time of axis_order=8 with two), at 1.0 to 1.2 times the time
    of two elements where two suffice and up to 3.9 times with eight (W7-X, M = 32).

    The error of the Zernike element is in the harmonics |m| >= 12 where the first interface is strongly shaped,
    and grows with M and with the j window; two more functions divide it by 6 to 20 down to 1e-6 of the block,
    from where it falls about as axis_order^-2. The toroidal mode number alone does not raise it (|m| <= 8 with
    |n| up to 37: 1e-6 with 8 functions). An element of smaller radius with annular elements (axis_radius < 1)
    takes more time for the same error. The relative error of an eigenvalue is up to 5000 times that of H (the
    lowest are 1e-9 to 1e-7 of the largest): ``convergence`` tests the setting of a calculation.

    The elements of a region must also follow |mu| times its radial width: an element of order 6 holds 1e-6 of
    the block up to |mu| times its width = 2.7, of order 8 up to 5. Cylinder with mu = 30 between the radii 0.7
    and 1 (product 9): the default leaves 2.2e-4 of H, order 8 1.2e-7, order 10 2.5e-11; with mu = 15 the default
    leaves 2.7e-9. Axis region of radius 0.7 with mu = 9: axis_order 6 leaves 1.4e-9, 8 leave 1.6e-12.
    """

    m0: int = 6
    n0: int = -1
    band: int = 3
    grid: int = 48
    m_range: tuple | None = None
    j_range: tuple | None = None
    wall: float = 1.0
    order: int = 6
    elements: int = 2
    quad: int | None = None
    axis: str = "zernike"
    axis_order: int | None = None
    axis_quad: int | None = None
    axis_radius: float = 1.0
    axis_elements: int = 0
    region_batch: int | None = None
    element_memory: float = 4.0
    mass_norm: str = "area"
    exb_pad: tuple = (6, 3)
    density: str | tuple = "uniform"
    density_floor: float = 0.0

    def __post_init__(self):
        if not isinstance(self.density, str):  # a list or an array is not hashable
            object.__setattr__(self, "density", tuple(float(v) for v in np.ravel(self.density)))
        for name in ("m_range", "j_range"):  # a list is not hashable, and the resolution is a key of the programs
            if getattr(self, name) is not None:
                object.__setattr__(self, name, tuple(int(v) for v in getattr(self, name)))
        if np.ndim(self.exb_pad) == 1:  # whole numbers as int; ``check`` refuses the rest
            object.__setattr__(self, "exb_pad", tuple(int(v) if v == int(v) else v for v in self.exb_pad))

    def _ranges(self):
        return (self.m_range or (self.m0 - self.band, self.m0 + self.band),
                self.j_range or (-self.band, self.band))

    @property
    def zernike_order(self) -> int:
        """Interior functions per harmonic of the Zernike element: ``axis_order`` or, for None, the order that
        follows the window, min(16, max(8, ceil(M / 2) + 4)) with M its largest |m|."""
        if self.axis_order is not None:
            return self.axis_order
        return min(16, max(8, (max(abs(m) for m in self._ranges()[0]) + 1) // 2 + 4))

    def labels(self, nfp: int) -> np.ndarray:
        (mlo, mhi), (jlo, jhi) = self._ranges()
        if mlo > mhi or jlo > jhi:
            raise ValueError("empty window: m_range and j_range are (lowest, highest), and band is not negative")
        m, j = np.array([(m, j) for m in range(mlo, mhi + 1) for j in range(jlo, jhi + 1)]).T
        return np.column_stack([m, self.n0 + j * nfp])

    def exb_window(self, axisymmetric: bool) -> "Resolution":
        """This resolution with the harmonic window of the gauge function psi of the E x B matrix: ``exb_pad``
        more harmonics on each side of the m window and, unless the equilibrium is axisymmetric, of the j window."""
        (mlo, mhi), (jlo, jhi) = self._ranges()
        pm, pj = self.exb_pad[0], 0 if axisymmetric else self.exb_pad[1]
        return replace(self, m_range=(mlo - pm, mhi + pm), j_range=(jlo - pj, jhi + pj))

    def finer(self) -> "Resolution":
        """The next finer radial setting of the same window: twice the annular elements in every region
        (``elements``, ``axis_elements``), which divides the error of an annular block by 10 to 230, and four more
        interior functions in the Zernike element, which divide that of the axis block by 30 to 300 down to 1e-6
        (measured in the windows of the class docstring). The radial functions of psi of the E x B matrix follow
        (``exb.discretisation``)."""
        new = dict(elements=2 * self.elements, axis_elements=2 * self.axis_elements)
        if self.axis == "zernike":
            new.update(axis_order=self.zernike_order + 4, axis_quad=self.axis_quad and self.axis_quad + 4)
        return replace(self, **new)

    def rule(self, eq: EquilibriumData) -> "Resolution":
        """This window with the radial setting of the rule of the class docstring in the equilibrium ``eq``: the
        axis order that follows the window, and elements = M ln(a_out / a_in) / 4, at least 2, for the annular
        region with the largest ratio of the mean minor radii of its faces (``minor_radii``)."""
        a = minor_radii(eq)
        ratio = float(np.max(np.log(a[2:] / a[1:-1]))) if eq.regions > 1 else 0.0
        M = max(abs(m) for m in self._ranges()[0])
        return replace(self, axis_order=None, elements=max(2, math.ceil(M * ratio / 4)))

    def check(self, eq: EquilibriumData, n0=None, wall=None):
        """Raise ValueError for a window, a wall position or a radial setting that the operator cannot take, and
        for an equilibrium that is not stellarator symmetric.

        n0, wall: values in place of self.n0 and self.wall. A value that a JAX transformation traces (n0, wall,
        eq.rz, eq.bc) cannot be tested and is passed.
        """
        if eq.regions < 2:
            raise ValueError("no interface: the equilibrium has one region")
        mn = self.labels(eq.nfp)
        n0 = self.n0 if n0 is None else n0
        wall = self.wall if wall is None else wall
        if not _traced(n0) and float(n0) % eq.nfp == 0:
            # n = 0 mod Nfp: volumes, fluxes and helicities change and the elimination divides by n.
            # In an axisymmetric equilibrium toroidal mode numbers decouple, so n != 0 is enough.
            if not (eq.axisymmetric and np.all(mn[:, 1] - self.n0 + float(n0) != 0)):
                raise ValueError("this elimination requires a nontrivial Floquet sector (n0 mod Nfp != 0), "
                                 "or toroidal mode numbers n != 0 in an axisymmetric equilibrium")
        if not _traced(wall):
            if not 0 < float(wall) <= 1:
                raise ValueError("wall must lie in (0, 1]: radial coordinate of the vacuum region")
            if float(wall) != 1 and not eq.free:
                raise ValueError("wall applies to free-boundary equilibria (the fixed boundary is the wall)")
        dm = np.ptp(mn[:, 0])
        dj = np.ptp((mn[:, 1] - self.n0) // eq.nfp)
        if self.grid <= 2 * max(dm, dj):
            raise ValueError("angular quadrature aliases matrix differences: increase grid")
        if self.grid < eq.min_grid():
            raise ValueError("angular grid aliases equilibrium harmonics")
        if self.order < 1 or self.elements < 1 or (self.quad is not None and self.quad < self.order):
            raise ValueError("annular elements need order >= 1, elements >= 1 and quad >= order")
        if self.region_batch is not None and self.region_batch < 1:
            raise ValueError("region_batch must be None or a positive number of regions")
        if isinstance(self.element_memory, (str, bool)) or not self.element_memory >= 0:
            raise ValueError("element_memory must be a size in GiB, zero or more (math.inf: no limit)")
        if self.mass_norm not in ("area", "kinetic", "exb"):
            raise ValueError('mass_norm must be "area" or "kinetic" or "exb"')
        if self.axis not in ("zernike", "cut"):
            raise ValueError('axis must be "zernike" or "cut"')
        self._check_density(eq)
        points = radial.axis_points(self.zernike_order, int(np.abs(mn[:, 0]).max()))
        if self.zernike_order < 1 or (self.axis_quad is not None and self.axis_quad < points):
            raise ValueError("the axis element needs axis_order >= 1 and axis_quad >= axis_order + 4 + ceil(M / 2) "
                             f"= {points}, M the largest |m|: fewer points do not integrate its matrix")
        if not 0 < self.axis_radius <= 1:
            raise ValueError("axis_radius must lie in (0, 1]: radial coordinate of the axis region")
        if (self.axis_elements >= 1) != (self.axis_radius < 1) or self.axis_elements < 0:
            raise ValueError("axis_elements >= 1 is required if and only if axis_radius < 1")
        if self.axis == "cut" and self.axis_radius == 1:
            raise ValueError('axis = "cut" needs the radius of the conducting core, axis_radius < 1')
        if self.mass_norm == "exb":
            if self.axis != "zernike":
                raise ValueError('mass_norm = "exb" needs axis = "zernike": the gauge function psi is regular at the '
                                 "coordinate axis, and a conducting core is not provided for")
            pad = self.exb_pad
            if not (isinstance(pad, tuple) and len(pad) == 2 and all(isinstance(v, int) and v >= 0 for v in pad)):
                raise ValueError("exb_pad must be two non-negative whole numbers of harmonics, in m and in j, "
                                 f"not {pad}")
            need = 2 * max(dm + 2 * self.exb_pad[0], dj + (0 if eq.axisymmetric else 2 * self.exb_pad[1]))
            if self.grid <= need:
                raise ValueError(f"angular quadrature aliases matrix differences of the window of psi: mass_norm = "
                                 f'"exb" with exb_pad = {self.exb_pad} needs grid > {need}')
        for columns, a, odd in (("Rbs, Zbc", eq.rz, slice(1, 3)), ("Btomn, Bzomn", eq.bc, slice(1, None, 2))):
            if _traced(a):
                continue
            a = np.abs(np.asarray(a))
            if a[..., odd].max() > 1e-10 * a.max():
                raise ValueError(f"the equilibrium is not stellarator symmetric ({columns} reach "
                                 f"{a[..., odd].max() / a.max():.1e} of the largest harmonic): use mist.assemble")


def _check_density(self, eq: EquilibriumData):
    """The density of ``Resolution``: a known name or one positive number per plasma region, a floor in [0, 1],
    and with "pressure" under a kinetic matrix a pressure that gives every plasma region a mass."""
    P, rho = eq.plasma_regions, self.density
    if not 0 <= self.density_floor <= 1:
        raise ValueError("density_floor must lie in [0, 1]: a density relative to that of the axis region")
    if isinstance(rho, str):
        if rho not in ("uniform", "pressure"):
            raise ValueError('density must be "uniform", "pressure" or one number per plasma region')
    elif len(rho) != P or not all(np.isfinite(v) and v > 0 for v in rho):
        raise ValueError(f"density must hold one positive number for each of the {P} plasma regions")
    if rho == "pressure" and self.mass_norm != "area" and not _traced(eq.pressure):
        p = np.asarray(eq.pressure, dtype=float)[:P]
        if not p[0] > 0 or np.any(p < 0):
            raise ValueError('density = "pressure" needs a positive pressure in the axis region and none negative: '
                             f"eq.pressure = {p}; without pressure use the uniform density")
        if p.min() == 0 and self.density_floor == 0:
            raise ValueError(f'density = "pressure": plasma region {int(np.argmin(p))} has no pressure and would have '
                             "no mass; give density_floor > 0")


Resolution._check_density = _check_density


def density_profile(eq: EquilibriumData, res: Resolution):
    """Density (plasma regions,) of ``res.density`` in the equilibrium ``eq``, relative to the axis region
    (``Resolution``): ones, max(p_v / p_0, density_floor), or the numbers given. A JAX array; with "pressure" it is
    differentiable in ``eq.pressure``."""
    P = eq.plasma_regions
    if res.density == "uniform":
        return jnp.ones(P)
    if res.density == "pressure":
        p = jnp.asarray(eq.pressure, dtype=float)[:P]
        # the axis region is the reference: the constant 1, the value of p_0 / p_0 without its derivative, which is
        # the rounding remainder of 1 / p_0 - p_0 / p_0^2 and not zero
        return jnp.maximum((p / p[0]).at[0].set(1.0), res.density_floor)
    return jnp.asarray(res.density, dtype=float)


class Operator(NamedTuple):
    H: jnp.ndarray  # full Hessian (N L, N L), real symmetric
    M: jnp.ndarray  # mass matrix of res.mass_norm (N L, N L), real symmetric: area Gram, kinetic or E x B matrix
    H_bend: jnp.ndarray  # magnetic (field-line bending + compression) response [[B.b]]
    H_curv: jnp.ndarray  # block-diagonal [[n.(B.grad)B]] term
    mn: np.ndarray  # (L, 2) harmonic labels (m, n)
    fold: jnp.ndarray  # (R,) fold indicator of every region: positive unless the coordinates fold
    defect: jnp.ndarray  # largest discarded part of a convolution matrix (0 for exact stellarator symmetry)


def minor_radii(eq: EquilibriumData) -> np.ndarray:
    """Mean minor radius (regions + 1,) of the coordinate axis (zero) and of every interface, a^2 = |sum of
    m Rbc Zbs| over its harmonics: the toroidal average of the area of the cross-section, divided by pi."""
    rz = np.asarray(eq.rz)
    return np.sqrt(np.abs(np.sum(eq.m_np * rz[:, :, 0] * rz[:, :, 3], axis=1)))


def alfven_time(eq: EquilibriumData) -> float:
    """tau_A = R0 / B0 in units mu0 = rho = 1, with (R0, B0) of ``mist.mrxbalo.normalization``: R0 = (Rmax + Rmin) / 2
    of the outermost surface ``eq.rz[-1]`` (the computational boundary of a free-boundary equilibrium) and B0 the
    rms |B| on the innermost interface. An eigenvalue lambda of H on the kinetic or the E x B matrix is omega^2 in
    these units: the growth rate of an unstable mode is gamma tau_A = sqrt(-lambda) tau_A. Not traced."""
    R0, B0 = normalization(eq)
    return R0 / B0


def check(eq: EquilibriumData, res: Resolution, n0=None, wall=None):
    """``res.check(eq, n0, wall)`` for a resolution of this package. ``mist.Resolution`` holds the radial steps of
    MIST and is refused."""
    if not isinstance(res, Resolution):
        raise TypeError(f"res must be a mist2.Resolution, not {type(res).__module__}.{type(res).__qualname__}")
    res.check(eq, n0, wall)


def _program_key(res: Resolution) -> Resolution:
    """The part of a resolution that shapes the compiled program: everything but n0 and wall, which enter as
    numbers, and exb_pad, which no program of this key takes (``exb.Psi`` holds the window of psi), and with the
    order of the axis element written out. Calculations that differ only in n0 and wall share one compilation, as
    do the default axis order and the same order given as a number. mass_norm is kept: the kinetic matrix is
    another program."""
    kinetic = res.mass_norm == "kinetic"  # the one compiled program that takes the density
    return replace(res, n0=0, wall=1.0, axis_order=res.zernike_order, exb_pad=Resolution.exb_pad,
                   density=res.density if kinetic else "uniform", density_floor=res.density_floor if kinetic else 0.0)


def _mode_labels(res: Resolution, nfp: int, n0):
    """(L, 2) labels (m, n); a JAX array if the mode number is given as an array."""
    mn = res.labels(nfp)
    if n0 is None:
        return mn
    j = (mn[:, 1] - res.n0) // nfp
    return jnp.stack([jnp.asarray(mn[:, 0], dtype=float), n0 + jnp.asarray(j * nfp, dtype=float)], axis=1)


def assemble(eq: EquilibriumData, res: Resolution, n0=None, wall=None) -> Operator:
    """Assemble the interface Hessian H = H_bend + H_curv and the mass matrix M of res.mass_norm (real float64):
    the area matrix, block diagonal, or the kinetic or the E x B matrix, block tridiagonal (module docstring).

    n0, wall: optional values in place of res.n0 and res.wall. They may be JAX arrays, so the function can be
    mapped over them (``jax.vmap``) or differentiated with respect to them. Neither is part of the compiled
    program: changing them does not recompile.

    ``res.check(eq, n0, wall)`` is applied first. It cannot test a value that is traced (inside ``jax.jit``,
    ``jax.vmap`` or a derivative): there a toroidal mode number n = 0 gives NaN, and a wall outside (0, 1] or an
    equilibrium without stellarator symmetry (see ``defect``) a wrong H, without an error.

    fold (R,): the smallest min(J) max(J) over the radial Gauss nodes and the two ends of the elements of every
    region, with a negative sign also where the orientation sign(J) of a region differs from that of the axis
    region. Folded coordinates (interfaces that cross or are out of order) give a wrong H, finite or NaN, without
    an error: fold must be positive.

    Derivatives with respect to n0: H and M are differentiable; an eigenvalue of H on M only where it is simple.
    In the sector n0 = Nfp / 2 (mod Nfp) the harmonics (m, n) and (-m, -n) share the window and eigenvalues cross
    in pairs: an ordered eigenvalue has a kink there, automatic differentiation returns the slope of one branch,
    and the sum over the pair is differentiable.

    res.mass_norm = "exb": M is ``exb.mass_matrix(eq, res, n0=n0, wall=wall).M`` with the equilibrium field of the
    file ``eq.meta["path"]``; the rest is the result with the area matrix. n0, wall and the equilibrium must be
    numbers: under ``jax.jit``, ``jax.vmap`` or a derivative the call raises TypeError. ``defect`` is that of H:
    what judges this M, the difference of the file field from ``eq.bc`` on the faces and the discarded part of its
    weights, is in the result of ``exb.mass_matrix`` (``Mass.faces``, ``Mass.defect``); a face difference above
    ``exb.FACE_NOTICE`` is a UserWarning here.
    """
    check(eq, res, n0, wall)
    a = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    b = jnp.asarray(res.wall if wall is None else wall, dtype=float) if eq.free else None
    exb = res.mass_norm == "exb"
    key = _program_key(replace(res, mass_norm="area") if exb else res)
    H, M, Hbend, Hcurv, fold, defect = _assemble_jit(eq, key, a, b)
    if exb:
        from .exb import mass_matrix  # that module takes Resolution and the response of the regions from here

        M = jnp.asarray(mass_matrix(eq, res, n0=n0, wall=wall).M)
    return Operator(H, M, Hbend, Hcurv, _mode_labels(res, eq.nfp, n0), fold, defect)


class Convergence(NamedTuple):
    values: np.ndarray  # (k,) lowest eigenvalues of H on M (of res.mass_norm) at the resolution given
    finer: np.ndarray  # (k,) the same at ``resolution``
    change: np.ndarray  # (k,) (values - finer) / |finer|
    resolution: Resolution  # the next finer radial setting, ``res.finer()``

    @property
    def scaled(self) -> np.ndarray:
        """(values - finer) / max |finer|: the change on the scale of the k eigenvalues. ``change`` has no scale
        for an eigenvalue close to marginal stability, where |finer| vanishes."""
        return (self.values - self.finer) / np.abs(self.finer).max()


def convergence(eq: EquilibriumData, res: Resolution, k: int = 4, n0=None, wall=None, values=None) -> Convergence:
    """The k lowest eigenvalues of H on M at ``res`` and at the next finer radial setting ``res.finer()``, and
    their relative change: the test of the radial setting of a calculation.

    k: at least 1; a window with fewer eigenvalues gives them all. n0, wall: as in ``assemble``. values: the
    eigenvalues at ``res``, ascending, if they are known already (the assembly at ``res`` is then skipped), at
    least k of them or all.

    The change estimates the error of ``res``. Measured against converged blocks for the four lowest eigenvalues
    in the 22 windows of ``Resolution``, at settings from axis_order 8 with two elements to that of its rule:
    0.91 to 1.00 of the error where the error exceeds 1e-5, 0.38 to 1.1 of it between 1e-8 and 1e-5 (the axis
    element converges algebraically there). The finer setting of two elements with axis_order 8 takes 1.3 to 2.0
    times the time of that setting and 1.9 times its memory.
    """
    check(eq, res, n0, wall)
    if k < 1:
        raise ValueError("k must be a positive number of eigenvalues")
    k = min(k, (eq.regions - 1) * len(res.labels(eq.nfp)))
    if values is not None and np.size(values) < k:
        raise ValueError(f"values holds {np.size(values)} eigenvalues: the {k} lowest are compared")
    fine = res.finer()
    blocks = eq.interfaces if res.mass_norm == "area" else None  # the area matrix is block diagonal
    lowest = lambda r: np.asarray(generalized_eigh(*assemble(eq, r, n0, wall)[:2], blocks=blocks)[0][:k])
    b = lowest(fine)
    a = lowest(res) if values is None else np.asarray(values).reshape(-1)[:k]
    return Convergence(a, b, (a - b) / np.abs(b), fine)


def _map_regions(fn, args, batch):
    """fn over the leading axis of the arrays ``args``: all regions at once (batch None), or ``batch`` at a time,
    one batch after the other."""
    count = args[0].shape[0]
    if batch is None or batch >= count:
        return jax.vmap(fn)(args)
    full = count - count % batch
    out = jax.lax.map(jax.vmap(fn), tuple(a[:full].reshape((full // batch, batch) + a.shape[1:]) for a in args))
    out = tuple(x.reshape((full,) + x.shape[2:]) for x in out)
    if full < count:
        rest = jax.vmap(fn)(tuple(a[full:] for a in args))
        out = tuple(jnp.concatenate([x, y]) for x, y in zip(out, rest))
    return out


def _region_blocks(eq: EquilibriumData, res: Resolution, n0, wall):
    """Blocks of every region: Hloc (R, 2, 2, L, L) [face, eta], Cloc (R, 2, L, L), Mloc (R, L, L), fold (R,)
    and defect (R,). The basis tables, the Gauss rules and the element boundaries of the axis region are
    constants of the program; n0 and wall are numbers.

    res.mass_norm = "kinetic": Mloc is (R, 2, 2, L, L) [face, eta], the kinetic blocks of the plasma regions
    (``region.kinetic_blocks``) and zero in the vacuum region of a free-boundary equilibrium."""
    R = eq.regions
    kinetic = res.mass_norm == "kinetic"
    md, grid, w = window(eq, res, n0)
    tabs = tables(res, eq.nfp)
    blocks = [axis_blocks(eq, md, grid, w, tabs, res, kinetic)]
    if R > 1:
        # Outer end of the elements: 1, except in the vacuum region of a free-boundary equilibrium, where the
        # conducting wall may sit inside the region. alpha = 0 there, as on a fixed boundary.
        r_end = jnp.ones(R - 1)
        if eq.free:
            r_end = r_end.at[-1].set(wall)
        # a: inner, outer, mu, bc, r_end
        batch = element_batch(res, md.m.shape[0], res.order + 1, res.elements)
        fn = lambda a: annulus_blocks(eq, md, grid, w, tabs[1], res.elements, *a, kinetic=kinetic, batch=batch)
        args = (eq.rz[1:R], eq.rz[2 : R + 1], eq.mu[1:R], eq.bc[1:R], r_end)
        blocks.append(_map_regions(fn, args, res.region_batch))
    Hloc, Cloc, Mloc, sJ, fold, defect, *S0 = (
        jnp.concatenate([blocks[0][k][None]] + ([blocks[1][k]] if R > 1 else [])) for k in range(6 + kinetic))
    if kinetic:  # the area matrix of the inner face of a region is that of the outer face of the region inside
        P = eq.plasma_regions
        area = jnp.concatenate([jnp.zeros_like(Mloc[:1]), Mloc])
        Kloc = jax.vmap(partial(kinetic_blocks, md.n))(S0[0][:P], area[:P], area[1 : P + 1])
        if res.density != "uniform":
            Kloc = density_profile(eq, res)[:, None, None, None, None] * Kloc
        Mloc = jnp.concatenate([Kloc, jnp.zeros((R - P,) + Kloc.shape[1:])])
    # a region of the other orientation than the axis region is reported as folded
    return Hloc, Cloc, Mloc, jnp.minimum(fold, sJ * sJ[0] * jnp.abs(fold)), defect


@partial(jax.jit, static_argnames=("res",))
def _assemble_jit(eq: EquilibriumData, res: Resolution, n0, wall):
    R = eq.regions
    N = R - 1
    Hloc, Cloc, Mloc, fold, defect = _region_blocks(eq, res, n0, wall)
    L = Mloc.shape[-1]

    # Padded block indices: 0 = coordinate axis, 1..N = interfaces, N+1 = wall. Region i has faces (i, i+1).
    reg = np.arange(R)
    face_idx = np.stack([reg, reg + 1], 1)  # (R, 2): inner, outer face of each region
    fi = np.repeat(face_idx, 2, axis=1).reshape(R, 2, 2)  # [region, face, eta] -> face index
    ei = np.tile(face_idx, (1, 2)).reshape(R, 2, 2)  # -> eta index
    Hb = jnp.zeros((N + 2, N + 2, L, L)).at[fi.ravel(), ei.ravel()].add(Hloc.reshape(-1, L, L))
    Cb = jnp.zeros((N + 2, L, L)).at[face_idx.ravel()].add(Cloc.reshape(-1, L, L))
    Hb, Cb = Hb[1 : N + 1, 1 : N + 1], Cb[1 : N + 1]
    eye = jnp.eye(N)
    Hcurv = sym(jnp.einsum("ab,aij->aibj", eye, Cb).reshape(N * L, N * L))
    if res.mass_norm == "kinetic":  # scattered as Hloc: block tridiagonal
        Kb = jnp.zeros((N + 2, N + 2, L, L)).at[fi.ravel(), ei.ravel()].add(Mloc.reshape(-1, L, L))
        M = sym(Kb[1 : N + 1, 1 : N + 1].transpose(0, 2, 1, 3).reshape(N * L, N * L))
    else:
        M = sym(jnp.einsum("ab,aij->aibj", eye, Mloc[:N]).reshape(N * L, N * L))
    Hbend = sym(Hb.transpose(0, 2, 1, 3).reshape(N * L, N * L))
    return Hbend + Hcurv, M, Hbend, Hcurv, fold, jnp.max(defect)
