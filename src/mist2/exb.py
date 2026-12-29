"""E x B mass matrix of the relaxed regions (``Resolution.mass_norm = "exb"``).

Model. In a relaxed region the mass moves with the E x B drift, whatever the parallel electric field is. With
E = -d_t a - grad Phi and psi the time integral of the electrostatic potential Phi, the mass is displaced across
the field by xi_perp = B x (a + grad psi) / B^2, and the kinetic energy of density 1 is

    K = (1/2) int |(a + grad psi)_perp|^2 / B^2 dV       (mu0 = rho = 1; perp: perpendicular to the equilibrium B).

a is the static response of the region to the normal displacements eta of its faces, the one that defines H, and
psi is free inside the region. On a displaced face (a + grad psi)_tan = eta n x B, which fixes psi there; on a wall
psi = 0. The matrix on eta is the minimum over psi, region by region,

    eta' M eta = sum over the plasma regions of  min over psi of  int |(a + grad psi)_perp|^2 / B^2 dV,

the integrals over the angles as means, as in the area and kinetic matrices. The vacuum region of a free-boundary
equilibrium has no mass. M is block tridiagonal like the kinetic matrix, symmetric positive definite, and an
eigenvalue of H on M is omega^2 of this model in units mu0 = rho = 1. Stationarity in psi is
div[(a + grad psi)_perp / B^2] = 0, quasi-neutrality of the polarisation current; K does not change under
a -> a + grad g, psi -> psi - g.

Assumptions. (i) The perpendicular part of the ideal Ohm's law: across the field the mass moves with the E x B
drift. (ii) The parallel electric field is free: a . B carries no inertia, nothing moves along the field, and the
field may reconnect inside a region, as relaxation requires. (iii) Density 1 in every plasma region. (iv) The
static response: a is the response at zero growth rate, the one of H, not the response at the growth rate of
the mode. No pressure and no compression enter the inertia.

Ideal limit. On fields with a . B = 0 the functional is the kinetic energy of ideal MHD with perpendicular
inertia, xi_perp = B x a / B^2, and every interface imposes a . B = 0 where it lies: the model stands for ideal
MHD at zero pressure in the limit of many regions. Measured with mist2 (2026-12-07; the first two cases and the
stable one below are tests of tests/test_mist2_exb.py): five smooth force-free cylinders at zero pressure with a
conducting wall, one harmonic each, stepped into N Beltrami regions of equal width with a continuous field and
set up as tori of major radius 1e2 to 1e4. gamma = sqrt(-lambda) of the lowest mode of H on the E x B matrix
against the ideal growth rate of the smooth cylinder (radial equation, no relaxed model; R0 = 1e3, the same at
1e4 to 1e-6):

    regions N                            2        4        8        16       64       256      N -> infinity
    m = 1 kink, no resonant surface      +51 %    +12 %    +2.8 %   +0.29 %  -0.53 %  -0.58 %  -0.58 %
    m = 1 internal kink                  +109 %   +36 %    +8.4 %   +2.0 %   -0.03 %  -0.16 %  -0.17 %
    m = 1, pinch with field reversal     +535 %   +198 %   +140 %   +56 %    +3.6 %   -0.18 %  -0.44 %
    m = 2 internal mode                  +124 %   +41 %    +9.6 %   +2.4 %   +0.11 %  -0.03 %  -0.04 %
    m = 1, resonant on the axis          stable   +162 %   +44 %    +11 %    +0.76 %  +0.04 %  -0.003 %

The rate does not tend to the ideal one: it comes down as the regions multiply, at second order in 1 / N, to a
limit 0.003 % to 0.58 % below it (last column: the ideal energy on the kinetic energy of the displacement in the
surface at its static value, computed for the smooth cylinder; the extrapolation of mist2 from 64, 128 and 256
regions gives it to 2e-6, the pinch, not yet at second order there, to 5e-5). The distance of the limit from the
ideal rate is assumption (iv). The pinch is below the ideal rate at 256 regions only, and the case resonant on
the axis is above it at every N computed: its limit of -0.003 % is the computed one, and the extrapolation
(-0.0032 % with an error of 0.0035 %) does not by itself show a rate below the ideal one. A few per cent of the
ideal rate need 8 regions (kink), 16 (the two internal modes), 32 (resonant on the axis) and 64 (pinch); with 2
regions the cases are 51 % to 535 % above it, or stable. With another placement of the interfaces the numbers at
few regions change (internal kink at 2 regions: +97 % with the resonant surface at the middle of its region,
-5 % with an interface on it); the limit is the same as far as the ladders reach (internal kink, surface at the
middle: to 8e-6 from 32, 64 and 128 regions).

The excess at few regions is not an error of the matrix: the relaxed regions are a different plasma, and the
eigenvalue of mist2 is that of the 1D static problem of the same stepped cylinder to the toroidicity (at most
5.2e-4, 5.2e-6, 5.2e-8 at R0 = 1e2, 1e3, 1e4 over the 77 unstable stepped equilibria of the five cases, three
placements of the interfaces; three harmonics in place of one change it by 3.5e-6 at R0 = 1e3, and the finer
radial setting changes H and M by 1e-14). What the static response costs at few regions was measured in one
dimension only, against the same inertia with the response at the growth rate: 0.2 % to 17 % of the rate at 2
regions of equal width, 0.007 % to 2.7 % at 8.

What this limit does and does not test. It tests the static response and the data of psi on the faces. It does
not test the projection of assumption (ii): on these cylinders the minimisation over psi leaves almost nothing
along B, and the inertia of the whole of a + grad psi in place of its perpendicular part changes the rate of the
kink by 6.7e-4 at 2 regions, 7e-5 at 4, 5e-6 at 8 and 2e-8 at 64 (4e-4 to 1e-8 for the internal kink). The
projection is tested against the 1D solver in three Beltrami regions with shear, where it changes the region
matrices by 2e-5 to 4e-4. It is small on the files as well: the six lowest eigenvalues change by at most 9e-6
(tokamak), 2.6e-4 (W7-X vacuum) and 3.8e-4 (NCSX at full pressure) in the reference windows. Where assumption
(ii) decides is not the inertia but H: the regions let the field reconnect.

The kinetic matrix (``operator``) is another model: an incompressible fluid that the field does not hold, no
Ohm's law, the potential flow of least energy. On the same cylinders its rate is above the E x B rate at every N
(lowest mode of the 95 unstable stepped equilibria, by 6e-6 to 67 %) and ends 1.3 % to 11.7 % above the ideal one
(+11.7 %, +5.6 %, +1.3 %, +4.1 %, +8.1 % in the order of the table). This order is one of the cylinder: on the
tokamak the E x B rate is the larger one. In a uniform field the E x B matrix is the kinetic one without the flow
along the field (the eigenvalues of M_exb on M_kinetic are below 1: 0.0046 to 0.18 for m = 0 and 0.38 to 0.996
for the other harmonics of the test); with shear there is no order between them (1e-4 to 8 on the files). The
area matrix has the sign and no rate.

When a growth rate is not physical, under this matrix and under the kinetic one:
- a mode that exists through reconnection inside a region. A sixth cylinder (m = 2, resonant surface at mid
  radius) is stable in ideal MHD, and H has a negative eigenvalue or not by the width of the region that holds the
  surface and by where the surface lies in it: with equal widths at 2, 4, 8, 32 and 64 regions (surface at 0.18 to
  0.74 of the region) and not at 16, 128 and 256 (at 0.87 to 0.99); with an interface on the resonant radius of
  the smooth cylinder at every N from 2 to 64 (the surface of the stepped field is then 0.4 % to 17 % of a width
  inside the region beside it). With the surface near the middle, the rate follows the width d, which the
  equilibrium does not fix: 0.065, 0.036, 0.017, 0.0068, 0.0026, 0.00096, 0.00035 for d = 0.4 down to 0.00625 by
  halves (the other regions 1 / 128 wide), as d^1.4 over the last three and still falling at the smallest d
  measured; at one width the place changes it as much (1 / 32: 0.0014 at 0.74 of the region, 0.0036 at the middle,
  0.00055 at 0.007), and with equal widths the rate is 0.00137 at 32 and at 64 regions alike. The two matrices
  agree on it to 4.9e-3 at d = 0.4 and 4.3e-6 at 0.00625. That no fixed matrix on eta can give such a mode a rate
  of the equilibrium is an argument (the rate is set by H, whose negative eigenvalue goes to zero with d), not a
  measurement: two matrices were measured. The same kind of mode appears beside the ideal one: with a resonant
  surface in the plasma or on the axis H has a second negative eigenvalue in 24 of the 79 stepped equilibria of
  the five cases (equal widths: internal kink at 32 and 64 regions, m = 2 mode at 4, 16 and 64, the case resonant
  on the axis at 64, 128 and 256; resonant surface at the middle of its region: m = 2 mode at every N from 4 to
  128; interface on it: internal kink and m = 2 mode at every N from 4 to 64), each smooth cylinder having one
  ideal mode. Its rate falls with N (7.8e-2 to 1.0e-4), the two matrices agree on it to 1.6e-2 at worst and 2e-5
  at best, and its weight is on the interface next to the resonant surface (internal kink, 32 regions: 0.89). The
  table and the limits above are those of the lowest mode;
- few and wide regions: the first columns of the table. The files of the repository have 2 (W7-X vacuum),
  6 (NCSX) and 8 (tokamak) plasma regions; no ideal reference exists for them, and the limit of many regions
  was measured on the cylinder alone;
- a window of eta that is not converged. NCSX at full pressure has 0, 2, 1, 2, 3 and 10 negative eigenvalues in
  the windows (5, 1), (8, 2), (11, 2), (14, 2), (11, 3) and the field-aligned one (m from 14 to 30, j from 3 to
  8), under every matrix; over the 24 unstable spectra of its pressure scan the E x B rate of the lowest mode is
  0.855 to 0.998 of the kinetic one, a number of the window each time. No growth rate and no marginal pressure
  of NCSX follows from either matrix. The count need not converge as the window widens: the transform of the
  six regions spans -0.675 to -0.441, and a wider window admits further harmonics that are resonant inside a
  region. The lowest eigenvalue of W7-X in vacuum (stable) is not converged in the window either.

What can be told about a mode: where it is resonant. A harmonic (m, n) of eta is resonant in a region where
m <J B^theta> + n <J B^zeta> changes sign (angular means of the interior field; on the stepped cylinders this is
the zero of m Bth / r + k Bz to 5e-7 in radius). The share of |v|^2 of a mode on pairs (interface, harmonic) whose
harmonic is resonant in a plasma region next to that interface is 0.00 and 0.01 for the ideal kink and internal
kink of the cylinders and 0.52 to 0.89 for the reconnecting modes (the second mode of the internal kink, the
mode of the stable cylinder). With several harmonics no threshold was calibrated, and the share says where a mode
sits, not whether ideal MHD has it. Measured on the files (default settings, windows as named):
- tokamak, |m| <= 10 to 26: two negative eigenvalues in every window (-5.253e-6 and -1.908e-6 from |m| <= 18
  on). The first is led by (m, n) = (2, 1) on the innermost interface, resonant in the second region at 0.027
  of its width from that interface (share 0.49); the second by (4, 1) on the seventh, resonant in the outermost
  plasma region at 0.14 of its width (share 0.55 to 0.57). Both are of the resonance class of the reconnecting modes of
  the cylinder; so are the two lowest stable modes (0.58, 0.78). Whether ideal MHD has them was not established,
  and their rates (gamma tau_A = 0.0496 and 0.0288 in |m| <= 10) are numbers of the model on this file: finite
  pressure, a torus, 8 regions, no ideal reference;
- NCSX at full pressure. (8, 2): the lowest mode is led by the newly admitted (8, 5) on the fourth interface,
  resonant in the fifth region at 0.37 of its width (share 0.59), and the lowest mode of (5, 1), led by
  (-2, -1) and resonant in the first three regions (0.81), has become negative. (11, 2): the (8, 5) mode is no
  longer negative, and the (-2, -1) mode has taken up the new (-9, -4), resonant at 0.02 of the first region
  from its outer face (0.60). (11, 3): the new lowest mode is led by (3, 2) on the outermost interface, resonant
  at 0.11 of the fifth region from it (0.39). (14, 2): the mode that enters, with the largest rate of the centred
  windows, sits on the outermost interface with (-10, -7) and (-9, -7), which are not resonant next to it (0.13).
  Field-aligned window: the ten negative modes have shares of 0.12 to 0.39 and the three lowest (-0.30 to
  -0.28) are led by harmonics that are not resonant next to their interface;
- W7-X in vacuum: stable in (3, 2), (6, 3) and (9, 4); the lowest mode is another one in each window, in
  (9, 4) led by (7, 6), resonant in the axis region (0.60).
The part of the minimiser along B does not tell the two kinds apart either: P = int |(a + grad psi).B|^2 / B^4 dV
over int |(a + grad psi)_perp|^2 / B^2 dV is 4e-8 to 7e-7 on the ideal modes of the cylinder and 1e-8 to 3e-6 on
the reconnecting ones, 1e-6 to 9e-6 on the tokamak, 5e-6 to 4e-4 on W7-X and 7e-6 to 4e-4 on NCSX (measured
with the code of the study at the discretisation of this module, whose region matrices it gives to 3e-15); why
the stellarators are ten to a hundred times above the tokamak was not examined.

Not covered: pressure. Every cylinder of the evidence has zero pressure, and on NCSX at finite beta nothing is
converged. Which ideal problem the model tends to with pressure has not been measured with mist2. Not covered
either: a density that differs from region to region (``Resolution.density``: the matrix takes it, and no rate
with it has been compared with an ideal one), a density that varies inside a region, the sector n = 0, a region
beyond its own relaxation threshold (H does not hold its interior mode), and the limit of many regions in a torus:
no rate of this module has been compared with an ideal one in a torus or in three dimensions.

Response and gauge. mist2 holds the response in the gauge a_zeta = 0: a_theta = alpha, the spectral-element
solution (``fields._coefficients_jit``), and a_r = i beta from the elimination of ``node``, beta = -N^-1 J b^theta
(``fields.tangential``). On a displaced face the potential of the ideal displacement is a_theta = -Cz eta,
a_zeta = Ct eta, and mist2 has a = that + grad chi with chi = -(i N)^-1 Ct eta (``region``). So psi = -chi on the
face: with psi = i s,

    s = -N^-1 Ct eta on a displaced face,   s = 0 on a wall,   nothing imposed on the coordinate axis.

Real arithmetic. With c = a + grad psi, c_r = i u, c_theta = t, c_zeta = z,

    u = beta + d_r s,   t = alpha - M s,   z = -N s,

all real for a stellarator-symmetric equilibrium. The weights |J| (g^ij - B^i B^j / B^2) / B^2 are formed on the
angular grid from the frame of ``mist.geometry`` and the interior field J B^i, and projected on the window of psi
(``fourier.project``): the rr, theta theta, theta zeta and zeta zeta ones are even, their convolution matrices W
real symmetric; the r theta and r zeta ones are odd, i times the real antisymmetric A_t, A_z. Then

    c* W c = u' Wrr u + 2 u' (A_t t + A_z z) + t' Wtt t + 2 t' Wtz z + z' Wzz z,

a positive semidefinite form of the grid values, whatever the grid. The parts that symmetry requires to vanish
are discarded and their size is returned (``Mass.defect``). The interior coefficients of s are eliminated by one
Cholesky factorisation per region, of size (radial functions x harmonics of psi)^2, one region after the other.

Discretisation of psi (``discretisation``). Harmonics: the window of eta and ``Resolution.exb_pad`` more on each
side of m and of j (the weights couple harmonics, and the response of eta drives psi outside the window of eta).
Radial: the elements of alpha, with integrated Legendre functions two degrees above ``Resolution.order`` on the
annular elements and, on the axis element, the Zernike-type functions of ``radial.zernike`` for a scalar (leading
power rho^|m|, a free value on the axis for m = 0), two more than ``Resolution.zernike_order``.

Interior field (``SpectreField``). J B^i = (d_theta A_zeta - d_zeta A_theta, -d_r A_zeta, d_r A_theta) from the
vector potential that SPEC and SPECTRE write (group vector_potential): in volume v, A_theta = sum_i sum_l
Ate[i, l] T_li(s) cos(m_i theta - n_i zeta) (Aze for A_zeta; Ato, Azo with sin), s in [-1, 1], with

    annular volumes   T_0 = 1, T_l = (cheb_l(s) - (-1)^l) / (l + 1), the same for every harmonic;
    axis volume       sbar = (s + 1) / 2: the Zernike polynomials R_l^m(sbar), l = m, m + 2, ... <= Lrad, recombined
                      as R_l^0 - (-1)^(l/2) (l >= 2) for m = 0 and R_l^1 - (-1)^((l-1)/2) (l + 1)/2 sbar (l >= 3)
                      for m = 1, all divided by l + 1.

The radial coordinate of ``mist.geometry`` is r = sbar in every volume. An equilibrium built from arrays has no
file: its field is given as an object with the method ``JB(i, r, theta, zeta) -> (K, 3, npts)`` of ``SpectreField``.
Every field is tested on the faces before it is used (``check_field``): refused beyond ``FACE_TOLERANCE`` = 1e-3
of rms |B|, and ``mass_matrix`` warns beyond ``FACE_NOTICE`` = 1e-8, where the matrix carries up to twice the
difference.

Measured (tests/test_mist2_exb.py; A100, double precision). The cylinder in a torus of major radius R0: the blocks
of the regions against the closed form of the uniform axial field and against a 1D solver in Beltrami regions with
shear, 3.4e-4 at R0 = 1e2 and 3.4e-8 at 1e4, the toroidicity, proportional to R0^-2. A gradient added to the
response changes the region matrices by 1e-11 at most (cylinder, tokamak, W7-X, NCSX), and the axis region in
coordinates whose axis is displaced by 0.3 of its radius gives the matrix of the centred ones to 7e-16. The six
lowest eigenvalues of H on M, relative to the largest of them, on the tokamak (n0 = 1, |m| <= 10), W7-X vacuum
(n0 = 1, |m| <= 3, |j| <= 2) and NCSX at full pressure (n0 = -1, |m| <= 5, |j| <= 1):

    pad of the window of psi        (3, 2)    (4, 3)    (6, 3)    (8, 4)    against (12, 6)
    tokamak                         2.3e-7    9.5e-8    2.8e-9    1.3e-10
    W7-X vacuum                     1.3e-2    3.4e-3    7.8e-4    1.7e-4
    NCSX                            4.8e-3    2.4e-3    8.0e-4    2.6e-4

The window of psi is what converges last on a stellarator (the pad (12, 6) is itself converged to about 1e-4 there),
and from one side: fewer harmonics of psi give a larger M and eigenvalues nearer to zero. A pad of more than 3 in j
changes less than 1e-4. These windows are centred on m = 0. In the field-aligned window of NCSX at full pressure (m
from 14 to 30, j from 3 to 8, n0 = -1) the default pad (6, 3) is not converged: against the pad (10, 5) it leaves
1.1e-2 of the eigenvalue on the six lowest (5.8e-3 of the largest of them), and the last step, (8, 4) to (10, 5), still
moves them by 3.3e-3 (1.8e-3), with no sign of saturation. The radial functions of psi against six more degrees in the
annular elements and ten more in the axis element: 1.0e-11, 1.9e-6 and 1.2e-10 at two degrees above those of alpha,
3.5e-9, 6.3e-5 and 4.5e-8 at the degrees of alpha; the number of Gauss points has no effect (1e-8 of M from three fewer
to four more per annular element, from eight fewer to eight more in the axis element). Repeated call in these windows,
33, 209 and 207 harmonics of psi: 56 ms, 107 ms and 0.41 s, at 0.13 to 0.26 GB of device memory.

Cost in large windows. The matrix of the psi problem of a region is held and factorised dense over all its elements,
8 (radial functions x harmonics of psi)^2 bytes, although only neighbouring elements couple: 26 GB for 1007
harmonics of psi with 57 radial functions (W7-X, |m| <= 20, |j| <= 6 of eta, five elements), where the program of
H takes 5.7 GB. More elements cost memory quadratically; orders cost less than elements.

What the file field limits. The model takes the interior field of the file as a Beltrami field. Where it is not, the
matrix carries a term of second order in the residual of curl B = mu B: the rigid shift of a plasma, for which v' M
v <= int |xi_perp|^2 dV holds exactly, exceeds that integral by 3.6e-4 on the SPEC file G3V08L3Fi (Lrad = 4,
residual up to 0.056 of B over the minor radius, whatever the window and the radial setting), and stays 4.9e-5 below
it on the tokamak. On the cylinder as a torus, sector n0 = 1, the shift carries the integral to 6e-15 with the
uniform axial field (B_phi = R0 / R, a vacuum field of the torus exactly; a test) and exceeds it by 4.1e-3 with
shear, the same at R0 = 1e2, 1e3 and 1e4: that field is a Beltrami field of the torus to order 1 / R0 only, and the
wavenumber of the shift along the axis is 1 / R0 as well. The excess is in the annular region (+4.6 %; the axis
region is 3.8 % below), whose blocks in that sector differ from those of the straight cylinder by 2.6 % at every R0,
where the axis region has them to 7e-7 at R0 = 1e2 and 1e-8 at 1e4: the toroidicity of order R0^-2 of the
measurements above holds at a fixed axial wavenumber. That the residual of the field causes the excess is inferred from these numbers; a sheared field
that is a Beltrami field of a torus of large aspect ratio was not built. The NCSX files at finite pressure have such
a layer at the outer face of the axis region, where the Jacobian of the coordinates falls to 1.6e-2 of its mean and
the face field differs from eq.bc (``face_errors``): their E x B eigenvalues carry an uncertainty of order 1e-4 from
it, an estimate from the scaling on G3V08L3Fi (0.1 residual^2), not a measurement.
"""
from __future__ import annotations

import warnings
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import NamedTuple

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import cho_factor, cho_solve

from mist import geometry as geo
from mist.io import EquilibriumData

from . import radial
from .element import stiffness
from .fields import _alpha, _coefficients_jit, _tangential
from .fourier import angles, project, window
from .node import sym
from .operator import Resolution, _program_key, _traced, check, density_profile
from .region import axis_edges

FACE_TOLERANCE = 1e-3  # largest tangential field of ``face_errors`` that ``check_field`` passes, over rms |B|
FACE_NOTICE = 1e-8  # the largest one that ``mass_matrix`` takes without a warning


class SpectreField:
    """Interior equilibrium field of a SPEC or SPECTRE file from its vector potential (module docstring)."""

    def __init__(self, path):
        self.path = str(path)
        with h5py.File(path, "r") as h:
            if "vector_potential" not in h:
                raise ValueError(f"{self.path} has no group vector_potential: the E x B matrix takes the equilibrium "
                                 "field inside the regions from it")
            p, o, v = h["input/physics"], h["output"], h["vector_potential"]
            nvol = int(np.ravel(p["Nvol"][()])[0])
            volumes = nvol + int(np.ravel(p["Lfreebound"][()])[0])
            self.mu = np.zeros(volumes)  # as ``mist.io`` reads it: none in the vacuum region
            self.mu[:nvol] = np.ravel(o["mu"][()])[:nvol]
            self.mpol = int(np.ravel(p["Mpol"][()])[0])
            self.lrad = np.ravel(p["Lrad"][()]).astype(int)[:volumes]
            self.m, self.n = np.ravel(o["im"][()]).astype(int), np.ravel(o["in"][()]).astype(int)
            A = np.stack([np.asarray(v[k][()], dtype=float) for k in ("Ate", "Ato", "Aze", "Azo")])
        start = np.concatenate([[0], np.cumsum(self.lrad + 1)])
        if A.shape[1:] != (self.m.size, start[-1]):
            raise ValueError(f"{self.path}: vector potential of shape {A.shape[1:]}, not (harmonics, sum of "
                             f"Lrad + 1) = {(self.m.size, int(start[-1]))}")
        self.A = [A[:, :, a:b] for a, b in zip(start[:-1], start[1:])]  # per volume (4, mn, Lrad + 1)

    def basis(self, i: int, r):
        """T and dT / dr (K, mn, Lrad_i + 1) of every harmonic of volume i at the radii r (K,)."""
        if i == 0:
            Z = _zernike(r, self.lrad[0], self.mpol)[:, self.m]  # (Lrad + 1, mn, 2, K)
            return Z[:, :, 0].transpose(2, 1, 0), Z[:, :, 1].transpose(2, 1, 0)
        T = _chebyshev(2 * r - 1, self.lrad[i])  # (Lrad + 1, 2, K); d / dr = 2 d / ds
        shape = (r.size, self.m.size, self.lrad[i] + 1)
        return np.broadcast_to(T[:, 0].T[:, None], shape), np.broadcast_to(2 * T[:, 1].T[:, None], shape)

    def JB(self, i: int, r, theta, zeta):
        """J B^r, J B^theta, J B^zeta (K, 3, npts) at the radii r (K,) of region i on the points theta, zeta."""
        T, dT = self.basis(i, np.atleast_1d(np.asarray(r, dtype=float)))
        te, to, ze, zo = np.einsum("aml,kml->akm", self.A[i], T)
        dte, dto, dze, dzo = np.einsum("aml,kml->akm", self.A[i], dT)
        arg = np.asarray(theta)[:, None] * self.m - np.asarray(zeta)[:, None] * self.n
        cos, sin = np.cos(arg).T, np.sin(arg).T
        return np.stack([(self.m * zo + self.n * to) @ cos - (self.m * ze + self.n * te) @ sin,
                         -(dze @ cos + dzo @ sin), dte @ cos + dto @ sin], axis=1)


def _chebyshev(s, lrad: int):
    """Values and d / ds (lrad + 1, 2, K) of the radial functions of an annular volume at the points s (K,)."""
    T = np.zeros((lrad + 1, 2, s.size))
    T[0, 0] = 1.0
    if lrad >= 1:
        T[1, 0], T[1, 1] = s, 1.0
    for l in range(2, lrad + 1):
        T[l] = 2 * s * T[l - 1, 0] - T[l - 2, 0], 2 * T[l - 1, 0] + 2 * s * T[l - 1, 1] - T[l - 2, 1]
    T[1:, 0] -= ((-1.0) ** np.arange(1, lrad + 1))[:, None]
    return T / np.arange(1, lrad + 2)[:, None, None]


def _zernike(r, lrad: int, mpol: int):
    """Values and d / dr (lrad + 1, mpol + 1, 2, K) of the radial functions of the axis volume at r = sbar (K,)."""
    Z = np.zeros((lrad + 1, mpol + 1, 2, r.size))
    rm, rm1 = np.ones_like(r), np.zeros_like(r)  # r^m, r^(m - 1)
    for m in range(mpol + 1):
        if lrad >= m:
            Z[m, m] = rm, m * rm1
        if lrad >= m + 2:
            Z[m + 2, m] = (m + 2) * rm * r**2 - (m + 1) * rm, (m + 2) ** 2 * rm * r - (m + 1) * m * rm1
        for n in range(m + 4, lrad + 1, 2):
            f1, f2 = n / (n * n - m * m), 4.0 * (n - 1)
            f3, f4 = (n - 2 + m) ** 2 / (n - 2) + (n - m) ** 2 / n, ((n - 2) ** 2 - m * m) / (n - 2)
            Z[n, m] = (f1 * ((f2 * r**2 - f3) * Z[n - 2, m, 0] - f4 * Z[n - 4, m, 0]),
                       f1 * (2 * f2 * r * Z[n - 2, m, 0] + (f2 * r**2 - f3) * Z[n - 2, m, 1] - f4 * Z[n - 4, m, 1]))
        rm1, rm = rm, rm * r
    for n in range(2, lrad + 1, 2):
        Z[n, 0, 0] -= (-1) ** (n // 2)
    if mpol >= 1:
        for n in range(3, lrad + 1, 2):
            c = (-1) ** ((n - 1) // 2) * ((n + 1) // 2)
            Z[n, 1] -= np.stack([c * r, c + 0 * r])
    return Z / np.arange(1, lrad + 2)[:, None, None, None]


@partial(jax.jit, static_argnames=("res",))
def _face_errors(eq: EquilibriumData, res: Resolution, JB):
    """``face_errors`` from the field JB (R, 2, 3, npts) at r = 0 and r = 1 of every region."""
    R = eq.regions
    theta, zeta, _ = angles(eq, res)
    w = geo.wave(eq, theta, zeta)
    weight = jnp.asarray(np.where((eq.m_np == 0) & (eq.n_np == 0), 1.0, 2.0))

    def face(inner, outer, power, r, bc_side, jb):
        f = geo.frame(eq, w, *geo.coefficients(inner, outer, power, r))
        g = jnp.einsum("pai,pbi->pab", f, f)
        cov = jnp.einsum("pab,bp->pa", g[:, 1:], jb) / geo.det3(f)[:, None]  # B_theta, B_zeta of the field
        kept = jnp.real(w @ (weight[:, None] * (jnp.conj(w).T @ cov) / w.shape[0]))  # on the harmonics of eq.bc
        ref = jnp.stack([jnp.real(w @ (bc_side[:, 0] - 1j * bc_side[:, 1])),
                         jnp.real(w @ (bc_side[:, 2] - 1j * bc_side[:, 3]))], axis=-1)
        inv = geo.inv2(g[:, 1:, 1:])
        size = lambda d: jnp.einsum("pa,pab,pb->p", d, inv, d)
        scale = jnp.maximum(jnp.mean(size(ref)), jnp.mean(size(kept)))
        return jnp.sqrt(jnp.max(size(kept - ref)) / scale), jnp.any(bc_side != 0)

    power = jnp.asarray(np.stack([geo.radial_power(eq, min(i, 1)) for i in range(R)]), dtype=float)
    side = lambda s: jax.vmap(face)(eq.rz[:R], eq.rz[1:], power, jnp.full(R, float(s)), eq.bc[:, s], JB[:, s])
    (e0, g0), (e1, g1) = side(0), side(1)
    return jnp.stack([e0, e1], axis=1), jnp.stack([g0, g1], axis=1)


def face_errors(eq: EquilibriumData, res: Resolution, field) -> np.ndarray:
    """Tangential field of ``field`` on the two faces of every region against the one-sided field ``eq.bc``:
    the largest |B_tan - B_tan of eq.bc| over the angular grid of ``res`` (surface metric) over the rms |B| of the
    face (the larger of the two fields), after the projection of the covariant components of ``field`` on the
    harmonics that the equilibrium holds (the file stores the face field truncated to them). (R, 2); NaN on the two
    faces that are not tested, the coordinate axis and the computational boundary of a free-boundary equilibrium
    where it holds no field harmonics; inf where the field is not finite. A face of ``eq.bc`` without harmonics
    anywhere else is a difference of order 1. A ``SpectreField`` of fewer volumes than the equilibrium has regions
    raises ValueError.

    Measured on the equilibria of the repository (grid 48 to 96): below 1e-10 on the SPECTRE files of the
    tokamak, of W7-X and of NCSX in vacuum and at zero pressure and on the SPEC file G3V08L3Fi (1.5e-14 on W7-X,
    8.6e-12 on G3V08L3Fi, 2.7e-11 on NCSX at grid 48 and 7e-13 from grid 64), 9e-16 for the analytic field of the
    cylinder. The NCSX files at finite pressure are the exception, on one face, the outer one of the axis region:
    1.7e-8 to 2.7e-4 over the pressures of the NCSX scan in tests/data (3.6e-6 at full pressure), in the highest
    stored harmonics and at every grid, and below 8e-11 on all their other faces. Before the projection the
    difference is the Fourier truncation of the stored face field, up to 3e-2.
    """
    if isinstance(field, SpectreField) and len(field.A) < eq.regions:
        raise ValueError(f"{field.path} is not the file of this equilibrium: {len(field.A)} volumes, "
                         f"{eq.regions} regions")
    theta, zeta, _ = angles(eq, res)
    theta, zeta = np.asarray(theta), np.asarray(zeta)
    JB = np.stack([field.JB(i, np.array([0.0, 1.0]), theta, zeta) for i in range(eq.regions)])
    errors, given = (np.array(x) for x in _face_errors(eq, _grid_key(res), jnp.asarray(JB)))
    tested = np.ones_like(given)
    tested[0, 0] = False
    tested[-1, 1] = given[-1, 1] or not eq.free
    return np.where(tested, np.where(np.isfinite(errors), errors, np.inf), np.nan)


def check_field(eq: EquilibriumData, res: Resolution, field) -> float:
    """Raise ValueError unless ``field`` is the field of the equilibrium on the faces of its regions: the largest
    of ``face_errors``, which is returned, must not exceed ``FACE_TOLERANCE`` = 1e-3, and the Beltrami multipliers
    of a ``SpectreField`` must be ``eq.mu`` to the same relative tolerance.

    This catches a file of another layout, the file of another equilibrium, and an equilibrium whose interfaces,
    face field or multipliers were changed after loading by more than the tolerance (``mist.implicit``: its state
    keeps the path of the file it started from). It does not prove the field: below the tolerance an equilibrium
    that was changed passes with the field of its file, and the matrix is then wrong by up to about twice the
    difference. Measured on the tokamak (|m| <= 4): ``eq.bc`` times 1 + 5e-4, a face difference of 6.2e-4 (the
    largest over the rms), changes the matrix by 1.0e-3 of itself, 1.6 times the number returned (the response
    follows eq.bc, the weights 1 / B^2 the file); times 1 + 2e-3 it is refused at 2.5e-3. The interior J B^theta
    alone times 1 + 3e-4, a face difference of 3.3e-5 in a field that is mostly toroidal, changes it by 5.8e-6.
    ``mass_matrix`` therefore warns above ``FACE_NOTICE`` = 1e-8, which every file of the repository meets
    (``face_errors``) but those of NCSX at finite pressure, the reason for a tolerance of 1e-3 (2.7e-4 on one face
    at 1.1 times the pressure). mu enters the matrix weakly (mu of the tokamak times 1 + 1e-4 changes it by
    7.5e-7) and is not part of the number returned.
    """
    errors = face_errors(eq, res, field)
    region, side = np.unravel_index(np.nanargmax(errors), errors.shape)
    name = getattr(field, "path", "the field given")
    if errors[region, side] > FACE_TOLERANCE:
        raise ValueError(f"{name} is not the interior field of this equilibrium: on the {('inner', 'outer')[side]} "
                         f"face of region {region} its tangential field differs from eq.bc by "
                         f"{errors[region, side]:.1e} of rms |B| (tolerance {FACE_TOLERANCE:.0e})")
    if isinstance(field, SpectreField):
        mu = np.asarray(eq.mu)
        off = np.abs(field.mu[: mu.size] - mu)
        if off.max() > FACE_TOLERANCE * np.abs(mu).max():
            raise ValueError(f"{name} is not the interior field of this equilibrium: mu of region "
                             f"{int(np.argmax(off))} is {field.mu[np.argmax(off)]:.8g} in the file and "
                             f"{mu[np.argmax(off)]:.8g} in eq.mu")
    return float(errors[region, side])


class Psi(NamedTuple):
    """Discretisation of the gauge function psi."""

    window: Resolution  # harmonics of psi: the window of eta and exb_pad more on each side (grid of eta)
    order: int  # degree of the annular elements
    quad: int  # Gauss points per annular element
    axis_order: int  # interior functions per harmonic of the axis element
    axis_quad: int  # Gauss points in r^2 of the axis element


def discretisation(res: Resolution, eq: EquilibriumData) -> Psi:
    """The discretisation of psi that follows ``res``: the window ``res.exb_window``, annular elements of degree
    order + 2 with order + 6 Gauss points, an axis element of zernike_order + 2 interior functions with
    zernike_order + 10 + ceil(Mp / 2) Gauss points in r^2, Mp the largest |m| of psi. The two degrees above
    those of alpha are measured in the module docstring: 1.9e-6 on the eigenvalues of W7-X, 6.3e-5 without them."""
    win = _grid_key(res.exb_window(eq.axisymmetric))
    order, axis_order = res.order + 2, res.zernike_order + 2
    Mp = int(np.abs(win.labels(eq.nfp)[:, 0]).max())
    return Psi(win, order, order + 4, axis_order, axis_order + 8 + (Mp + 1) // 2)


def _radial_key(res: Resolution) -> Resolution:
    """The element boundaries of ``res`` alone: the key of ``_region_mass``, which takes the rest from ``Psi``."""
    return Resolution(elements=res.elements, axis_radius=res.axis_radius, axis_elements=res.axis_elements)


def _grid_key(res: Resolution) -> Resolution:
    """The window and the angular grid of ``res`` alone: the key of the programs that take nothing else of it."""
    return Resolution(m0=res.m0, n0=0, band=res.band, grid=res.grid, m_range=res.m_range, j_range=res.j_range)


def _embedding(res: Resolution, psi: Psi, nfp: int) -> np.ndarray:
    """Positions (L,) of the harmonics of eta in the window of psi."""
    position = {(int(m), int(n) - psi.window.n0): k for k, (m, n) in enumerate(psi.window.labels(nfp))}
    return np.array([position[int(m), int(n) - res.n0] for m, n in res.labels(nfp)])


def _edges(res: Resolution, axis: bool) -> np.ndarray:
    """Boundaries of the annular elements of the axis region or of another plasma region."""
    return axis_edges(res) if axis else np.linspace(0, 1, res.elements + 1)


def _annular_rule(psi: Psi):
    """Gauss rule on [-1, 1] and the annular functions of psi at its points: x, wx, phi, dphi."""
    x, wx = radial.gauss(psi.quad)
    return x, wx, *radial.lobatto(psi.order, x)


def _axis_rule(psi: Psi, nfp: int):
    """Rule in rho on [0, 1] and the axis functions of psi at its points: rho, wq, Z, dZ (Lp, nq, axis_order + 1)."""
    rho, wq = radial.axis_rule(0, 0, psi.axis_quad)
    return rho, wq, *radial.zernike(psi.window.labels(nfp)[:, 0], psi.axis_order, rho, scalar=True)


def nodes(res: Resolution, psi: Psi, axis: bool):
    """Radii of the Gauss nodes of psi in the axis region or in another plasma region: those of the axis element
    (nq,) and of the annular elements (E, nq); None where there is none."""
    edges = _edges(res, axis)
    x = _annular_rule(psi)[0]
    annular = edges[:-1, None] + np.diff(edges)[:, None] * (x + 1) / 2 if edges.size > 1 else None
    return (res.axis_radius * radial.axis_rule(0, 0, psi.axis_quad)[0] if axis else None), annular


@partial(jax.jit, static_argnames=("res",))
def _face_data(eq: EquilibriumData, res: Resolution, n0):
    """-N^-1 Ct (R, 2, L, L) of the two faces of every region: s on a face per unit eta (the coordinate axis: NaN)."""
    R = eq.regions
    md, grid, w = window(eq, res, n0)

    def face(inner, outer, power, r, bc_side):
        F = geo.face_from_coefficients(eq, w, *geo.coefficients(inner, outer, power, r), bc_side)
        return -project(md, grid, jnp.sign(F.J) * F.da * F.B[:, 0]).real / md.n[:, None]

    power = jnp.asarray(np.stack([geo.radial_power(eq, min(i, 1)) for i in range(R)]), dtype=float)
    side = lambda s: jax.vmap(face)(eq.rz[:R], eq.rz[1:], power, jnp.full(R, float(s)), eq.bc[:, s])
    return jnp.stack([side(0), side(1)], axis=1)


class Region(NamedTuple):
    """Static response of a plasma region at the Gauss nodes of psi, in the window of psi. Columns C: the
    displacements eta of its inner face, then of its outer face (2 L); the axis region: of its outer face (L)."""

    r: tuple  # radii of the nodes (``nodes``)
    a: tuple  # potential at the nodes of the axis element (nq, 3, Lp, C) and of the annular elements
    #           (E, nq, 3, Lp, C): a_r / i, a_theta, a_zeta
    data: np.ndarray  # s = psi / i on the faces that carry data (faces, Lp, C): inner and outer; axis region: outer


def potential(eq: EquilibriumData, res: Resolution, psi: Psi, n0, wall) -> list[Region]:
    """The response of every plasma region to unit displacements of its faces, in the gauge of mist2
    (a_r = i beta, a_theta = alpha, a_zeta = 0), and the Dirichlet data of psi that go with that gauge.

    One solve for all regions: interface j is displaced in the column block j mod 2, so the two faces of a region
    never share a column. The outer face of the last region of a fixed-boundary equilibrium is the wall: its
    columns and its data are zero.
    """
    mn = res.labels(eq.nfp)
    m, n = mn[:, 0], np.asarray(n0) + (mn[:, 1] - res.n0)
    L, N, P = len(mn), eq.regions - 1, eq.plasma_regions
    emb = _embedding(res, psi, eq.nfp)
    Lp = len(psi.window.labels(eq.nfp))
    eta = np.zeros((N, L, 2 * L))
    for j in range(N):
        eta[j, :, (j % 2) * L : (j % 2 + 1) * L] = np.eye(L)
    key = _program_key(replace(res, mass_norm="area"))
    zernike, annuli, rest, _ = (None if c is None else np.asarray(c) for c in _coefficients_jit(
        eq, key, n0, jnp.asarray(wall, dtype=float), jnp.asarray(1.0), jnp.asarray(eta), None))
    faces = np.asarray(_face_data(eq, _grid_key(res), n0))
    out = []
    for i in range(P):
        axis = i == 0
        inner = slice(((i - 1) % 2) * L, ((i - 1) % 2 + 1) * L)
        cols = np.r_[0:L] if axis else np.r_[inner, (i % 2) * L : (i % 2 + 1) * L]
        r = nodes(res, psi, axis)
        a = []
        for rr in r:
            if rr is None:
                a.append(None)
                continue
            flat = rr.reshape(-1)
            if axis:
                al, dal = _alpha(res, m, axis_edges(res), None if annuli is None else annuli[..., cols],
                                 zernike[..., cols], flat)
            else:
                al, dal = _alpha(res, m, _edges(res, False), rest[i - 1][..., cols], None, flat)
            Jbt = _tangential(eq, res, n0, np.full(flat.size, i), flat, al, dal)[0]
            full = np.zeros((flat.size, 3, Lp, cols.size))
            full[:, 0, emb], full[:, 1, emb] = -Jbt / n[:, None], al
            a.append(full.reshape(rr.shape + full.shape[1:]))
        data = np.zeros((1 if axis else 2, Lp, cols.size))
        data[-1][emb, -L:] = faces[i, 1] if i < N else 0.0
        if not axis:
            data[0][emb, :L] = faces[i, 0]
        out.append(Region(r, tuple(a), data))
    return out


def _node(eq, mp, grid, w, inner, outer, power, r, JB, a):
    """Quadratic form of the module docstring at one radius, in s and d_r s: Q00, Q10, Q11 (Lp, Lp) with the
    density s_r' Q11 s_r + 2 s_r' Q10 s + s' Q00 s, the loads F0, F1 (Lp, C) of s and s_r, the constant (C, C),
    and the discarded part of the convolution matrices relative to their largest entry.

    JB (3, npts): J B^i on the angular grid; a (3, Lp, C): a_r / i, a_theta, a_zeta."""
    f = geo.frame(eq, w, *geo.coefficients(inner, outer, power, r))
    J = geo.det3(f)
    dual = jnp.stack([jnp.cross(f[:, 1], f[:, 2]), jnp.cross(f[:, 2], f[:, 0]), jnp.cross(f[:, 0], f[:, 1])], axis=1)
    JBv = jnp.einsum("ip,pix->px", JB, f)  # J B in cylindrical components
    q = jnp.sum(JBv**2, axis=1)  # J^2 B^2
    W = (jnp.abs(J) / q)[:, None, None] * (jnp.einsum("pix,pjx->pij", dual, dual)  # J^2 g^ij
                                           - (J**2 / q)[:, None, None] * jnp.einsum("ip,jp->pij", JB, JB))
    P = project(mp, grid, jnp.stack([W[:, 0, 0], W[:, 1, 1], W[:, 1, 2], W[:, 2, 2], W[:, 0, 1], W[:, 0, 2]]))
    Wrr, Wtt, Wtz, Wzz = P[:4].real
    At, Az = P[4:].imag
    defect = jnp.maximum(jnp.max(jnp.abs(P[:4].imag)), jnp.max(jnp.abs(P[4:].real))) / jnp.max(jnp.abs(P))
    M, N = mp.m, mp.n
    Q10 = -(At * M[None, :] + Az * N[None, :])
    Q00 = (M[:, None] * Wtt * M[None, :] + M[:, None] * Wtz * N[None, :] + N[:, None] * Wtz * M[None, :]
           + N[:, None] * Wzz * N[None, :])
    Dr = Wrr @ a[0] + At @ a[1] + Az @ a[2]
    Dt = Wtt @ a[1] + Wtz @ a[2] - At @ a[0]
    Dz = Wtz @ a[1] + Wzz @ a[2] - Az @ a[0]
    return (Q00, Q10, Wrr, -(M[:, None] * Dt + N[:, None] * Dz), Dr, a[0].T @ Dr + a[1].T @ Dt + a[2].T @ Dz,
            defect)


def _element(eq, mp, grid, w, inner, outer, power, r, wq, JB, a, B, dB):
    """Quadratic form K0 + 2 S' F + S' K S of one element in the coefficients S of s: K (nb Lp, nb Lp),
    F (nb, Lp, C), K0 (C, C), and the defect. r, wq (nq,): nodes and weights; B, dB: the radial functions and
    their derivatives at the nodes, (nq, nb) or per harmonic (Lp, nq, nb)."""
    Q00, Q10, Q11, F0, F1, K0, defect = jax.vmap(
        lambda rr, jb, aa: _node(eq, mp, grid, w, inner, outer, power, rr, jb, aa))(r, JB, a)
    spec = "q,qi,qlc->ilc" if B.ndim == 2 else "q,lqi,qlc->ilc"
    F = jnp.einsum(spec, wq, dB, F1) + jnp.einsum(spec, wq, B, F0)
    return stiffness(Q00, Q10, Q11, B, dB, wq), F, jnp.einsum("q,qcd->cd", wq, K0), jnp.max(defect)


@partial(jax.jit, static_argnames=("res", "psi", "axis"))
def _region_mass(eq: EquilibriumData, res: Resolution, psi: Psi, axis: bool, n0, inner, outer, a, JB, data):
    """``region_mass`` of the axis region or of another plasma region between the interfaces ``inner`` and ``outer``:
    the element matrices, their assembly on the radial functions of the region, and the elimination of the
    coefficients of s that the faces do not fix. res: ``_radial_key``."""
    mp, grid, w = window(eq, psi.window, n0)
    Lp, C = mp.m.shape[0], data.shape[-1]
    power = jnp.asarray(geo.radial_power(eq, 0 if axis else 1), dtype=float)
    form = lambda *args: _element(eq, mp, grid, w, inner, outer, power, *args)
    edges = _edges(res, axis)
    E, p = edges.size - 1, psi.order
    # radial functions of the region: the values on the E + 1 element boundaries, the interior functions of every
    # annular element, those of the axis element; its boundary function is the value on the first boundary
    count = E + 1 + E * (p - 1) + (psi.axis_order if axis else 0)
    parts, K0, defect = [], jnp.zeros((C, C)), 0.0
    if axis:
        rho, wq, Z, dZ = (jnp.asarray(t) for t in _axis_rule(psi, eq.nfp))
        r0 = res.axis_radius
        K, F, K0, defect = form(r0 * rho, r0 * wq, JB[0], a[0], Z, dZ / r0)
        parts.append((np.r_[E + 1 + E * (p - 1) + np.arange(psi.axis_order), 0], K, F))
    if E:
        x, wx, phi, dphi = (jnp.asarray(t) for t in _annular_rule(psi))
        one = lambda t: form(t[0] + t[1] * (x + 1) / 2, wx * (t[1] / 2), t[2], t[3], phi, dphi * (2 / t[1]))
        K, F, K0e, de = jax.lax.map(one, (jnp.asarray(edges[:-1]), jnp.asarray(np.diff(edges)), JB[1], a[1]))
        K0, defect = K0 + jnp.sum(K0e, axis=0), jnp.maximum(defect, jnp.max(de))
        parts += [(np.r_[e, e + 1, E + 1 + e * (p - 1) + np.arange(p - 1)], K[e], F[e]) for e in range(E)]
    A, F = jnp.zeros((count, count, Lp, Lp)), jnp.zeros((count, Lp, C))
    for own, K, Fe in parts:
        A = A.at[own[:, None], own[None, :]].add(K.reshape(own.size, Lp, own.size, Lp).transpose(0, 2, 1, 3))
        F = F.at[own].add(Fe)
    fixed = np.array([E] if axis else [0, E])  # the faces: s is given there
    free = np.setdiff1d(np.arange(count), fixed)
    block = lambda rows, cols: A[np.ix_(rows, cols)].transpose(0, 2, 1, 3).reshape(rows.size * Lp, cols.size * Lp)
    S, Fb = data.reshape(fixed.size * Lp, C), F[fixed].reshape(fixed.size * Lp, C)
    G = F[free].reshape(free.size * Lp, C) + block(free, fixed) @ S
    X = cho_solve(cho_factor(block(free, free), lower=True), G)
    return sym(K0 + S.T @ Fb + Fb.T @ S + S.T @ block(fixed, fixed) @ S - G.T @ X), defect


def region_mass(eq: EquilibriumData, res: Resolution, psi: Psi, n0, i: int, region: Region, JB):
    """The E x B mass of plasma region i on the displacements of its faces: (C, C) in the columns of ``Region``,
    the minimum over the interior coefficients of psi; and the defect.

    region: ``potential(...)[i]``, or the same with the gradient of a function added to ``a`` and that function
    taken from ``data`` (another gauge: the matrix does not change). JB: the interior field J B^i at ``region.r``,
    (nq, 3, npts) and (E, nq, 3, npts)."""
    put = lambda t: tuple(None if x is None else jnp.asarray(x) for x in t)
    M, defect = _region_mass(eq, _radial_key(res), psi, i == 0, n0, eq.rz[i], eq.rz[i + 1],
                             put(region.a), put(JB), jnp.asarray(region.data))
    M = np.asarray(M)
    if not np.all(np.isfinite(M)):
        raise ValueError(f"E x B matrix of region {i}: the quadratic form in psi is not positive definite to "
                         "rounding (folded coordinates, or a field that vanishes at a node)")
    return M, float(defect)


class Mass(NamedTuple):
    M: np.ndarray  # (N L, N L) real symmetric, block tridiagonal
    defect: float  # largest discarded part of a convolution matrix of the weights (0 for exact stellarator symmetry)
    faces: float  # largest tangential field of the interior field against eq.bc on a face (``check_field``):
    #               M is wrong by up to about twice this if the equilibrium is not that of the field


def mass_matrix(eq: EquilibriumData, res: Resolution, field=None, n0=None, wall=None, psi: Psi | None = None) -> Mass:
    """The E x B mass matrix (module docstring) of the window and the radial setting of ``res``, whatever its
    ``mass_norm``.

    field: the interior equilibrium field, an object with ``JB(i, r, theta, zeta)`` of ``SpectreField``. None: read
    from the file ``eq.meta["path"]``; an equilibrium without a file needs it. It must pass ``check_field``,
    and a face difference above ``FACE_NOTICE`` is a UserWarning (``Mass.faces`` holds it in every case).
    n0, wall: numbers in place of res.n0 and res.wall. The matrix does not depend on the wall.
    psi: radial functions of psi in place of those of ``discretisation(res, eq)`` (to test them); the window is
    that of ``res`` in every case.

    Not traced: the matrix is computed outside the compiled program of ``assemble``, in NumPy and in programs of
    its own, one plasma region after the other, and has no derivatives.
    """
    if any(_traced(x) for x in (n0, wall, eq.rz, eq.bc, eq.mu)):
        raise TypeError('the E x B matrix (mass_norm = "exb") is not traced: it is computed outside the compiled '
                        "program, so it cannot be called under jax.jit, jax.vmap or a derivative")
    res = replace(res, mass_norm="exb")
    check(eq, res, n0, wall)
    if field is None:
        if "path" not in eq.meta:
            raise ValueError("the E x B matrix needs the equilibrium field inside the regions: this equilibrium has "
                             "no file (eq.meta has no path), give field=")
        if not Path(eq.meta["path"]).is_file():
            raise ValueError(f"the E x B matrix needs the equilibrium field inside the regions: the file of this "
                             f"equilibrium, {eq.meta['path']}, is not found from the current directory, give field=")
        field = SpectreField(eq.meta["path"])
    faces = check_field(eq, res, field)
    if faces > FACE_NOTICE:
        warnings.warn(f"the interior field of {getattr(field, 'path', 'the field given')} differs from eq.bc by "
                      f"{faces:.1e} of rms |B| on a face (exb.face_errors): the E x B matrix is wrong by up to twice "
                      "that if the equilibrium was changed after loading", stacklevel=2)
    rule = discretisation(res, eq)
    psi = rule if psi is None else psi._replace(window=rule.window)
    n0 = jnp.asarray(res.n0 if n0 is None else n0, dtype=float)
    theta, zeta, _ = angles(eq, res)
    theta, zeta = np.asarray(theta), np.asarray(zeta)
    L, N = len(res.labels(eq.nfp)), eq.regions - 1
    rho = np.asarray(density_profile(eq, res))  # density of the plasma regions (``Resolution.density``)
    M, defect = np.zeros((N, L, N, L)), 0.0
    for i, region in enumerate(potential(eq, res, psi, n0, res.wall if wall is None else wall)):
        JB = tuple(None if r is None else field.JB(i, r.reshape(-1), theta, zeta).reshape(r.shape + (3, -1))
                   for r in region.r)
        Mi, d = region_mass(eq, res, psi, n0, i, region, JB)
        Mi = rho[i] * Mi
        defect = max(defect, d)
        moving = [j for j in (i - 1, i) if 0 <= j < N]  # interfaces of the faces, in the order of the columns
        for a, ja in enumerate(moving):
            for b, jb in enumerate(moving):
                M[ja, :, jb, :] += Mi[a * L : (a + 1) * L, b * L : (b + 1) * L]
    return Mass(M.reshape(N * L, N * L), defect, faces)
