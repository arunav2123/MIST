"""MIST 2.0: the interface Hessian of stepped-pressure (MRxMHD) equilibria by Galerkin spectral elements.

The same operator as ``mist.assemble`` (H = H_bend + H_curv on the area matrix M) with the region problem solved
in a polynomial basis: Fourier in the angles, integrated Legendre polynomials in radius on several elements per
region, a Zernike-type basis regular at the coordinate axis. Real arithmetic for stellarator-symmetric
equilibria, differentiable. Equilibria and geometry are those of ``mist``, and so is the eigen-solver, arranged
to hold fewer copies of the matrices (``eig``).

``Resolution.mass_norm`` chooses the mass matrix: "area" (default), M = int eta^2 dA on the interfaces;
"kinetic", the kinetic energy of incompressible fluid of unit density in the plasma regions; or "exb", the kinetic
energy of unit density that moves with the E x B drift of the static response of the regions (``exb``; it reads the
equilibrium field inside the regions from the file of the equilibrium). For the last two an eigenvalue of H on M
is omega^2 and ``alfven_time`` gives gamma tau_A. Their density is uniform or follows the stepped pressure
(``Resolution.density``, ``density_profile``).

``assemble`` computes the toroidal families n0 != 0 (mod Nfp). ``assemble_sine`` computes the family n = 0 (mod Nfp)
for displacements of sine parity, as the limit n0 -> 0 (``periodic``), and ``assemble_cosine`` for those of cosine
parity, which change the volumes, at conserved fluxes, helicity and p V^gamma of the regions (``cosine``).

Double precision is enabled on import. ``__version__`` is the version of this package; it is installed with the
distribution ``mist``, whose own version is ``mist.__version__``.
"""
import jax

jax.config.update("jax_enable_x64", True)

from mist.io import EquilibriumData, load_equilibrium  # noqa: E402

from . import blocks, exb, sensitivity  # noqa: E402
from .cosine import CosineOperator, assemble_cosine  # noqa: E402
from .eig import generalized_eigh, spectrum  # noqa: E402
from .fields import RegionField, mode_fields  # noqa: E402
from .operator import (  # noqa: E402
    Convergence,
    Operator,
    Resolution,
    alfven_time,
    assemble,
    convergence,
    density_profile,
)
from .periodic import SineOperator, assemble_sine  # noqa: E402
from .wall import ResistiveWall, resistive_wall, wall_blocks  # noqa: E402

__version__ = "2.5.1"

__all__ = [
    "Convergence",
    "CosineOperator",
    "EquilibriumData",
    "Operator",
    "RegionField",
    "ResistiveWall",
    "Resolution",
    "SineOperator",
    "alfven_time",
    "assemble",
    "assemble_cosine",
    "assemble_sine",
    "blocks",
    "convergence",
    "density_profile",
    "exb",
    "generalized_eigh",
    "load_equilibrium",
    "mode_fields",
    "resistive_wall",
    "sensitivity",
    "spectrum",
    "wall_blocks",
]
