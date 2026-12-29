"""MIST (MRxMHD Interface STability): linear MHD stability of stepped-pressure (MRxMHD) equilibria in JAX.

Double precision is enabled on import; the interface operator is badly conditioned in float32.
"""
import jax

jax.config.update("jax_enable_x64", True)

from . import cache  # noqa: E402

cache._auto()  # persistent compilation cache (MIST_CACHE=0 switches it off), before anything compiles

from . import blocks  # noqa: E402
from .eig import Spectrum, generalized_eigh, interface_weights, ritz, spectrum  # noqa: E402
from .io import EquilibriumData, load_equilibrium  # noqa: E402
from .operator import Operator, Resolution, assemble  # noqa: E402
from .wall import ResistiveWall, resistive_wall  # noqa: E402

__version__ = "0.7.0"

__all__ = [
    "EquilibriumData",
    "Operator",
    "ResistiveWall",
    "Resolution",
    "Spectrum",
    "assemble",
    "blocks",
    "generalized_eigh",
    "interface_weights",
    "load_equilibrium",
    "resistive_wall",
    "ritz",
    "spectrum",
]
