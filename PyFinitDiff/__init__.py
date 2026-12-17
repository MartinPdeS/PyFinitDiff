"""Finite differences on tensor grids."""

from ._version import __version__
from .boundaries import Bloch, Boundaries, BoundaryValue, Dirichlet, Neumann, Robin
from .grid import Grid
from .operator import Diagonal, Operator, Triplet
from .stencil import Stencil

__all__ = [
    "__version__",
    "Bloch",
    "Boundaries",
    "BoundaryValue",
    "Dirichlet",
    "Neumann",
    "Robin",
    "Grid",
    "Diagonal",
    "Operator",
    "Triplet",
    "Stencil",
]
