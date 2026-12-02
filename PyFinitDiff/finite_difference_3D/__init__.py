"""Sparse finite differences on uniform Cartesian volumes."""

from .operator import Boundaries, FiniteDifference, get_array_derivative

__all__ = ["Boundaries", "FiniteDifference", "get_array_derivative"]
