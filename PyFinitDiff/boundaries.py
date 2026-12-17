"""Exterior continuation and boundary equations."""

from dataclasses import dataclass, fields
from enum import Enum
import numpy as np


class BoundaryValue(Enum):
    """Rule for sampling outside a line of grid points."""

    ZERO = "zero"
    SYMMETRIC = "symmetric"
    ANTI_SYMMETRIC = "anti-symmetric"
    PERIODIC = "periodic"
    ONE_SIDED = "one-sided"


@dataclass(frozen=True, kw_only=True)
class Bloch:
    """Continue a field across one period with a complex phase factor.

    Parameters
    ----------
    phase : float
        Phase in radians for a positive period, u(x + L) = exp(i phase) u(x).
        Use the same condition on both faces. Negative wraps use its conjugate.
    """

    phase: float

    def __post_init__(self):
        if not np.isscalar(self.phase) or not np.isrealobj(self.phase) or not np.isfinite(self.phase):
            raise ValueError("Bloch phase must be finite and real")


@dataclass(frozen=True, kw_only=True)
class Robin:
    """Prescribe alpha * u + beta * outward normal derivative = value.

    Parameters
    ----------
    alpha, beta, value : scalar
        Finite equation coefficients and data in consistent units.
    """

    alpha: complex
    beta: complex
    value: complex

    def __post_init__(self):
        if (
            not all(np.isscalar(v) and np.isfinite(v) for v in (self.alpha, self.beta, self.value))
            or self.alpha == self.beta == 0
        ):
            raise ValueError("Invalid boundary equation")


class Dirichlet(Robin):
    """Prescribe the scalar field value at a boundary node."""

    def __init__(self, *, value):
        super().__init__(alpha=1, beta=0, value=value)


class Neumann(Robin):
    """Prescribe the outward normal derivative in field units per length."""

    def __init__(self, *, value):
        super().__init__(alpha=0, beta=1, value=value)


@dataclass(frozen=True, kw_only=True)
class Boundaries:
    """Low and high faces along successive physical axes, defaulting to zero exterior."""

    left: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO
    right: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO
    bottom: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO
    top: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO
    front: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO
    back: BoundaryValue | Bloch | Robin = BoundaryValue.ZERO

    def __post_init__(self):
        for face in fields(self):
            if not isinstance(getattr(self, face.name), (BoundaryValue, Bloch, Robin)):
                raise TypeError(f"Invalid condition on {face.name}")

    @property
    def pairs(self):
        """Return face pairs in physical axis order."""
        return ((self.left, self.right), (self.bottom, self.top), (self.front, self.back))
