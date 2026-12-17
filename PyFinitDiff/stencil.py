"""Finite difference weights on distinct real nodes."""

from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from numbers import Integral
import numpy as np


def _positive(value, name):
    """Validate a positive grid count or order."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@lru_cache(maxsize=2048)
def _weights(nodes, derivative):
    """Run Fornberg's recurrence at zero, scaling offsets to unit radius."""
    scale = max(map(abs, nodes))
    x = np.asarray(nodes, dtype=np.longdouble) / scale
    table = np.zeros((len(x), derivative + 1), dtype=np.longdouble)
    table[0, 0] = 1
    previous = 1
    for i in range(1, len(x)):
        product = 1
        highest = min(i, derivative)
        orders = np.arange(1, highest + 1)
        for j in range(i):
            distance = x[i] - x[j]
            product *= distance
            if j == i - 1:
                table[i, orders] = (
                    previous / product * (orders * table[j, orders - 1] - x[j] * table[j, orders])
                )
                table[i, 0] = -previous / product * x[j] * table[j, 0]
            table[j, orders] = (x[i] * table[j, orders] - orders * table[j, orders - 1]) / distance
            table[j, 0] *= x[i] / distance
        previous = product
    result = np.asarray(table[:, derivative] / np.longdouble(scale) ** derivative, dtype=float)
    if all(left == -right for left, right in zip(nodes, reversed(nodes))):
        result = (result + (-1) ** derivative * result[::-1]) / 2
    if not np.all(np.isfinite(result)):
        raise ValueError("Stencil weights exceed floating point range")
    return tuple(result.tolist())


@dataclass(frozen=True, kw_only=True)
class Stencil:
    """Generate a finite difference formula at zero.

    Parameters
    ----------
    derivative : int
        Positive derivative order.
    accuracy : int
        Requested power of spacing. Central formulas require an even power.
    scheme : str
        One of central, forward or backward.
    offsets : sequence of float, optional
        Custom distinct offsets from the evaluation point in physical units.
        These override the generated geometry and its accuracy guarantee.
    """

    derivative: int
    accuracy: int = 2
    scheme: str = "central"
    offsets: tuple | None = None

    def __post_init__(self):
        order = _positive(self.derivative, "derivative")
        accuracy = _positive(self.accuracy, "accuracy")
        if self.scheme not in ("central", "forward", "backward"):
            raise ValueError("Invalid scheme")
        if self.offsets is not None:
            nodes = tuple(map(float, self.offsets))
        elif self.scheme == "central":
            if accuracy % 2:
                raise ValueError("Central accuracy must be even")
            radius = (order + accuracy - 1) // 2
            nodes = tuple(range(-radius, radius + 1))
        else:
            sign = 1 if self.scheme == "forward" else -1
            nodes = tuple(sign * i for i in range(order + accuracy))
        if len(set(nodes)) != len(nodes) or len(nodes) <= order or not np.isfinite(nodes).all():
            raise ValueError("Need distinct finite nodes exceeding derivative order")
        object.__setattr__(self, "offsets", nodes)

    @property
    def weights(self):
        """Tuple of weights in inverse offset units to the derivative power."""
        return _weights(self.offsets, self.derivative)

    @property
    def truncation_error(self):
        """Return (power, coefficient) of the leading formal error under dilation."""
        for degree in range(len(self.offsets), len(self.offsets) + self.derivative + 1):
            terms = np.asarray(self.weights) * np.asarray(self.offsets, dtype=float) ** degree
            if abs(terms.sum()) > 1e-13 * np.abs(terms).sum():
                return degree - self.derivative, float(terms.sum() / factorial(degree))
        raise ArithmeticError("Cannot resolve leading moment")

    def symbol(self, *, wavenumber, spacing=1.0):
        """Evaluate the Fourier symbol for waves exp(i k x).

        Parameters
        ----------
        wavenumber : float or array_like
            Real angular wavenumbers in radians per length unit.
        spacing : float
            Positive scale applied to offsets. Use one for physical offsets.

        Returns
        -------
        complex or ndarray
            Multiplier with the input shape in inverse length to the derivative
            power. Describes a translation-invariant row away from boundaries.
        """
        frequencies = np.asarray(wavenumber)
        if not np.isrealobj(frequencies) or not np.isfinite(frequencies).all():
            raise ValueError("Expected finite real wavenumbers")
        if (
            not np.isscalar(spacing)
            or not np.isrealobj(spacing)
            or not np.isfinite(spacing)
            or spacing <= 0
        ):
            raise ValueError("Expected finite positive spacing")
        phases = frequencies[..., None] * spacing * np.asarray(self.offsets)
        return (np.expm1(1j * phases) @ self.weights) / spacing**self.derivative
