"""Cartesian volume operators indexed with x varying fastest."""

from dataclasses import field
from typing import Annotated, Literal
import numpy as np
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass
from scipy import sparse
from PyFinitDiff.boundary_values import BoundaryValue
from PyFinitDiff.coefficients.backward import coefficients as backward_stencils
from PyFinitDiff.coefficients.central import coefficients as centered_stencils
from PyFinitDiff.coefficients.forward import coefficients as forward_stencils
from PyFinitDiff.triplet import Triplet

_config = ConfigDict(validate_assignment=True, extra="forbid")
Count = Annotated[int, Field(gt=0, strict=True)]
Spacing = Annotated[float, Field(gt=0, allow_inf_nan=False)]


@dataclass(kw_only=True, config=_config)
class Boundaries:
    """Boundary conditions at the six faces of a Cartesian grid.

    Parameters
    ----------
    left, right : BoundaryValue
        Low and high x faces.
    bottom, top : BoundaryValue
        Low and high y faces.
    front, back : BoundaryValue
        Low and high z faces.

    Notes
    -----
    ZERO uses zero exterior samples. SYMMETRIC and ANTI_SYMMETRIC reflect
    samples about the endpoint with even and odd parity, respectively.
    NONE uses a one-sided stencil wherever a centered row crosses that face.
    The active axis must contain each one-sided or reflected stencil it uses.
    """

    left: BoundaryValue = BoundaryValue.ZERO
    right: BoundaryValue = BoundaryValue.ZERO
    bottom: BoundaryValue = BoundaryValue.ZERO
    top: BoundaryValue = BoundaryValue.ZERO
    front: BoundaryValue = BoundaryValue.ZERO
    back: BoundaryValue = BoundaryValue.ZERO


def _axis_matrix(*, size, spacing, derivative, accuracy, low, high):
    """Assemble one line from the package coefficient tables, handling each face locally."""
    order, precision = f"d{derivative}", f"a{accuracy}"
    center = centered_stencils[order][precision]
    rows, columns, weights = [], [], []
    for row in range(size):
        stencil = center
        if row + center[0][0] < 0 and low == BoundaryValue.NONE:
            stencil = forward_stencils[order].get(precision)
        elif row + center[-1][0] >= size and high == BoundaryValue.NONE:
            stencil = backward_stencils[order].get(precision)
        if stencil is None:
            raise ValueError(
                f"No one-sided stencil for derivative {derivative} at accuracy {accuracy}"
            )
        for offset, weight in stencil:
            column = row + offset
            if column < 0 or column >= size:
                face = low if column < 0 else high
                if stencil is not center:
                    raise ValueError(
                        f"Axis of length {size} is too short for the one-sided stencil"
                    )
                if face == BoundaryValue.ZERO:
                    continue
                column = -column if column < 0 else 2 * (size - 1) - column
                if not 0 <= column < size:
                    raise ValueError(
                        f"Axis of length {size} is too short for the reflected stencil"
                    )
                if face == BoundaryValue.ANTI_SYMMETRIC:
                    weight = -weight
            rows.append(row)
            columns.append(column)
            weights.append(weight)
    values = np.asarray(weights) / spacing**derivative
    return sparse.csr_matrix((values, (rows, columns)), shape=(size, size))


@dataclass(kw_only=True, config=_config)
class FiniteDifference:
    """Construct the sum of selected Cartesian partial derivatives on a uniform grid.

    Parameters
    ----------
    n_x, n_y, n_z : int
        Positive sample counts along x, y and z.
    dx, dy, dz : float
        Positive finite sample spacings in the same length units.
    derivative : {1, 2, 3}
        Derivative order along each enabled axis. Order two on all axes
        gives the Laplacian.
    accuracy : {2, 4, 6, 8}
        Stencil accuracy. Eighth order is available for first derivatives
        and centered second derivatives.
    boundaries : Boundaries
        Face conditions. The default uses zero exterior values.
    x_derivative, y_derivative, z_derivative : bool
        Directions to include in the sum.

    Notes
    -----
    Multiply the sparse matrix by a C-flattened volume of shape
    (n_z, n_y, n_x). The result has units of field / length**derivative.
    """

    n_x: Count
    n_y: Count
    n_z: Count
    dx: Spacing = 1.0
    dy: Spacing = 1.0
    dz: Spacing = 1.0
    derivative: Literal[1, 2, 3] = 1
    accuracy: Literal[2, 4, 6, 8] = 2
    boundaries: Boundaries = field(default_factory=Boundaries)
    x_derivative: bool = True
    y_derivative: bool = True
    z_derivative: bool = True

    @property
    def shape(self):
        """Grid dimensions (n_x, n_y, n_z), in operator parameter order."""
        return (self.n_x, self.n_y, self.n_z)

    def _configuration(self):
        """Return operator inputs in assembly order, including mutable face conditions."""
        faces = self.boundaries
        return (
            (
                (self.n_x, self.dx, self.x_derivative, faces.left, faces.right),
                (self.n_y, self.dy, self.y_derivative, faces.bottom, faces.top),
                (self.n_z, self.dz, self.z_derivative, faces.front, faces.back),
            ),
            self.derivative,
            self.accuracy,
        )

    def construct_triplet(self):
        """Rebuild the sparse volume operator from its one-dimensional factors."""
        configuration = self._configuration()
        axes, derivative, accuracy = configuration
        if f"a{accuracy}" not in centered_stencils[f"d{derivative}"]:
            raise ValueError(
                f"No centered stencil for derivative {derivative} at accuracy {accuracy}"
            )
        factors = []
        for size, spacing, enabled, low, high in axes:
            if enabled:
                matrix = _axis_matrix(
                    size=size,
                    spacing=spacing,
                    derivative=derivative,
                    accuracy=accuracy,
                    low=low,
                    high=high,
                )
            else:
                matrix = sparse.csr_matrix((size, size))
            factors.append(matrix)
        x, y, z = factors
        matrix = sparse.kronsum(sparse.kronsum(x, y, format="csr"), z, format="coo")
        matrix.eliminate_zeros()
        entries = np.column_stack((matrix.row, matrix.col, matrix.data))
        object.__setattr__(
            self, "_cache", (configuration, Triplet(shape=self.shape, array=entries))
        )

    @property
    def triplet(self):
        """Return the cached Triplet, rebuilding after configuration changes."""
        cache = getattr(self, "_cache", None)
        if cache is None or cache[0] != self._configuration():
            self.construct_triplet()
        return self._cache[1]


def get_array_derivative(
    *,
    array,
    derivative,
    accuracy=4,
    dx=1.0,
    dy=1.0,
    dz=1.0,
    x_derivative=True,
    y_derivative=True,
    z_derivative=True,
    boundaries=None,
):
    """Apply the sum of selected derivatives to a Cartesian volume.

    Parameters
    ----------
    array : array_like
        Real or complex field with shape (n_z, n_y, n_x).
    derivative, accuracy : int
        Derivative order and stencil accuracy.
    dx, dy, dz : float
        Sample spacings along the three physical axes.
    x_derivative, y_derivative, z_derivative : bool
        Select the partial derivatives to sum.
    boundaries : Boundaries, optional
        Face conditions for the volume.

    Returns
    -------
    numpy.ndarray
        Derivative sum with the input shape, in field / length**derivative.
    """
    volume = np.asarray(array)
    if volume.ndim != 3:
        raise ValueError("Expected a volume with shape (n_z, n_y, n_x)")
    n_z, n_y, n_x = volume.shape
    operator = FiniteDifference(
        n_x=n_x,
        n_y=n_y,
        n_z=n_z,
        dx=dx,
        dy=dy,
        dz=dz,
        derivative=derivative,
        accuracy=accuracy,
        x_derivative=x_derivative,
        y_derivative=y_derivative,
        z_derivative=z_derivative,
        boundaries=Boundaries() if boundaries is None else boundaries,
    )
    return (operator.triplet.to_scipy_sparse() @ volume.ravel()).reshape(volume.shape)
