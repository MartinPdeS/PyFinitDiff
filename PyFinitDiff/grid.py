"""Tensor grids and differential operators."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from .boundaries import Bloch, Boundaries, BoundaryValue, Robin
from .operator import Diagonal, axis_operator, lift_matrix
from .stencil import Stencil, _positive, _weights


def _wrapped_difference(*, identity, face):
    """Build forward differences including the high-to-low seam."""
    phase = np.exp(1j * face.phase) if isinstance(face, Bloch) else 1.0
    return sparse.vstack([identity[1:] - identity[:-1], phase * identity[0] - identity[-1]], format="csr")


def _line(*, nodes, step, order, accuracy, faces):
    """Build one CSR factor, folding ghost samples about the actual endpoint."""
    size = len(nodes)
    formula = Stencil(derivative=order, accuracy=accuracy)
    offsets = np.asarray(formula.offsets)
    width = order + accuracy
    if step is None:
        if size < width:
            raise ValueError(f"Need {width} nodes for this nonuniform stencil")
        offsets = np.arange(width) - width // 2
    indices = np.arange(size)
    columns = indices[:, None] + offsets
    rows = np.broadcast_to(indices[:, None], columns.shape)
    if step is not None:
        weights = np.tile(np.asarray(formula.weights) / step**order, (size, 1))
    else:
        weights = np.empty(columns.shape)
    if isinstance(faces[0], Bloch):
        wraps, columns = np.divmod(columns, size)
        weights = weights * np.exp(1j * faces[0].phase * wraps)
    elif faces[0] is BoundaryValue.PERIODIC:
        columns %= size
    else:
        edge_rows = np.flatnonzero((columns[:, 0] < 0) | (columns[:, -1] >= size))
        extra = []
        for row in edge_rows:
            face = faces[int(columns[row, 0] >= 0)]
            if face is BoundaryValue.ONE_SIDED or isinstance(face, Robin):
                if size < width:
                    raise ValueError(f"Need {width} nodes for one-sided differences")
                start = 0 if columns[row, 0] < 0 else size - width
                selection = np.arange(start, start + width)
                if step is None:
                    columns[row] = selection
                else:
                    weights[row] = 0
                    coefficients = _weights(tuple((selection - row).tolist()), order)
                    extra.append((np.full(width, row), selection, np.asarray(coefficients) / step**order))
        if step is not None and extra:
            extra_rows, extra_columns, extra_weights = map(np.concatenate, zip(*extra))
        if step is None:
            extended = np.r_[2 * nodes[0] - nodes[:0:-1], nodes, 2 * nodes[-1] - nodes[-2::-1]]
            for row, selection in enumerate(columns):
                weights[row] = _weights(tuple(extended[selection + size - 1] - nodes[row]), order)
        for side, mask in enumerate((columns < 0, columns >= size)):
            face = faces[side]
            if face in (BoundaryValue.SYMMETRIC, BoundaryValue.ANTI_SYMMETRIC):
                columns[mask] = 2 * side * (size - 1) - columns[mask]
                if face is BoundaryValue.ANTI_SYMMETRIC:
                    weights[mask] *= -1
                if np.any((columns[mask] < 0) | (columns[mask] >= size)):
                    raise ValueError("Axis too short for reflection")
            else:
                weights[mask] = 0
                columns[mask] = 0
        if step is not None and extra:
            rows = np.r_[rows.ravel(), extra_rows]
            columns = np.r_[columns.ravel(), extra_columns]
            weights = np.r_[weights.ravel(), extra_weights]
    result = sparse.csr_matrix((weights.ravel(), (rows.ravel(), columns.ravel())), shape=(size, size))
    result.eliminate_zeros()
    return result


@dataclass(frozen=True, kw_only=True, eq=False)
class Grid:
    """Define one to three tensor axes.

    Parameters
    ----------
    shape : tuple of int, optional
        Counts in physical order, for example (nx, ny). Arrays use (ny, nx).
    spacing : float or sequence of float, optional
        Uniform steps in physical order, default one.
    coordinates : sequence of arrays, optional
        Increasing nodes per axis instead of shape and spacing.
    accuracy : int
        Even formal accuracy for derivative stencils.
    boundaries : Boundaries
        Face rules in physical order.
    system : str
        Cartesian (x, y, z), cylindrical (r, phi, z) or spherical
        (r, theta, phi). Omitted trailing coordinates are invariant.
        Supply angles in radians and exclude singular points.
    """

    shape: tuple | None = None
    spacing: tuple | float | None = None
    coordinates: tuple | None = None
    accuracy: int = 2
    boundaries: Boundaries = Boundaries()
    system: str = "cartesian"

    def __post_init__(self):
        if _positive(self.accuracy, "accuracy") % 2:
            raise ValueError("Accuracy must be even")
        if not isinstance(self.boundaries, Boundaries):
            raise TypeError("Expected Boundaries")
        if self.coordinates is None:
            if self.shape is None:
                raise ValueError("Specify shape or coordinates")
            shape = tuple(_positive(n, "size") for n in self.shape)
            steps = np.asarray(1.0 if self.spacing is None else self.spacing, dtype=float)
            if steps.ndim == 0:
                steps = np.full(len(shape), steps)
            if steps.shape != (len(shape),) or not np.isfinite(steps).all() or np.any(steps <= 0):
                raise ValueError("Need one finite positive spacing per axis")
            nodes = tuple(np.arange(n) * step for n, step in zip(shape, steps))
        else:
            if self.shape is not None or self.spacing is not None:
                raise ValueError("Coordinates determine both shape and spacing")
            nodes = tuple(np.array(axis, dtype=float, copy=True) for axis in self.coordinates)
            if any(
                axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)
                for axis in nodes
            ):
                raise ValueError("Coordinates must be finite strictly increasing vectors")
            shape = tuple(map(len, nodes))
            steps = []
            for axis in nodes:
                step = (axis[-1] - axis[0]) / (len(axis) - 1)
                steps.append(step if np.allclose(np.diff(axis), step, rtol=1e-12, atol=0) else None)
        if not 1 <= len(shape) <= 3:
            raise ValueError("Expected one to three axes")
        for index, pair in enumerate(self.boundaries.pairs):
            if index >= len(shape) and pair != (BoundaryValue.ZERO,) * 2:
                raise ValueError("Boundary specified for missing axis")
            if any(isinstance(face, Bloch) for face in pair) and (
                pair[0] != pair[1] or steps[index] is None
            ):
                raise ValueError("Bloch faces require a uniform axis and matching phase")
            if BoundaryValue.PERIODIC in pair and (pair[0] != pair[1] or steps[index] is None):
                raise ValueError("Periodic faces require a uniform paired axis")
            if any(isinstance(face, Robin) for face in pair) and shape[index] < 2:
                raise ValueError("Boundary equations require distinct endpoints")
        if self.system not in ("cartesian", "cylindrical", "spherical"):
            raise ValueError("Unknown coordinate system")
        if self.system != "cartesian" and nodes[0][0] <= 0:
            raise ValueError("Supply strictly positive radii")
        if self.system == "spherical" and len(shape) > 1 and not (0 < nodes[1][0] and nodes[1][-1] < np.pi):
            raise ValueError("Polar angles must lie strictly between zero and pi")
        for array in nodes:
            array.flags.writeable = False
        object.__setattr__(self, "coordinates", nodes)
        object.__setattr__(self, "spacing", tuple(steps))
        object.__setattr__(self, "shape", shape)

    @property
    def axes(self):
        """Physical axis names, fastest varying first."""
        return {
            "cartesian": ("x", "y", "z"),
            "cylindrical": ("r", "phi", "z"),
            "spherical": ("r", "theta", "phi"),
        }[self.system][: len(self.shape)]

    @property
    def field_shape(self):
        """NumPy array dimensions in C order."""
        return self.shape[::-1]

    def derivative(self, *, axis, order=1):
        """Return the raw coordinate partial of positive integer order."""
        index = self.axes.index(axis)
        factor = _line(
            nodes=self.coordinates[index],
            step=self.spacing[index],
            order=_positive(order, "order"),
            accuracy=self.accuracy,
            faces=self.boundaries.pairs[index],
        )
        return axis_operator(shape=self.field_shape, axis=len(self.axes) - 1 - index, matrix=factor)

    def _metric(self):
        """Return orthogonal scale factors in physical order."""
        scales = [1.0] * len(self.axes)
        if self.system != "cartesian" and len(scales) > 1:
            radius = self.coordinates[0]
            scales[1] = radius
            if self.system == "spherical" and len(scales) > 2:
                scales[2] = radius * np.sin(self.coordinates[1][:, None])
        return scales

    def _multiply(self, values):
        """Broadcast a metric factor to the grid."""
        return Diagonal(values, shape=self.field_shape)

    def gradient(self):
        """Return the tuple of physical gradient operators in axis order."""
        return tuple(
            self.derivative(axis=name)
            if np.isscalar(scale)
            else self._multiply(1 / scale) @ self.derivative(axis=name)
            for name, scale in zip(self.axes, self._metric())
        )

    def gradient_matrix(self):
        """Return a CSR gradient with physical components stacked in axis order.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (d*N, N) for d axes and N grid points in C order.
        """
        return sparse.vstack([partial.to_sparse() for partial in self.gradient()], format="csr")

    def _divergence_terms(self):
        """Return the physical derivative of each component including metric factors."""
        scales = self._metric()
        if self.system == "cartesian":
            return self.gradient()
        volume = self.coordinates[0]
        if self.system == "spherical":
            volume = volume**2
            if len(scales) >= 2:
                volume = volume * np.sin(self.coordinates[1][:, None])
        inverse = self._multiply(1 / volume)
        return tuple(
            inverse @ self.derivative(axis=name) @ self._multiply(volume / scale)
            for name, scale in zip(self.axes, scales)
        )

    def divergence_matrix(self):
        """Return the collocated CSR divergence of stacked physical components.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (N, d*N). Composition with the collocated gradient uses
            two first derivatives, with a different stencil from the Laplacian.
        """
        return sparse.hstack([term.to_sparse() for term in self._divergence_terms()], format="csr")

    def divergence(self, components):
        """Return the divergence of physical component fields in axis order."""
        if len(components) != len(self.axes):
            raise ValueError("Need one component per axis")
        return sum(term.apply(field) for term, field in zip(self._divergence_terms(), components))

    def _curl_terms(self):
        """Yield output index, input index and signed derivative for each curl block."""
        if len(self.axes) != 3:
            raise ValueError("Curl requires a three-dimensional grid")
        scales = self._metric()
        derivatives = [self.derivative(axis=name) for name in self.axes]
        for output, first, second in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            for axis, component, sign in ((first, second, 1), (second, first, -1)):
                term = derivatives[axis]
                if not np.isscalar(scales[component]):
                    term = term @ self._multiply(scales[component])
                area = scales[first] * scales[second]
                if not np.isscalar(area):
                    term = self._multiply(1 / area) @ term
                yield output, component, sign * term

    def curl_matrix(self):
        """Return the CSR curl on a three-dimensional grid.

        Returns
        -------
        scipy.sparse.csr_matrix
            Shape (3*N, 3*N), with each physical component flattened in C order.
        """
        blocks = [[None] * 3 for _ in range(3)]
        for output, component, term in self._curl_terms():
            blocks[output][component] = term.to_sparse()
        return sparse.bmat(blocks, format="csr")

    def curl(self, components):
        """Return three physical curl components on a three-dimensional grid."""
        if len(components) != 3:
            raise ValueError("Curl requires three matching 3D fields")
        result = [0, 0, 0]
        for output, component, term in self._curl_terms():
            result[output] = result[output] + term.apply(components[component])
        return tuple(result)

    def staggered_matrices(self):
        """Build a compatible gradient and divergence on a uniform Cartesian grid.

        Returns
        -------
        gradient, divergence : scipy.sparse.csr_matrix
            Maps of shapes (F, N) and (N, F) between nodes and oriented faces.
            Faces are grouped by physical axis, in C order within each group.
            For periodic or Bloch conditions the last face crosses the seam.
            Zero exterior adds an exterior face. Even reflection omits the
            exterior face and assigns half a control volume at the endpoint.

        Notes
        -----
        Requires second order. The product divergence @ gradient equals the
        direct Laplacian. The divergence is the negative weighted adjoint.
        """
        if self.system != "cartesian" or self.accuracy != 2 or None in self.spacing:
            raise ValueError("Staggered matrices require a uniform second-order Cartesian grid")
        gradients, divergences = [], []
        for index, (size, step, faces) in enumerate(zip(self.shape, self.spacing, self.boundaries.pairs)):
            identity = sparse.eye(size, format="csr")
            volumes = np.ones(size)
            if faces[0] == BoundaryValue.PERIODIC or isinstance(faces[0], Bloch):
                difference = _wrapped_difference(identity=identity, face=faces[0])
            else:
                pieces = [identity[1:] - identity[:-1]]
                for side, face in enumerate(faces):
                    if face == BoundaryValue.ZERO:
                        pieces.insert(side * len(pieces), (1 - 2 * side) * identity[-side])
                    elif face == BoundaryValue.SYMMETRIC and size > 1:
                        volumes[-side] = 0.5
                    else:
                        raise ValueError("Use zero exterior, even reflection, periodic or Bloch faces")
                difference = sparse.vstack(pieces, format="csr")
            gradient = difference / step
            divergence = sparse.diags(-1 / volumes) @ gradient.getH()
            for factor, collection in ((gradient, gradients), (divergence, divergences)):
                collection.append(
                    lift_matrix(shape=self.field_shape, axis=len(self.axes) - 1 - index, matrix=factor)
                )
        return sparse.vstack(gradients, format="csr"), sparse.hstack(divergences, format="csr")

    def laplacian(self):
        """Return the scalar Laplacian using direct second derivatives."""
        terms = []
        for name, scale in zip(self.axes, self._metric()):
            curvature = self.derivative(axis=name, order=2)
            terms.append(curvature if np.isscalar(scale) else self._multiply(1 / scale**2) @ curvature)
        if self.system != "cartesian":
            radius = self.coordinates[0]
            terms.append(
                self._multiply((2 if self.system == "spherical" else 1) / radius)
                @ self.derivative(axis="r")
            )
            if self.system == "spherical" and len(self.axes) > 1:
                terms.append(
                    self._multiply(1 / (radius**2 * np.tan(self.coordinates[1][:, None])))
                    @ self.derivative(axis="theta")
                )
        return sum(terms[1:], terms[0])

    def system_matrix(self, *, operator, rhs):
        """Impose prescribed face equations on a sparse linear system.

        Parameters
        ----------
        operator : Operator
            Interior differential operator on this grid.
        rhs : array_like
            Source field in NumPy shape.

        Returns
        -------
        matrix, vector : csr_matrix, ndarray
            Row-replaced system and flattened right hand side. Value
            constraints take priority at corners, then the first axis wins.
        """
        if operator.shape != self.field_shape or np.shape(rhs) != self.field_shape:
            raise ValueError("System shape mismatch")
        equations = [face for pair in self.boundaries.pairs for face in pair if isinstance(face, Robin)]
        dtype = np.result_type(
            operator.dtype,
            np.asarray(rhs).dtype,
            *[v for eq in equations for v in (eq.value, eq.alpha, eq.beta)],
        )
        matrix = operator.to_sparse().astype(dtype, copy=False)
        constraints = []
        vector = np.array(rhs, dtype=dtype, copy=True).ravel()
        indices = np.arange(vector.size).reshape(self.field_shape)
        priority = np.zeros(vector.size)
        for index, name in enumerate(self.axes):
            for side, condition in enumerate(self.boundaries.pairs[index]):
                if not isinstance(condition, Robin):
                    continue
                rows = np.take(indices, -side, axis=len(self.axes) - 1 - index).ravel()
                level = 1 if condition.beta else 2
                if level == 2 and np.any(
                    vector[rows[priority[rows] == 2]] != condition.value / condition.alpha
                ):
                    raise ValueError("Incompatible corner values")
                rows = rows[priority[rows] < level]
                if not rows.size:
                    continue
                replacement = sparse.csr_matrix(
                    (np.ones(rows.size, dtype=dtype), (np.arange(rows.size), rows)),
                    shape=(rows.size, vector.size),
                )
                if condition.beta:
                    normal = self.gradient()[index].to_sparse()[rows]
                    replacement = replacement * condition.alpha + (2 * side - 1) * condition.beta * normal
                constraints.append((rows, level, replacement))
                vector[rows] = condition.value / condition.alpha if level == 2 else condition.value
                priority[rows] = level
        if not constraints:
            return matrix, vector
        # Stack only active rows, then undo the permutation without a dense face-by-volume block.
        interior = np.flatnonzero(priority == 0)
        blocks = [matrix[interior]]
        ordering = [interior]
        for rows, level, replacement in constraints:
            keep = priority[rows] == level
            blocks.append(replacement[keep])
            ordering.append(rows[keep])
        return sparse.vstack(blocks, format="csr")[np.argsort(np.concatenate(ordering))], vector

    def diffusion(self, *, coefficient, average="harmonic"):
        """Construct conservative Cartesian div(a grad) from nearest-neighbor fluxes.

        Parameters
        ----------
        coefficient : array_like
            Positive real nodal material values with field shape.
        average : str
            Harmonic (equal half-cell resistances) or arithmetic face mean.

        Returns
        -------
        Operator
            Second-order flux operator on uniform grids. Symmetric endpoints
            have half control volumes. ZERO uses a zero exterior neighbor.
        """
        values = np.asarray(coefficient)
        if self.system != "cartesian" or self.accuracy != 2 or None in self.spacing:
            raise ValueError("Diffusion requires a second-order uniform Cartesian grid")
        if (
            values.shape != self.field_shape
            or np.iscomplexobj(values)
            or not np.isfinite(values).all()
            or np.any(values <= 0)
        ):
            raise ValueError("Expected positive finite real coefficients with field shape")
        if average not in ("arithmetic", "harmonic"):
            raise ValueError("Invalid interface average")
        values = values.astype(float)
        terms = []
        for index, (size, step, faces) in enumerate(zip(self.shape, self.spacing, self.boundaries.pairs)):
            axis = len(self.axes) - 1 - index
            neighbors = np.roll(values, -1, axis=axis)
            conductance = (
                2 / (1 / values + 1 / neighbors) if average == "harmonic" else (values + neighbors) / 2
            )
            incidence = sparse.eye(size, format="csr")
            forward = _wrapped_difference(identity=incidence, face=faces[0])
            volumes = np.ones(size)
            if faces[0] != BoundaryValue.PERIODIC and not isinstance(faces[0], Bloch):
                np.moveaxis(conductance, axis, 0)[-1] = 0
                for side, face in enumerate(faces):
                    if face == BoundaryValue.SYMMETRIC:
                        volumes[-side] = 0.5
                    elif face == BoundaryValue.ZERO:
                        loss = np.zeros_like(values)
                        np.moveaxis(loss, axis, 0)[-side] = np.moveaxis(values, axis, 0)[-side] / step**2
                        terms.append(-Diagonal(loss))
                    elif not isinstance(face, Robin):
                        raise ValueError("Unsupported flux boundary")
            gradient = axis_operator(shape=self.field_shape, axis=axis, matrix=forward / step)
            divergence = axis_operator(
                shape=self.field_shape, axis=axis, matrix=sparse.diags(-1 / volumes) @ forward.getH() / step
            )
            terms.append(divergence @ Diagonal(conductance) @ gradient)
        return sum(terms[1:], terms[0])
