"""Lazy tensor operators with explicit sparse export."""

from dataclasses import dataclass
from math import prod
from numbers import Number
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator


@dataclass(frozen=True)
class Triplet:
    """Sparse coordinates with integer rows, integer columns and numeric values."""

    rows: np.ndarray
    columns: np.ndarray
    values: np.ndarray


class Operator:
    """A linear map on fields of fixed NumPy shape, constructed by Grid or Diagonal."""

    def __init__(self, *, shape, action, assemble, dtype=float):
        self.shape = shape
        self._action = action
        self._assemble = assemble
        self.dtype = np.dtype(dtype)

    def apply(self, field):
        """Apply without global assembly.

        Parameters
        ----------
        field : array_like
            Real or complex data with physical axes reversed.

        Returns
        -------
        ndarray
            Result with the same shape as the field.
        """
        array = np.asarray(field)
        if array.shape != self.shape:
            raise ValueError(f"Expected field shape {self.shape}")
        return self._action(array, False)

    def to_sparse(self, *, format="csr", dtype=None):
        """Assemble a SciPy sparse matrix acting on C-flattened fields.

        Parameters
        ----------
        format : str
            SciPy sparse format, such as csr, csc or coo.
        dtype : numpy.dtype, optional
            Floating or complex storage precision. Complex operators require
            a complex dtype. Assembly uses the original coefficient precision.

        Returns
        -------
        scipy.sparse.spmatrix
            Square matrix with one row per field sample.
        """
        target = self.dtype if dtype is None else np.dtype(dtype)
        if (
            target.kind not in "fc"
            or target.itemsize < 4
            or (self.dtype.kind == "c" and target.kind != "c")
        ):
            raise ValueError("Choose a floating or complex dtype that preserves complex coefficients")
        matrix = self._assemble().tocsr(copy=True)
        matrix.sum_duplicates()
        matrix = matrix.astype(target, copy=False)
        matrix.eliminate_zeros()
        return matrix.asformat(format)

    def to_triplet(self, *, dtype=None):
        """Export independent row, column and value arrays in COO order."""
        matrix = self.to_sparse(format="coo", dtype=dtype)
        return Triplet(matrix.row, matrix.col, matrix.data)

    def to_linear_operator(self):
        """Return a matrix-free SciPy LinearOperator with a Hermitian adjoint."""
        count = prod(self.shape)
        return LinearOperator(
            (count, count),
            dtype=self.dtype,
            matvec=lambda vector: self._action(vector.reshape(self.shape), False).ravel(),
            rmatvec=lambda vector: self._action(vector.reshape(self.shape), True).ravel(),
        )

    def to_gpu(self):
        """Transfer an assembled CSR matrix to a CUDA device using optional CuPy."""
        from cupyx.scipy.sparse import csr_matrix

        return csr_matrix(self.to_sparse())

    def _check(self, other):
        """Require matching field dimensions for binary operations."""
        if not isinstance(other, Operator) or other.shape != self.shape:
            raise ValueError("Operators must have matching field shapes")

    def __add__(self, other):
        self._check(other)
        return Operator(
            shape=self.shape,
            dtype=np.result_type(self.dtype, other.dtype),
            action=lambda field, adj: self._action(field, adj) + other._action(field, adj),
            assemble=lambda: self._assemble() + other._assemble(),
        )

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, scalar):
        if not isinstance(scalar, Number) or not np.isfinite(scalar):
            raise TypeError("Expected a finite scalar")
        return Operator(
            shape=self.shape,
            dtype=np.result_type(self.dtype, scalar),
            action=lambda field, adj: (np.conj(scalar) if adj else scalar) * self._action(field, adj),
            assemble=lambda: scalar * self._assemble(),
        )

    __rmul__ = __mul__

    def __matmul__(self, other):
        self._check(other)
        return Operator(
            shape=self.shape,
            dtype=np.result_type(self.dtype, other.dtype),
            action=lambda field, adj: other._action(self._action(field, True), True)
            if adj
            else self._action(other._action(field, False), False),
            assemble=lambda: self._assemble() @ other._assemble(),
        )


class Diagonal(Operator):
    """Multiply pointwise by a finite, real or complex coefficient field.

    Parameters
    ----------
    values : array_like
        Coefficients copied once at their original dimensions.
    shape : tuple of int, optional
        NumPy field shape. Broadcast dimensions remain compact until assembly.
    """

    def __init__(self, values, *, shape=None):
        array = np.array(values, copy=True)
        if not array.ndim or not array.size or not np.isfinite(array).all():
            raise ValueError("Expected a nonempty finite field")
        array = array.astype(np.result_type(float, array.dtype), copy=False)
        field_shape = array.shape if shape is None else tuple(shape)
        broadcast = np.broadcast_to(array, field_shape)
        super().__init__(
            shape=field_shape,
            dtype=array.dtype,
            action=lambda field, adj: (array.conj() if adj else array) * field,
            assemble=lambda: sparse.diags(broadcast.ravel(), format="csr"),
        )


def axis_operator(*, shape, axis, matrix):
    """Lift a one-dimensional sparse factor onto a NumPy axis."""

    def action(field, adj):
        """Apply to all lines in one sparse matrix product."""
        lines = np.moveaxis(field, axis, 0)
        output = (matrix.getH() if adj else matrix) @ lines.reshape(lines.shape[0], -1)
        return np.moveaxis(output.reshape(lines.shape), 0, axis)

    return Operator(
        shape=shape,
        action=action,
        assemble=lambda: lift_matrix(shape=shape, axis=axis, matrix=matrix),
        dtype=matrix.dtype,
    )


def lift_matrix(*, shape, axis, matrix):
    """Insert identity factors to preserve C-order indexing."""
    result = matrix
    before, after = prod(shape[:axis]), prod(shape[axis + 1 :])
    if after > 1:
        result = sparse.kron(result, sparse.eye(after), format="csr")
    if before > 1:
        result = sparse.kron(sparse.eye(before), result, format="csr")
    return result
