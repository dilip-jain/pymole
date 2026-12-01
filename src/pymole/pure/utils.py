"""Pure-Python implementations of MOLE sparse utility operations."""

from typing import Optional, Tuple, Union, overload

import numpy as np
from scipy import sparse


def _sparse_matrix(value: sparse.spmatrix) -> sparse.csc_matrix:
    if not sparse.issparse(value):
        raise TypeError("MOLE sparse utility inputs must be SciPy sparse matrices")
    return sparse.csc_matrix(value)


def _vector(value: np.ndarray) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.ndim != 1:
        raise ValueError("MOLE utility inputs must be one-dimensional vectors")
    return result


class Utils:
    """MOLE sparse and grid utilities.

    ``spsolve_eigen`` is unavailable in this build because pinned MOLE
    conditionally compiles it only when built with Eigen support.
    """

    @staticmethod
    def spkron(
        A: sparse.spmatrix, B: sparse.spmatrix
    ) -> sparse.csc_matrix:
        return sparse.csc_matrix(
            sparse.kron(_sparse_matrix(A), _sparse_matrix(B))
        )

    @staticmethod
    def spjoin_rows(
        A: sparse.spmatrix, B: sparse.spmatrix
    ) -> sparse.csc_matrix:
        left = _sparse_matrix(A)
        right = _sparse_matrix(B)
        if left.get_shape()[0] != right.get_shape()[0]:
            raise ValueError("Matrices must have the same number of rows")
        return sparse.csc_matrix(sparse.hstack((left, right), format="csc"))

    @staticmethod
    def spjoin_cols(
        A: sparse.spmatrix, B: sparse.spmatrix
    ) -> sparse.csc_matrix:
        top = _sparse_matrix(A)
        bottom = _sparse_matrix(B)
        if top.get_shape()[1] != bottom.get_shape()[1]:
            raise ValueError("Matrices must have the same number of columns")
        return sparse.csc_matrix(sparse.vstack((top, bottom), format="csc"))

    @overload
    def meshgrid(
        self, x: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]: ...

    @overload
    def meshgrid(
        self, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def meshgrid(
        self, x: np.ndarray, y: np.ndarray, z: Optional[np.ndarray] = None
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray],
    ]:
        vectors = (_vector(x), _vector(y))
        if any(vector.size == 0 for vector in vectors):
            raise ValueError("meshgrid coordinate vectors must be nonempty")
        if z is None:
            x_grid, y_grid = np.meshgrid(*vectors, indexing="xy")
            return x_grid, y_grid
        z_values = _vector(z)
        if z_values.size == 0:
            raise ValueError("meshgrid coordinate vectors must be nonempty")
        x_grid, y_grid, z_grid = np.meshgrid(
            vectors[0], vectors[1], z_values, indexing="ij"
        )
        return x_grid, y_grid, z_grid

    @staticmethod
    def trapz(x: np.ndarray, y: np.ndarray) -> float:
        x_values = _vector(x)
        y_values = _vector(y)
        if x_values.size != y_values.size:
            raise ValueError("x and y must have the same number of values")
        if x_values.size < 2:
            return 0.0
        return float(
            np.sum(np.diff(x_values) * (y_values[:-1] + y_values[1:])) * 0.5
        )
