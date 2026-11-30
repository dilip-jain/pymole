"""Base classes and interfaces for PyMOLE operators."""

from abc import ABC, abstractmethod
from numbers import Real
from typing import Any, Optional, Tuple

import numpy as np
from scipy.sparse import csc_matrix


_VECTOR_OPERATOR_KINDS = {
    "divergence",
    "gradient",
    "laplacian",
    "interpol",
    "interpol_ctof",
    "interpol_cton",
    "interpol_ftoc",
    "interpol_ntoc",
}
_RIGHT_SCALAR_OPERATOR_KINDS = {
    "interpol",
    "laplacian",
    "robin_bc",
    "interpol_ctof",
    "interpol_cton",
    "interpol_ftoc",
    "interpol_ntoc",
}
_LEFT_SCALAR_OPERATOR_KINDS = {"interpol", "laplacian", "robin_bc"}
_COMPOSITION_OPERATOR_KINDS = {
    ("divergence", "gradient"),
    ("interpol_ctof", "divergence"),
    ("interpol_ftoc", "gradient"),
    ("divergence", "interpol_ctof"),
    ("gradient", "interpol_ftoc"),
}


class MimeticOperator(ABC):
    """Abstract base class for all mimetic operators.
    
    Attributes:
        n (int): Number of grid points
        h (float): Grid spacing
        _matrix (scipy.sparse.spmatrix): Sparse matrix representation of the operator
    """

    _mole_operator_kind: Optional[str] = None

    def __init__(self, n: int, h: float):
        """Initialize the mimetic operator.
        
        Args:
            n: Number of grid points
            h: Grid spacing
        """
        if n <= 0:
            raise ValueError("Number of grid points must be positive")
        if h <= 0:
            raise ValueError("Grid spacing must be positive")

        self.n = n
        self.h = h
        self._matrix: Optional[csc_matrix] = None

    def __mul__(self, other: Any) -> Any:
        kind = self._mole_operator_kind
        if isinstance(other, np.ndarray):
            if kind not in _VECTOR_OPERATOR_KINDS:
                return NotImplemented
            if other.ndim != 1:
                raise ValueError("MOLE operator multiplication requires a vector")
            return self.matrix @ other

        if isinstance(other, Real):
            if kind not in _RIGHT_SCALAR_OPERATOR_KINDS:
                return NotImplemented
            return csc_matrix(self.matrix * float(other))

        other_kind = getattr(other, "_mole_operator_kind", None)
        if (kind, other_kind) in _COMPOSITION_OPERATOR_KINDS:
            return csc_matrix(self.matrix @ other.matrix)
        return NotImplemented

    def __rmul__(self, other: Any) -> Any:
        if (
            isinstance(other, Real)
            and self._mole_operator_kind in _LEFT_SCALAR_OPERATOR_KINDS
        ):
            return csc_matrix(float(other) * self.matrix)
        return NotImplemented

    def __add__(self, other: Any) -> Any:
        if (
            self._mole_operator_kind == "laplacian"
            and getattr(other, "_mole_operator_kind", None)
            in {"robin_bc", "mixed_bc"}
        ):
            return csc_matrix(self.matrix + other.matrix)
        return NotImplemented

    @abstractmethod
    def _build_matrix(self) -> csc_matrix:
        """Build the operator matrix.
        
        Returns:
            scipy.sparse.csc_matrix: Sparse matrix representation
        """
        # pylint: disable=unnecessary-pass
        pass

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        """Implement matrix multiplication (@) operator.
        
        Args:
            x: Input vector/matrix
            
        Returns:
            numpy.ndarray: Result of operator application
        """
        if self._matrix is None:
            self._matrix = self._build_matrix()
        return self._matrix @ x

    @property
    def matrix(self) -> csc_matrix:
        """Get the operator matrix.
        
        Returns:
            scipy.sparse.csc_matrix: Sparse matrix representation
        """
        if self._matrix is None:
            self._matrix = self._build_matrix()
        return self._matrix

    def to_scipy_sparse(self) -> csc_matrix:
        """Return the operator in SciPy CSC format."""
        return csc_matrix(self.matrix)

    def shape(self) -> Tuple[int, int]:
        """Return the matrix dimensions as ``(rows, columns)``."""
        return self.matrix.get_shape()

    def nnz(self) -> int:
        """Return the number of stored non-zero matrix entries."""
        return int(self.matrix.nnz)
