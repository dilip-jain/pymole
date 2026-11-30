"""Type declarations for the compiled MOLE operator module."""

# pylint: disable=missing-class-docstring,missing-function-docstring,too-many-arguments,too-many-positional-arguments,too-many-locals,unused-argument

from numbers import Real
from typing import List, Sequence, Tuple, overload

from numpy import float64
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, spmatrix

_Vector = NDArray[float64]


class _Operator:
    def to_scipy_sparse(self) -> csc_matrix: ...
    def apply(self, v: _Vector) -> _Vector: ...
    def __matmul__(self, v: _Vector) -> _Vector: ...
    def shape(self) -> Tuple[int, int]: ...
    def nnz(self) -> int: ...


def add_scalar_bc(
    matrix: object,
    rhs: _Vector,
    k: int,
    dimensions: Tuple[int, ...],
    spacings: Tuple[float, ...],
    dc: Sequence[float],
    nc: Sequence[float],
    boundary_values: Sequence[Sequence[float]],
) -> Tuple[csc_matrix, _Vector]: ...


def create_scalar_bc_lhs(
    k: int,
    dimensions: Tuple[int, ...],
    spacings: Tuple[float, ...],
    dc: Sequence[float],
    nc: Sequence[float],
) -> Tuple[csc_matrix, ...]: ...


def apply_scalar_bc_rhs(
    rhs: _Vector,
    dc: Sequence[float],
    nc: Sequence[float],
    boundary_values: Sequence[Sequence[float]],
    side_rows: Sequence[Sequence[int]],
) -> _Vector: ...


def apply_scalar_bc_rhs_1d(
    rhs: _Vector,
    boundary_values: Sequence[float],
    indices: Sequence[int],
) -> _Vector: ...


class Gradient(_Operator):
    @overload
    def __init__(self, k: int, m: int, dx: float) -> None: ...
    @overload
    def __init__(self, k: int, m: int, n: int, dx: float, dy: float) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        o: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, dx: float, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        dx: float,
        dy: float,
        dc: Sequence[int],
        nc: Sequence[int],
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        o: int,
        dx: float,
        dy: float,
        dz: float,
        dc: Sequence[int],
        nc: Sequence[int],
    ) -> None: ...

    def to_scipy_sparse(self) -> csc_matrix: ...
    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: "InterpolFtoC") -> csc_matrix: ...
    def getP(self) -> List[float]: ...


class Divergence(_Operator):
    @overload
    def __init__(self, k: int, m: int, dx: float) -> None: ...
    @overload
    def __init__(self, k: int, m: int, n: int, dx: float, dy: float) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        o: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, dx: float, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        dx: float,
        dy: float,
        dc: Sequence[int],
        nc: Sequence[int],
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        o: int,
        dx: float,
        dy: float,
        dz: float,
        dc: Sequence[int],
        nc: Sequence[int],
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Gradient) -> csc_matrix: ...
    @overload
    def __mul__(self, other: "InterpolCtoF") -> csc_matrix: ...
    def getQ(self) -> List[float]: ...


class Laplacian(_Operator):
    @overload
    def __init__(self, k: int, m: int, dx: float) -> None: ...
    @overload
    def __init__(self, k: int, m: int, n: int, dx: float, dy: float) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        n: int,
        o: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...
    def __rmul__(self, other: Real) -> csc_matrix: ...
    @overload
    def __add__(self, other: "RobinBC") -> csc_matrix: ...
    @overload
    def __add__(self, other: "MixedBC") -> csc_matrix: ...


class Interpol(_Operator):
    @overload
    def __init__(self, m: int, c: float) -> None: ...
    @overload
    def __init__(self, m: int, n: int, c1: float, c2: float) -> None: ...
    @overload
    def __init__(
        self,
        m: int,
        n: int,
        o: int,
        c1: float,
        c2: float,
        c3: float,
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...
    def __rmul__(self, other: Real) -> csc_matrix: ...


class InterpolCtoF(_Operator):
    @overload
    def __init__(self, k: int, m: int, dc: Sequence[int], nc: Sequence[int]) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, o: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Divergence) -> csc_matrix: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...


class InterpolCtoN(_Operator):
    @overload
    def __init__(self, k: int, m: int, dc: Sequence[int], nc: Sequence[int]) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, o: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...


class InterpolFtoC(_Operator):
    @overload
    def __init__(self, k: int, m: int, dc: Sequence[int], nc: Sequence[int]) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, o: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Gradient) -> csc_matrix: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...


class InterpolNtoC(_Operator):
    @overload
    def __init__(self, k: int, m: int, dc: Sequence[int], nc: Sequence[int]) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...
    @overload
    def __init__(
        self, k: int, m: int, n: int, o: int, dc: Sequence[int], nc: Sequence[int]
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...


class RobinBC(_Operator):
    @overload
    def __init__(self, k: int, m: int, dx: float, a: float, b: float) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        dx: float,
        n: int,
        dy: float,
        a: float,
        b: float,
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        dx: float,
        n: int,
        dy: float,
        o: int,
        dz: float,
        a: float,
        b: float,
    ) -> None: ...

    @overload
    def __mul__(self, other: _Vector) -> _Vector: ...
    @overload
    def __mul__(self, other: Real) -> csc_matrix: ...
    def __rmul__(self, other: Real) -> csc_matrix: ...


class MixedBC(_Operator):
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        dx: float,
        left: str,
        coeffs_left: Sequence[float],
        right: str,
        coeffs_right: Sequence[float],
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        dx: float,
        n: int,
        dy: float,
        left: str,
        coeffs_left: Sequence[float],
        right: str,
        coeffs_right: Sequence[float],
        bottom: str,
        coeffs_bottom: Sequence[float],
        top: str,
        coeffs_top: Sequence[float],
    ) -> None: ...
    @overload
    def __init__(
        self,
        k: int,
        m: int,
        dx: float,
        n: int,
        dy: float,
        o: int,
        dz: float,
        left: str,
        coeffs_left: Sequence[float],
        right: str,
        coeffs_right: Sequence[float],
        bottom: str,
        coeffs_bottom: Sequence[float],
        top: str,
        coeffs_top: Sequence[float],
        front: str,
        coeffs_front: Sequence[float],
        back: str,
        coeffs_back: Sequence[float],
    ) -> None: ...



class Utils:
    def __init__(self) -> None: ...
    @staticmethod
    def spkron(A: spmatrix, B: spmatrix) -> csc_matrix: ...
    @staticmethod
    def spjoin_rows(A: spmatrix, B: spmatrix) -> csc_matrix: ...
    @staticmethod
    def spjoin_cols(A: spmatrix, B: spmatrix) -> csc_matrix: ...
    @overload
    def meshgrid(self, x: _Vector, y: _Vector) -> Tuple[_Vector, _Vector]: ...
    @overload
    def meshgrid(
        self, x: _Vector, y: _Vector, z: _Vector
    ) -> Tuple[_Vector, _Vector, _Vector]: ...
    @staticmethod
    def trapz(x: _Vector, y: _Vector) -> float: ...
