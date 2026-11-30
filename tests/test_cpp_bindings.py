"""Tests for the optional native operator bindings."""

import importlib
import inspect
from typing import Any, Literal, Tuple, Union, cast, get_overloads

import numpy as np
import pytest
from scipy import sparse

import pymole
from pymole import pure
from pymole.pure.operators import (
    MimeticDivergence as PureDivergence,
    MimeticGradient as PureGradient,
    MimeticInterpol as PureInterpol,
    MimeticInterpolCtoF as PureInterpolCtoF,
    MimeticInterpolCtoN as PureInterpolCtoN,
    MimeticInterpolFtoC as PureInterpolFtoC,
    MimeticInterpolNtoC as PureInterpolNtoC,
)

Boundary = Literal["periodic", "nonperiodic"]
AxisBoundaries = Union[Boundary, Tuple[Boundary, ...]]


def _native_backend() -> Any:
    try:
        return importlib.import_module("pymole.cpp")
    except ImportError as exc:
        cause = exc.__cause__
        cause_name = getattr(cause, "name", "")
        if isinstance(cause, ModuleNotFoundError) and cause_name.endswith("._operators"):
            pytest.skip(f"Native extension is not installed: {exc}")
        if isinstance(cause, ImportError) and "cannot import name '_operators'" in str(cause):
            pytest.skip(f"Native extension is not installed: {exc}")
        if isinstance(cause, ImportError) and "DLL load failed" in str(cause):
            pytest.skip(f"Native extension is not loadable: {exc}")
        raise


def test_gradient_matches_python_and_exports_csc():
    """Check native gradient parity and CSC matrix export."""
    native = _native_backend()
    grid_size, spacing = 20, 0.05
    native_gradient = native.MimeticGradient(grid_size, spacing)
    python_gradient = PureGradient(grid_size, spacing)

    assert sparse.isspmatrix_csc(native_gradient.matrix)
    np.testing.assert_allclose(
        native_gradient.matrix.toarray(),
        sparse.csc_matrix(python_gradient.matrix).toarray(),
        rtol=0,
        atol=1e-12,
    )

    values = np.linspace(0.0, 1.0, grid_size + 2)
    np.testing.assert_allclose(
        native_gradient @ values,
        native_gradient.matrix @ values,
        rtol=0,
        atol=1e-12,
    )


def test_divergence_application_matches_matrix():
    """Check native divergence application against its sparse matrix."""
    native = _native_backend()
    grid_size, spacing = 20, 0.05
    divergence = native.MimeticDivergence(grid_size, spacing)
    values = np.linspace(0.0, 1.0, grid_size + 1)

    assert divergence.matrix.shape == (grid_size + 2, grid_size + 1)
    np.testing.assert_allclose(
        divergence @ values,
        divergence.matrix @ values,
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_operator_application_matches_for_strided_and_matrix_inputs(backend):
    """Keep vector and matrix application consistent across both APIs."""
    previous_backend = pymole.get_backend()
    try:
        pymole.use_backend(backend)
        operators = (
            pymole.Gradient(2, 8, 0.125),
            pymole.create_gradient(8, 0.125),
        )
        vector = np.arange(20.0)[::2]
        matrix = np.column_stack((vector, vector + 1.0))
        tiny_vector = np.zeros(10)
        tiny_vector[1] = 1e-16

        for operator in operators:
            sparse_matrix = operator.to_scipy_sparse()
            np.testing.assert_allclose(
                operator @ vector,
                sparse_matrix @ vector,
                rtol=1e-13,
                atol=1e-30,
            )
            np.testing.assert_allclose(
                operator.apply(matrix),
                sparse_matrix @ matrix,
                rtol=1e-13,
                atol=1e-30,
            )
            np.testing.assert_allclose(
                operator * vector,
                sparse_matrix @ vector,
                rtol=1e-13,
                atol=1e-30,
            )
            expected_tiny = sparse_matrix @ tiny_vector
            actual_tiny = operator @ tiny_vector
            assert np.any(expected_tiny != 0.0)
            np.testing.assert_allclose(
                actual_tiny, expected_tiny, rtol=1e-13, atol=1e-30
            )
    finally:
        pymole.use_backend(previous_backend)


def test_laplacian_is_divergence_composed_with_gradient():
    """Check the native Laplacian equals divergence composed with gradient."""
    native = _native_backend()
    grid_size, spacing = 20, 0.05
    gradient = native.MimeticGradient(grid_size, spacing)
    divergence = native.MimeticDivergence(grid_size, spacing)
    laplacian = native.MimeticLaplacian(grid_size, spacing)

    np.testing.assert_allclose(
        laplacian.matrix.toarray(),
        (divergence.matrix @ gradient.matrix).toarray(),
        rtol=0,
        atol=1e-12,
    )


def test_interpolation_matches_python_before_apply():
    """Check sparse interpolation export before any operator application."""
    native = _native_backend()
    grid_size, spacing, weight = 9, 0.125, 0.3
    native_interpol = native.MimeticInterpol(grid_size, spacing, weight)
    python_interpol = PureInterpol(grid_size, spacing, weight)

    np.testing.assert_allclose(
        native_interpol.matrix.toarray(),
        sparse.csc_matrix(python_interpol.matrix).toarray(),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("k", "m", "expected"),
    [
        (2, 5, (0.5, 0.5)),
        (4, 9, (-16 / 112, 70 / 112, 70 / 112, -14 / 112, 2 / 112)),
        (6, 13, (-768 / 8448, 4158 / 8448, 6930 / 8448, -2772 / 8448,
                 1188 / 8448, -330 / 8448, 42 / 8448)),
        (8, 17, (-1 / 15, 429 / 1024, 1001 / 1024, -3003 / 5120,
                 429 / 1024, -715 / 3072, 91 / 1024, -21 / 1024, 11 / 5120)),
    ],
)
def test_ctof_cpp_binding_matches_pinned_reference_and_python(k, m, expected):
    """Validate native CtoF against pinned MOLE coefficients and pure Python."""
    native = _native_backend()
    native_operator = native.MimeticInterpolCtoF(m, k=k)
    pure_operator = PureInterpolCtoF(m, k=k)

    assert native_operator.matrix.shape == (m + 1, m + 2)
    np.testing.assert_allclose(
        native_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        native_operator.matrix.getrow(1).data,
        expected,
        rtol=0,
        atol=1e-14,
    )
    raw_operator = native.InterpolCtoF(k, m, [1, 1], [0, 0])
    assert raw_operator.shape() == (m + 1, m + 2)
    np.testing.assert_allclose(
        raw_operator.to_scipy_sparse().toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.parametrize(
    ("k", "m", "expected_entries"),
    [
        (2, 5, ((0, 0, 0.5), (0, 4, 0.5))),
        (4, 9, ((0, 0, 72 / 128), (0, 8, 72 / 128),
                (0, 7, -8 / 128), (0, 1, -8 / 128))),
        (6, 13, ((0, 0, 600 / 1024), (0, 12, 600 / 1024),
                 (0, 11, -100 / 1024), (0, 10, 12 / 1024),
                 (0, 2, 12 / 1024), (0, 1, -100 / 1024))),
        (8, 17, ((0, 0, 1225 / 2048), (0, 16, 1225 / 2048),
                 (0, 15, -245 / 2048), (0, 14, 49 / 2048),
                 (0, 13, -5 / 2048), (0, 3, -5 / 2048),
                 (0, 2, 49 / 2048), (0, 1, -245 / 2048))),
    ],
)
def test_ctof_cpp_periodic_and_multidimensional_shapes(k, m, expected_entries):
    """Check native periodic stencils and multidimensional MOLE assembly."""
    native = _native_backend()
    native_operator = native.MimeticInterpolCtoF(m, boundary="periodic", k=k)
    pure_operator = PureInterpolCtoF(m, boundary="periodic", k=k)
    assert native_operator.matrix.shape == (m, m)
    np.testing.assert_allclose(
        native_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )
    for row, column, expected in expected_entries:
        assert native_operator.matrix[row, column] == pytest.approx(expected)

    multidimensional = (
        ((9, 10), "nonperiodic", 2, (199, 264)),
        ((9, 10), "periodic", 2, (180, 180)),
        ((9, 10, 11), ("periodic", "nonperiodic", "periodic"), 2, (3069, 3564)),
    )
    for dimensions, boundary, order, expected_shape in multidimensional:
        native_grid = native.MimeticInterpolCtoF(
            dimensions, boundary=boundary, k=order
        )
        pure_grid = PureInterpolCtoF(
            dimensions, boundary=cast(AxisBoundaries, boundary), k=order
        )
        assert native_grid.matrix.shape == expected_shape
        difference = (native_grid.matrix - pure_grid.matrix).tocsc()
        np.testing.assert_allclose(
            difference.data,
            np.zeros_like(difference.data),
            rtol=0,
            atol=1e-14,
        )
        row_sums = np.asarray(native_grid.matrix.sum(axis=1)).ravel()
        active_rows = native_grid.matrix.getnnz(axis=1) > 0
        np.testing.assert_allclose(row_sums[active_rows], 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("k", "m", "first_col", "expected"),
    [
        (2, 5, 1, (0.5, 0.5)),
        (4, 9, 0, (-16 / 112, 70 / 112, 70 / 112, -14 / 112, 2 / 112)),
        (6, 13, 0, (-768 / 8448, 4158 / 8448, 6930 / 8448, -2772 / 8448,
                    1188 / 8448, -330 / 8448, 42 / 8448)),
        (8, 17, 0, (-1 / 15, 429 / 1024, 1001 / 1024, -3003 / 5120,
                    429 / 1024, -715 / 3072, 91 / 1024, -21 / 1024, 11 / 5120)),
    ],
)
def test_cton_cpp_binding_matches_pinned_reference_and_python(
    k, m, first_col, expected
):
    """Validate native CtoN against pinned MOLE coefficients and pure Python."""
    native = _native_backend()
    native_operator = native.MimeticInterpolCtoN(m, k=k)
    pure_operator = PureInterpolCtoN(m, k=k)

    assert native_operator.matrix.shape == (m + 1, m + 2)
    np.testing.assert_allclose(
        native_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        native_operator.matrix[1, first_col:first_col + len(expected)].toarray()[0],
        expected,
        rtol=0,
        atol=1e-14,
    )
    raw_operator = native.InterpolCtoN(k, m, [1, 1], [0, 0])
    assert raw_operator.shape() == (m + 1, m + 2)
    np.testing.assert_allclose(
        raw_operator.to_scipy_sparse().toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )


def test_cton_cpp_periodic_and_multidimensional_shapes():
    """Check native CtoN periodic stencils and tensor-product assembly."""
    native = _native_backend()
    periodic = native.MimeticInterpolCtoN(9, boundary="periodic", k=4)
    assert periodic.matrix.shape == (9, 9)
    assert periodic.matrix[0, 0] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 8] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 7] == pytest.approx(-8 / 128)
    assert periodic.matrix[0, 1] == pytest.approx(-8 / 128)

    for dimensions, boundary, expected_shape in (
        ((9, 10), "nonperiodic", (110, 132)),
        ((9, 10), "periodic", (90, 90)),
        ((9, 10, 11), ("periodic", "nonperiodic", "periodic"), (1089, 1188)),
    ):
        native_grid = native.MimeticInterpolCtoN(dimensions, boundary=boundary, k=2)
        pure_grid = PureInterpolCtoN(
            dimensions, boundary=cast(AxisBoundaries, boundary), k=2
        )
        assert native_grid.matrix.shape == expected_shape
        difference = (native_grid.matrix - pure_grid.matrix).tocsc()
        np.testing.assert_allclose(difference.data, np.zeros_like(difference.data),
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            native_grid @ np.ones(expected_shape[1]),
            pure_grid @ np.ones(expected_shape[1]),
            rtol=0,
            atol=1e-14,
        )


@pytest.mark.parametrize(
    ("k", "m", "expected"),
    [
        (2, 5, (0.5,)),
        (4, 9, (35 / 128, 140 / 128, -70 / 128, 28 / 128, -5 / 128)),
        (6, 13, (231 / 1024, 1386 / 1024, -1155 / 1024, 924 / 1024,
                 -495 / 1024, 154 / 1024, -21 / 1024)),
        (8, 17, (6435 / 32768, 6435 / 4096, -15015 / 8192, 9009 / 4096,
                 -32175 / 16384, 5005 / 4096, -4095 / 8192, 495 / 4096,
                 -429 / 32768)),
    ],
)
def test_ftoc_cpp_binding_matches_pinned_reference_and_python(k, m, expected):
    """Validate native FtoC against pinned MOLE coefficients and pure Python."""
    native = _native_backend()
    native_operator = native.MimeticInterpolFtoC(m, k=k)
    pure_operator = PureInterpolFtoC(m, k=k)

    assert native_operator.matrix.shape == (m + 2, m + 1)
    np.testing.assert_allclose(
        native_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        native_operator.matrix[1, :len(expected)].toarray()[0],
        expected,
        rtol=0,
        atol=1e-14,
    )
    raw_operator = native.InterpolFtoC(k, m, [1, 1], [0, 0])
    assert raw_operator.shape() == (m + 2, m + 1)
    np.testing.assert_allclose(
        raw_operator.to_scipy_sparse().toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )


def test_ftoc_cpp_periodic_and_multidimensional_shapes():
    """Check native FtoC periodic behavior and multidimensional assembly."""
    native = _native_backend()
    periodic = native.MimeticInterpolFtoC(9, boundary="periodic", k=4)
    assert periodic.matrix.shape == (9, 9)
    assert periodic.matrix[0, 0] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 1] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 2] == pytest.approx(-8 / 128)
    assert periodic.matrix[0, 8] == pytest.approx(-8 / 128)

    for dimensions, boundary, expected_shape in (
        ((9, 10), "nonperiodic", (264, 199)),
        ((9, 10), "periodic", (180, 180)),
        ((9, 10, 11), ("periodic", "nonperiodic", "periodic"), (3564, 3069)),
    ):
        native_grid = native.MimeticInterpolFtoC(dimensions, boundary=boundary, k=2)
        pure_grid = PureInterpolFtoC(
            dimensions, boundary=cast(AxisBoundaries, boundary), k=2
        )
        assert native_grid.matrix.shape == expected_shape
        difference = (native_grid.matrix - pure_grid.matrix).tocsc()
        np.testing.assert_allclose(difference.data, np.zeros_like(difference.data),
                                   rtol=0, atol=1e-14)
        row_sums = np.asarray(native_grid.matrix.sum(axis=1)).ravel()
        active_rows = native_grid.matrix.getnnz(axis=1) > 0
        np.testing.assert_allclose(row_sums[active_rows], 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize(
    ("k", "m", "first_col", "expected"),
    [
        (2, 5, 0, (0.5, 0.5)),
        (4, 9, 0, (35 / 128, 140 / 128, -70 / 128, 28 / 128, -5 / 128)),
        (6, 13, 0, (231 / 1024, 1386 / 1024, -1155 / 1024, 924 / 1024,
                    -495 / 1024, 154 / 1024, -21 / 1024)),
        (8, 17, 0, (6435 / 32768, 6435 / 4096, -15015 / 8192, 9009 / 4096,
                    -32175 / 16384, 5005 / 4096, -4095 / 8192, 495 / 4096,
                    -429 / 32768)),
    ],
)
def test_ntoc_cpp_binding_matches_pinned_reference_and_python(
    k, m, first_col, expected
):
    """Validate native NtoC against pinned MOLE coefficients and pure Python."""
    native = _native_backend()
    native_operator = native.MimeticInterpolNtoC(m, k=k)
    pure_operator = PureInterpolNtoC(m, k=k)
    assert native_operator.matrix.shape == (m + 2, m + 1)
    np.testing.assert_allclose(
        native_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        native_operator.matrix[1, first_col:first_col + len(expected)].toarray()[0],
        expected,
        rtol=0,
        atol=1e-14,
    )
    raw_operator = native.InterpolNtoC(k, m, [1, 1], [0, 0])
    assert raw_operator.shape() == (m + 2, m + 1)
    np.testing.assert_allclose(
        raw_operator.to_scipy_sparse().toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-14,
    )


def test_ntoc_cpp_periodic_and_multidimensional_shapes():
    """Check native NtoC periodic coefficients and tensor-product assembly."""
    native = _native_backend()
    periodic = native.MimeticInterpolNtoC(9, boundary="periodic", k=4)
    assert periodic.matrix.shape == (9, 9)
    assert periodic.matrix[0, 0] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 1] == pytest.approx(72 / 128)
    assert periodic.matrix[0, 2] == pytest.approx(-8 / 128)
    assert periodic.matrix[0, 8] == pytest.approx(-8 / 128)

    for dimensions, boundary, expected_shape in (
        ((9, 10), "nonperiodic", (132, 110)),
        ((9, 10), "periodic", (90, 90)),
        ((9, 10, 11), ("periodic", "nonperiodic", "periodic"), (1188, 1089)),
    ):
        native_grid = native.MimeticInterpolNtoC(dimensions, boundary=boundary, k=2)
        pure_grid = PureInterpolNtoC(
            dimensions, boundary=cast(AxisBoundaries, boundary), k=2
        )
        assert native_grid.matrix.shape == expected_shape
        difference = (native_grid.matrix - pure_grid.matrix).tocsc()
        np.testing.assert_allclose(difference.data, np.zeros_like(difference.data),
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            native_grid @ np.ones(expected_shape[1]),
            np.ones(expected_shape[0]),
            rtol=0,
            atol=1e-14,
        )


def test_public_operator_signatures_match_python():
    """Keep backend-selectable operator constructors API-compatible."""
    native = _native_backend()

    assert set(pure.__all__).issubset(native.__all__)
    for name in (
        "MimeticGradient",
        "MimeticDivergence",
        "MimeticLaplacian",
        "MimeticInterpol",
        "MimeticInterpolCtoF",
        "MimeticInterpolCtoN",
        "MimeticInterpolFtoC",
        "MimeticInterpolNtoC",
        "MimeticRobinBC",
        "MimeticMixedBC",
    ):
        assert inspect.signature(getattr(native, name)) == inspect.signature(
            getattr(pure, name)
        )

    assert "boundary" not in inspect.signature(pure.MimeticLaplacian).parameters
    assert "boundary" not in inspect.signature(pure.MimeticInterpol).parameters
    assert "boundary" not in inspect.signature(native.MimeticLaplacian).parameters
    assert "boundary" not in inspect.signature(native.MimeticInterpol).parameters


def test_backend_public_exports_match():
    """Keep the backend modules' public names interchangeable."""
    native = _native_backend()
    assert set(pure.__all__) == set(native.__all__)


def test_package_root_constructor_overloads_match_pure_contract():
    """Expose the same constructor overloads through the backend dispatcher."""
    for name in (
        "Gradient",
        "Divergence",
        "Laplacian",
        "Interpol",
        "InterpolCtoF",
        "InterpolCtoN",
        "InterpolFtoC",
        "InterpolNtoC",
        "RobinBC",
        "MixedBC",
    ):
        public_overloads = get_overloads(getattr(pymole, name))
        pure_overloads = get_overloads(getattr(pure, name).__init__)
        assert len(public_overloads) == len(pure_overloads), name

        for public_overload, pure_overload in zip(public_overloads, pure_overloads):
            public_parameters = tuple(inspect.signature(public_overload).parameters.values())
            pure_parameters = tuple(inspect.signature(pure_overload).parameters.values())[1:]
            assert public_parameters == pure_parameters, name


def test_mole_shaped_raw_constructors_match_both_backends():
    """Verify the public MOLE constructors are usable with either backend."""
    native = _native_backend()
    previous_backend = pymole.get_backend()
    try:
        pairs = (
            (native.Gradient(2, 8, 0.125), pure.Gradient(2, 8, 0.125)),
            (
                native.Gradient(2, 8, 0.125, [0, 0], [0, 0]),
                pure.Gradient(2, 8, 0.125, [0, 0], [0, 0]),
            ),
            (native.Divergence(2, 8, 0.125), pure.Divergence(2, 8, 0.125)),
            (native.Laplacian(2, 8, 0.125), pure.Laplacian(2, 8, 0.125)),
            (native.Interpol(9, 0.4), pure.Interpol(9, 0.4)),
            (native.Interpol(9, 0.0), pure.Interpol(9, 0.0)),
            (
                native.InterpolCtoF(2, 9, [1, 1], [0, 0]),
                pure.InterpolCtoF(2, 9, [1, 1], [0, 0]),
            ),
            (
                native.InterpolCtoN(2, 9, [1, 1], [0, 0]),
                pure.InterpolCtoN(2, 9, [1, 1], [0, 0]),
            ),
            (
                native.InterpolFtoC(2, 9, [1, 1], [0, 0]),
                pure.InterpolFtoC(2, 9, [1, 1], [0, 0]),
            ),
            (
                native.InterpolNtoC(2, 9, [1, 1], [0, 0]),
                pure.InterpolNtoC(2, 9, [1, 1], [0, 0]),
            ),
            (
                native.RobinBC(2, 9, 0.125, 1.0, 0.5),
                pure.RobinBC(2, 9, 0.125, 1.0, 0.5),
            ),
            (
                native.MixedBC(
                    2, 9, 0.125, "Dirichlet", [1.0], "Neumann", [0.0]
                ),
                pure.MixedBC(
                    2, 9, 0.125, "Dirichlet", [1.0], "Neumann", [0.0]
                ),
            ),
        )
        native_gradient, pure_gradient = pairs[0]
        native_divergence, pure_divergence = pairs[2]
        assert isinstance(native_gradient.getP(), list)
        assert isinstance(pure_gradient.getP(), list)
        assert isinstance(native_divergence.getQ(), list)
        assert isinstance(pure_divergence.getQ(), list)

        for native_operator, pure_operator in pairs:
            assert native_operator.shape() == pure_operator.shape()
            assert native_operator.nnz() == pure_operator.nnz()
            np.testing.assert_allclose(
                native_operator.to_scipy_sparse().toarray(),
                pure_operator.to_scipy_sparse().toarray(),
                rtol=0.0,
                atol=1e-12,
            )

        for name in (
            "InterpolCtoF",
            "InterpolCtoN",
            "InterpolFtoC",
            "InterpolNtoC",
        ):
            for arguments in (
                {"k": 2, "m": 9, "dc": [1, 1], "nc": [0, 0]},
                {
                    "k": 2, "m": 9, "n": 10,
                    "dc": [1, 1, 1, 1], "nc": [0, 0, 0, 0],
                },
                {
                    "k": 2, "m": 9, "n": 10, "o": 11,
                    "dc": [1, 1, 1, 1, 1, 1],
                    "nc": [0, 0, 0, 0, 0, 0],
                },
            ):
                native_operator = getattr(native, name)(**arguments)
                pure_operator = getattr(pure, name)(**arguments)
                assert native_operator.shape() == pure_operator.shape()
                if len(arguments) == 4:
                    np.testing.assert_allclose(
                        native_operator.to_scipy_sparse().toarray(),
                        pure_operator.to_scipy_sparse().toarray(),
                        rtol=0.0,
                        atol=1e-12,
                    )

        for backend_name in ("python", "cpp"):
            pymole.use_backend(backend_name)
            dispatched = pymole.Gradient(k=2, m=8, dx=0.125)
            assert dispatched.shape() == (9, 10)
            dispatched_interpolator = pymole.InterpolCtoF(
                k=2, m=9, dc=[1, 1], nc=[0, 0]
            )
            assert dispatched_interpolator.shape() == (10, 11)
    finally:
        pymole.use_backend(previous_backend)


@pytest.mark.parametrize(
    ("name", "arguments", "exception"),
    [
        ("Gradient", (3, 8, 0.125), ValueError),
        ("Gradient", (2, 0, 0.125), ValueError),
        ("Divergence", (2, 4, 0.125), ValueError),
        ("Laplacian", (2, 4, 0.125), ValueError),
        ("Interpol", (9, 1.5), ValueError),
        ("Interpol", (3, 0.5), ValueError),
        ("InterpolCtoF", (2, 9, [1], [0, 0]), ValueError),
        ("InterpolCtoN", (2, 9, [1], [0, 0]), ValueError),
        ("InterpolFtoC", (2, 9, [1], [0, 0]), ValueError),
        ("InterpolNtoC", (2, 9, [1], [0, 0]), ValueError),
        ("RobinBC", (3, 9, 0.125, 1.0, 0.5), ValueError),
        ("MixedBC", (2, 9, 0.125, "Invalid", [1.0], "Neumann", [0.0]), ValueError),
        ("Gradient", (2, 8, 0.125, [0.5, 0], [0, 0]), TypeError),
        ("InterpolCtoF", (2, 9, [[1, 0]], [0, 0]), TypeError),
        ("Gradient", (2, 8, 0.125, [2**40, 0], [0, 0]), TypeError),
        ("Gradient", (2, -8, 0.125), TypeError),
        ("Gradient", (2, 8, float("nan")), ValueError),
        ("Gradient", (2, 8, float("inf")), ValueError),
        ("Gradient", (True, 8, 0.125), ValueError),
    ],
)
def test_mole_constructor_validation_matches_across_backends(
    name, arguments, exception
):
    """Reject invalid MOLE constructor inputs consistently on both backends."""
    native = _native_backend()
    for backend in (pure, native):
        with pytest.raises(exception):
            getattr(backend, name)(*arguments)


@pytest.mark.parametrize("spacing", [float("nan"), float("inf")])
def test_high_level_grid_spacing_validation_matches_across_backends(spacing):
    """Reject non-finite grid spacings in both high-level implementations."""
    native = _native_backend()
    for backend, operator in (
        (pure, pure.MimeticGradient),
        (native, native.MimeticGradient),
    ):
        with pytest.raises(ValueError):
            operator(8, spacing)


@pytest.mark.parametrize(
    "name",
    (
        "MimeticInterpolCtoF",
        "MimeticInterpolCtoN",
        "MimeticInterpolFtoC",
        "MimeticInterpolNtoC",
    ),
)
def test_directional_interpolators_reject_noninteger_coefficients(name):
    """Keep integer coefficient validation consistent for all directional forms."""
    native = _native_backend()
    for backend in (pure, native):
        with pytest.raises(TypeError):
            getattr(backend, name)(9, dc=[0.5, 0], nc=[0, 0])


@pytest.mark.parametrize(
    ("size", "spacing", "kwargs"),
    [
        (8, 0.1, {}),
        ((8, 8), (0.1, 0.1), {"boundary": "periodic"}),
        ((8, 8), (0.1, 0.1), {"boundary": "nonperiodic"}),
        ((8, 8), (0.1, 0.1), {"boundary": ("nonperiodic", "periodic")}),
        (8, 0.1, {"dc": (0.5, 0.0), "nc": (0.0, 0.0)}),
    ],
)
@pytest.mark.parametrize(
    ("name", "python_operator"),
    [
        ("MimeticGradient", PureGradient),
        ("MimeticDivergence", PureDivergence),
    ],
)
def test_gradient_and_divergence_public_attributes_match_python(
    name, python_operator, size, spacing, kwargs
):
    """Match public boundary metadata and matrices for equivalent inputs."""
    native = _native_backend()
    cpp_operator = getattr(native, name)(size, spacing, **kwargs)
    pure_operator = python_operator(size, spacing, **kwargs)

    assert cpp_operator.boundary == pure_operator.boundary
    np.testing.assert_allclose(
        cpp_operator.matrix.toarray(),
        pure_operator.matrix.toarray(),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_mole_operator_algebra_matches_sparse_reference(backend):
    """Expose the operator overloads declared by pinned MOLE in both backends."""
    previous_backend = pymole.get_backend()
    try:
        pymole.use_backend(backend)
        gradient = pymole.Gradient(2, 9, 0.125)
        divergence = pymole.Divergence(2, 9, 0.125)
        laplacian = pymole.Laplacian(2, 9, 0.125)
        interpolation = pymole.Interpol(9, 0.4)
        c_to_f = pymole.InterpolCtoF(2, 9, [1, 1], [0, 0])
        c_to_n = pymole.InterpolCtoN(2, 9, [1, 1], [0, 0])
        f_to_c = pymole.InterpolFtoC(2, 9, [1, 1], [0, 0])
        n_to_c = pymole.InterpolNtoC(2, 9, [1, 1], [0, 0])
        robin = pymole.RobinBC(2, 9, 0.125, 1.0, 0.5)
        mixed = pymole.MixedBC(
            2, 9, 0.125, "Dirichlet", [1.0], "Neumann", [0.0]
        )

        compositions = (
            (divergence, gradient),
            (c_to_f, divergence),
            (f_to_c, gradient),
            (divergence, c_to_f),
            (gradient, f_to_c),
        )
        for left, right in compositions:
            result = left * right
            assert sparse.issparse(result)
            assert sparse.isspmatrix_csc(result)
            result = sparse.csc_matrix(result)
            expected = sparse.csc_matrix(
                left.to_scipy_sparse() @ right.to_scipy_sparse()
            )
            np.testing.assert_allclose(
                result.toarray(), expected.toarray(), rtol=0.0, atol=1e-12
            )

        for boundary_operator in (robin, mixed):
            result = sparse.csc_matrix(laplacian + boundary_operator)
            assert sparse.isspmatrix_csc(result)
            expected = sparse.csc_matrix(
                laplacian.to_scipy_sparse()
                + boundary_operator.to_scipy_sparse()
            )
            np.testing.assert_allclose(
                result.toarray(), expected.toarray(), rtol=0.0, atol=1e-12
            )

        for operator in (
            gradient,
            divergence,
            laplacian,
            interpolation,
            c_to_f,
            c_to_n,
            f_to_c,
            n_to_c,
        ):
            vector = np.linspace(0.0, 1.0, operator.shape()[1])
            np.testing.assert_allclose(
                operator * vector,
                operator.to_scipy_sparse() @ vector,
                rtol=0.0,
                atol=1e-12,
            )
            assert isinstance(operator * vector, np.ndarray)

        for operator in (
            interpolation, laplacian, robin, c_to_f, c_to_n, f_to_c, n_to_c
        ):
            np.testing.assert_allclose(
                sparse.csc_matrix(operator * 2.0).toarray(),
                (operator.to_scipy_sparse() * 2.0).toarray(),
                rtol=0.0,
                atol=1e-12,
            )
            assert sparse.isspmatrix_csc(sparse.csc_matrix(operator * 2.0))
        for operator in (interpolation, laplacian, robin):
            np.testing.assert_allclose(
                sparse.csc_matrix(2.0 * operator).toarray(),
                (operator.to_scipy_sparse() * 2.0).toarray(),
                rtol=0.0,
                atol=1e-12,
            )
    finally:
        pymole.use_backend(previous_backend)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_factory_operator_algebra_matches_sparse_reference(backend):
    """Expose MOLE algebra consistently on backend-selected factory results."""
    previous_backend = pymole.get_backend()
    try:
        pymole.use_backend(backend)
        gradient = pymole.create_gradient(9, 0.125)
        divergence = pymole.create_divergence(9, 0.125)
        laplacian = pymole.create_laplacian(9, 0.125)
        c_to_f = pymole.create_interpol_c_to_f(9)
        f_to_c = pymole.create_interpol_f_to_c(9)
        robin = pymole.create_robin_bc(9, 0.125)
        mixed = pymole.create_mixed_bc(
            9,
            0.125,
            left="Dirichlet",
            coeffs_left=[1.0],
            right="Neumann",
            coeffs_right=[0.0],
        )

        for left, right in (
            (divergence, gradient),
            (c_to_f, divergence),
            (f_to_c, gradient),
            (divergence, c_to_f),
            (gradient, f_to_c),
        ):
            np.testing.assert_allclose(
                (left * right).toarray(),
                sparse.csc_matrix(left.matrix @ right.matrix).toarray(),
                rtol=0.0,
                atol=1e-12,
            )
        for boundary_operator in (robin, mixed):
            np.testing.assert_allclose(
                (laplacian + boundary_operator).toarray(),
                (laplacian.matrix + boundary_operator.matrix).toarray(),
                rtol=0.0,
                atol=1e-12,
            )
    finally:
        pymole.use_backend(previous_backend)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_mole_utils_match_scipy_and_numpy_references(backend):
    """Expose pinned MOLE sparse/grid utilities through either backend."""
    previous_backend = pymole.get_backend()
    try:
        pymole.use_backend(backend)
        matrix_a = sparse.csc_matrix([[1.0, 0.0], [2.0, 3.0]])
        matrix_b = sparse.csc_matrix([[0.0, 4.0], [5.0, 0.0]])
        np.testing.assert_allclose(
            pymole.Utils.spkron(matrix_a, matrix_b).toarray(),
            sparse.kron(matrix_a, matrix_b, format="csc").toarray(),
        )
        np.testing.assert_allclose(
            pymole.Utils.spkron(A=matrix_a, B=matrix_b).toarray(),
            sparse.kron(matrix_a, matrix_b, format="csc").toarray(),
        )
        np.testing.assert_allclose(
            pymole.Utils.spjoin_rows(matrix_a, matrix_b).toarray(),
            sparse.hstack((matrix_a, matrix_b), format="csc").toarray(),
        )
        np.testing.assert_allclose(
            pymole.Utils.spjoin_cols(matrix_a, matrix_b).toarray(),
            sparse.vstack((matrix_a, matrix_b), format="csc").toarray(),
        )
        assert sparse.isspmatrix_csc(pymole.Utils.spkron(matrix_a, matrix_b))
        assert sparse.isspmatrix_csc(
            pymole.Utils.spjoin_rows(matrix_a, matrix_b)
        )
        assert sparse.isspmatrix_csc(
            pymole.Utils.spjoin_cols(matrix_a, matrix_b)
        )

        x = np.array([1.0, 2.0, 3.0])
        y = np.array([-1.0, 0.5])
        x_grid, y_grid = pymole.Utils().meshgrid(x, y)
        expected_x, expected_y = np.meshgrid(x, y, indexing="xy")
        np.testing.assert_array_equal(x_grid, expected_x)
        np.testing.assert_array_equal(y_grid, expected_y)
        keyword_x_grid, keyword_y_grid = pymole.Utils().meshgrid(x=x, y=y)
        np.testing.assert_array_equal(keyword_x_grid, expected_x)
        np.testing.assert_array_equal(keyword_y_grid, expected_y)

        z = np.array([4.0, 5.0])
        x_grid, y_grid, z_grid = pymole.Utils().meshgrid(x, y, z)
        expected_x, expected_y, expected_z = np.meshgrid(
            x, y, z, indexing="ij"
        )
        np.testing.assert_array_equal(x_grid, expected_x)
        np.testing.assert_array_equal(y_grid, expected_y)
        np.testing.assert_array_equal(z_grid, expected_z)
        x_values = np.array([0.0, 1.0])
        y_values = np.array([1.0, 2.0])
        assert pymole.Utils.trapz(x_values, y_values) == 1.5
        assert pymole.Utils.trapz(x=x_values, y=y_values) == 1.5
        assert not hasattr(pymole.Utils, "spsolve_eigen")
    finally:
        pymole.use_backend(previous_backend)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_1d_scalar_rhs_helper_matches_mole_mutation_rules(backend):
    """Expose the same 1D scalar RHS helper and validation in both modules."""
    previous_backend = pymole.get_backend()
    try:
        pymole.use_backend(backend)
        helper = getattr(pure if backend == "python" else _native_backend(),
                         "apply_scalar_bc_rhs_1d")
        rhs = np.zeros(5)
        updated = helper(rhs, [2.0, 3.0], [0, 4])
        np.testing.assert_array_equal(updated, [2.0, 0.0, 0.0, 0.0, 3.0])
        np.testing.assert_array_equal(rhs, np.zeros(5))
        with pytest.raises(ValueError, match="one entry"):
            helper(rhs, [2.0], [0, 4])
        with pytest.raises(IndexError, match="outside rhs"):
            helper(rhs, [2.0], [5])
    finally:
        pymole.use_backend(previous_backend)
