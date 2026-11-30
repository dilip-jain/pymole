#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>

#define ARMA_USE_OPENMP
#define ARMA_USE_SUPERLU
#include <armadillo>

#include <cmath>
#include <set>
#include <stdexcept>
#include <string>

#include <gradient.h>
#include <divergence.h>
#include <laplacian.h>
#include <interpol.h>
#include <robinbc.h>
#include <mixedbc.h>
#include <utils.h>
#include <addscalarbc.h>
#include <interpolCtoF.h>
#include <interpolCtoN.h>
#include <interpolFtoC.h>
#include <interpolNtoC.h>
#include <operators.h>

namespace py = pybind11;
using namespace arma;

void validate_order(int k) {
    if (k != 2 && k != 4 && k != 6 && k != 8) {
        throw std::invalid_argument("MOLE supports k in {2, 4, 6, 8}");
    }
}

void validate_stencil_inputs(
    int k,
    const std::vector<arma::u32>& dimensions,
    const std::vector<double>& spacings,
    bool strict_minimum,
    bool divergence = false,
    const std::vector<int>* dc = nullptr,
    const std::vector<int>* nc = nullptr
) {
    validate_order(k);
    if (dimensions.empty() || dimensions.size() > 3 ||
        dimensions.size() != spacings.size()) {
        throw std::invalid_argument("Grid dimensions and spacings must match in 1D, 2D, or 3D");
    }
    if ((dc == nullptr) != (nc == nullptr)) {
        throw std::invalid_argument("dc and nc must be supplied together");
    }
    if (dc != nullptr) {
        const std::size_t expected = 2 * dimensions.size();
        if (dc->size() != expected || nc->size() != expected) {
            throw std::invalid_argument("dc and nc must contain two coefficients per axis");
        }
    }
    for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        const arma::u32 size = dimensions[axis];
        const double spacing = spacings[axis];
        if (size == 0) {
            throw std::invalid_argument("Grid dimensions must be positive");
        }
        if (!std::isfinite(spacing) || spacing <= 0.0) {
            throw std::invalid_argument("Grid spacings must be positive and finite");
        }
        bool require_strict_minimum = strict_minimum;
        if (divergence && dc != nullptr) {
            const std::size_t first = 2 * axis;
            const bool periodic = (*dc)[first] == 0 && (*dc)[first + 1] == 0 &&
                (*nc)[first] == 0 && (*nc)[first + 1] == 0;
            require_strict_minimum = !periodic;
        }
        const arma::u32 minimum = static_cast<arma::u32>(2 * k);
        if ((require_strict_minimum && size <= minimum) ||
            (!require_strict_minimum && size < minimum)) {
            throw std::invalid_argument(
                require_strict_minimum
                    ? "MOLE requires grid dimensions greater than 2*k"
                    : "MOLE requires grid dimensions at least 2*k"
            );
        }
    }
}

void validate_interpolation_inputs(
    const std::vector<arma::u32>& dimensions,
    const std::vector<double>& weights
) {
    if (dimensions.empty() || dimensions.size() > 3 ||
        dimensions.size() != weights.size()) {
        throw std::invalid_argument("Grid dimensions and interpolation weights must match in 1D, 2D, or 3D");
    }
    for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        if (dimensions[axis] < 4) {
            throw std::invalid_argument("MOLE interpolation requires grid dimensions of at least 4");
        }
        if (!std::isfinite(weights[axis]) ||
            weights[axis] < 0.0 || weights[axis] > 1.0) {
            throw std::invalid_argument("Interpolation weights must be in [0, 1]");
        }
    }
}

void validate_boundary_condition(
    const std::string& condition,
    const std::vector<double>& coefficients
) {
    if (condition != "Dirichlet" && condition != "Neumann" &&
        condition != "Robin") {
        throw std::invalid_argument("Unknown boundary condition type: " + condition);
    }
    const std::size_t required = condition == "Robin" ? 2 : 1;
    if (coefficients.size() < required) {
        throw std::invalid_argument(
            condition + " boundary requires " + std::to_string(required) + " coefficient(s)"
        );
    }
}

/**
 * Convert Armadillo sparse matrix to scipy-compatible format (CSC)
 * Returns a dictionary with 'data', 'indices', 'indptr', 'shape' keys
 */
template<typename T>
py::object sparse_to_scipy(const T& mat) {
    // Convert to scipy sparse format (CSC - Compressed Sparse Column)
    py::module_ scipy_sparse = py::module_::import("scipy.sparse");
    
    // Get CSC matrix data from Armadillo
    const sp_mat& sp = static_cast<const sp_mat&>(mat);
     sp.sync();
    
    // Extract data, indices, and indptr
    py::array_t<double> data(sp.n_nonzero);
    py::array_t<arma::uword> indices(sp.n_nonzero);
    py::array_t<arma::uword> indptr(sp.n_cols + 1);
    
    auto data_ptr = static_cast<double*>(data.request().ptr);
    auto indices_ptr = static_cast<arma::uword*>(indices.request().ptr);
    auto indptr_ptr = static_cast<arma::uword*>(indptr.request().ptr);
    
    // Copy data from Armadillo sparse matrix
    std::copy(sp.values, sp.values + sp.n_nonzero, data_ptr);
    std::copy(sp.row_indices, sp.row_indices + sp.n_nonzero, indices_ptr);
    std::copy(sp.col_ptrs, sp.col_ptrs + sp.n_cols + 1, indptr_ptr);
    
    // Create scipy.sparse.csc_matrix
    auto csc_matrix_type = scipy_sparse.attr("csc_matrix");
    auto result = csc_matrix_type(
        py::make_tuple(data, indices, indptr),
        py::make_tuple((int)sp.n_rows, (int)sp.n_cols)
    );
    
    return result;
}

arma::vec to_arma_vector(const std::vector<double>& values) {
     arma::vec result(values.size());
     for (std::size_t index = 0; index < values.size(); ++index) {
          result(index) = values[index];
     }
     return result;
}

std::vector<double> to_std_vector(
     const py::array_t<double, py::array::forcecast>& values) {
     if (values.ndim() != 1) {
          throw py::value_error("MOLE utility inputs must be one-dimensional vectors");
     }
     const auto input = values.unchecked<1>();
     std::vector<double> result(static_cast<std::size_t>(input.shape(0)));
     for (py::ssize_t index = 0; index < input.shape(0); ++index) {
          result[static_cast<std::size_t>(index)] = input(index);
     }
     return result;
}

py::array_t<double> to_numpy_array(const arma::mat& values) {
     py::array_t<double> result({
          static_cast<py::ssize_t>(values.n_rows),
          static_cast<py::ssize_t>(values.n_cols)
     });
     auto output = result.mutable_unchecked<2>();
     for (arma::uword row = 0; row < values.n_rows; ++row) {
          for (arma::uword column = 0; column < values.n_cols; ++column) {
               output(static_cast<py::ssize_t>(row),
                      static_cast<py::ssize_t>(column)) = values(row, column);
          }
     }
     return result;
}

py::array_t<double> to_numpy_array(const arma::cube& values) {
     py::array_t<double> result({
          static_cast<py::ssize_t>(values.n_rows),
          static_cast<py::ssize_t>(values.n_cols),
          static_cast<py::ssize_t>(values.n_slices)
     });
     auto output = result.mutable_unchecked<3>();
     for (arma::uword slice = 0; slice < values.n_slices; ++slice) {
          for (arma::uword column = 0; column < values.n_cols; ++column) {
               for (arma::uword row = 0; row < values.n_rows; ++row) {
                    output(static_cast<py::ssize_t>(row),
                           static_cast<py::ssize_t>(column),
                           static_cast<py::ssize_t>(slice)) =
                         values(row, column, slice);
               }
          }
     }
     return result;
}

arma::sp_mat scipy_to_arma_sparse(py::object matrix);

arma::sp_mat to_arma_sparse(py::object value) {
     const py::object scipy_sparse = py::module_::import("scipy.sparse");
     if (!scipy_sparse.attr("issparse")(value).cast<bool>()) {
          throw py::type_error("MOLE sparse utility inputs must be SciPy sparse matrices");
     }
     return scipy_to_arma_sparse(value);
}

arma::ivec to_arma_ivec(const std::vector<int>& values) {
     arma::ivec result(values.size());
     for (std::size_t index = 0; index < values.size(); ++index) {
          result(index) = values[index];
     }
     return result;
}

arma::uvec to_arma_indices(const std::vector<arma::uword>& values) {
     arma::uvec result(values.size());
     for (std::size_t index = 0; index < values.size(); ++index) {
          result(index) = values[index];
     }
     return result;
}

arma::sp_mat scipy_to_arma_sparse(py::object matrix) {
     py::object scipy_sparse = py::module_::import("scipy.sparse");
     py::object coo = scipy_sparse.attr("coo_matrix")(matrix);
     coo.attr("sum_duplicates")();
     py::tuple shape = coo.attr("shape").cast<py::tuple>();
     const arma::uword row_count = shape[0].cast<arma::uword>();
     const arma::uword column_count = shape[1].cast<arma::uword>();
     auto rows = coo.attr("row").cast<
          py::array_t<arma::uword, py::array::forcecast>>();
     auto columns = coo.attr("col").cast<
          py::array_t<arma::uword, py::array::forcecast>>();
     auto data = coo.attr("data").cast<
          py::array_t<double, py::array::forcecast>>();
     const auto row_values = rows.unchecked<1>();
     const auto column_values = columns.unchecked<1>();
     const auto data_values = data.unchecked<1>();
     arma::umat locations(2, data_values.shape(0));
     arma::vec values(data_values.shape(0));
     for (py::ssize_t index = 0; index < data_values.shape(0); ++index) {
          locations(0, index) = row_values(index);
          locations(1, index) = column_values(index);
          values(index) = data_values(index);
     }
     return arma::sp_mat(locations, values, row_count, column_count, true, true);
}

py::tuple create_scalar_bc_lhs_native(
     arma::u16 k,
     const std::vector<arma::u32>& dimensions,
     const std::vector<double>& spacings,
     const std::vector<double>& dc_values,
     const std::vector<double>& nc_values) {
     if (dimensions.empty() || dimensions.size() > 3 ||
          spacings.size() != dimensions.size() || dc_values.size() != 2 * dimensions.size() ||
          nc_values.size() != 2 * dimensions.size()) {
          throw py::value_error("Grid and boundary data must match for 1D, 2D, or 3D");
     }
     const arma::vec dc = to_arma_vector(dc_values);
     const arma::vec nc = to_arma_vector(nc_values);
     std::vector<arma::sp_mat> side_matrices;
     if (dimensions.size() == 1) {
          arma::sp_mat left, right;
          AddScalarBC::addScalarBClhs(
               k, dimensions[0], spacings[0], dc, nc, left, right);
          side_matrices = {left, right};
     } else if (dimensions.size() == 2) {
          arma::sp_mat left, right, bottom, top;
          AddScalarBC::addScalarBClhs(
               k, dimensions[0], spacings[0], dimensions[1], spacings[1],
               dc, nc, left, right, bottom, top);
          side_matrices = {left, right, bottom, top};
     } else {
          arma::sp_mat left, right, bottom, top, front, back;
          AddScalarBC::addScalarBClhs(
               k, dimensions[0], spacings[0], dimensions[1], spacings[1],
               dimensions[2], spacings[2], dc, nc,
               left, right, bottom, top, front, back);
          side_matrices = {left, right, bottom, top, front, back};
     }

     py::tuple result(side_matrices.size());
     for (std::size_t side = 0; side < side_matrices.size(); ++side) {
          result[side] = sparse_to_scipy<arma::sp_mat>(side_matrices[side]);
     }
     return result;
}

py::array_t<double> apply_scalar_bc_rhs_native(
     py::array rhs_object,
     const std::vector<double>& dc_values,
     const std::vector<double>& nc_values,
     const std::vector<std::vector<double>>& boundary_values,
     const std::vector<std::vector<arma::uword>>& side_rows) {
     if (dc_values.size() != nc_values.size() ||
          dc_values.size() != boundary_values.size() ||
          dc_values.size() != side_rows.size() ||
          (dc_values.size() != 2 && dc_values.size() != 4 && dc_values.size() != 6)) {
          throw py::value_error("Boundary data must contain two entries per grid axis");
     }
     py::array_t<double, py::array::c_style | py::array::forcecast> rhs_array(rhs_object);
     if (rhs_array.ndim() != 1) {
          throw py::value_error("rhs must be one-dimensional");
     }
     arma::vec rhs(rhs_array.shape(0));
     auto rhs_values = rhs_array.unchecked<1>();
     for (arma::uword index = 0; index < rhs.n_elem; ++index) {
          rhs(index) = rhs_values(index);
     }

     const std::size_t axis_count = dc_values.size() / 2;
     if (axis_count == 1) {
          if (boundary_values[0].size() != 1 || boundary_values[1].size() != 1) {
               throw py::value_error("1D boundary values must contain left and right scalars");
          }
          for (std::size_t side = 0; side < 2; ++side) {
               const arma::vec values = to_arma_vector({boundary_values[side][0]});
               AddScalarBC::addScalarBCrhs(
                    rhs, values, to_arma_indices(side_rows[side]));
          }
     } else {
          const arma::vec dc = to_arma_vector(dc_values);
          const arma::vec nc = to_arma_vector(nc_values);
          std::vector<arma::vec> values;
          for (const auto& side : boundary_values) {
               values.push_back(to_arma_vector(side));
          }
          if (axis_count == 2) {
               AddScalarBC::addScalarBCrhs(
                    rhs, dc, nc, values,
                    to_arma_indices(side_rows[0]), to_arma_indices(side_rows[1]),
                    to_arma_indices(side_rows[2]), to_arma_indices(side_rows[3]));
          } else {
               AddScalarBC::addScalarBCrhs(
                    rhs, dc, nc, values,
                    to_arma_indices(side_rows[0]), to_arma_indices(side_rows[1]),
                    to_arma_indices(side_rows[2]), to_arma_indices(side_rows[3]),
                    to_arma_indices(side_rows[4]), to_arma_indices(side_rows[5]));
          }
     }

     py::array_t<double> result(rhs.n_elem);
     std::copy(rhs.begin(), rhs.end(), result.mutable_data());
     return result;
}

py::array_t<double> apply_scalar_bc_rhs_1d_native(
     py::array rhs_object,
     const std::vector<double>& boundary_values,
     const std::vector<arma::uword>& indices) {
     py::array_t<double, py::array::c_style | py::array::forcecast> rhs_array(rhs_object);
     if (rhs_array.ndim() != 1) {
          throw py::value_error("rhs must be one-dimensional");
     }
     if (boundary_values.size() < indices.size()) {
          throw py::value_error("values must contain one entry for each index");
     }
     for (arma::uword index : indices) {
          if (index >= static_cast<arma::uword>(rhs_array.shape(0))) {
               throw py::index_error("indices contains an index outside rhs");
          }
     }
     arma::vec rhs(rhs_array.shape(0));
     auto rhs_values = rhs_array.unchecked<1>();
     for (arma::uword index = 0; index < rhs.n_elem; ++index) {
          rhs(index) = rhs_values(index);
     }
     AddScalarBC::addScalarBCrhs(
          rhs, to_arma_vector(boundary_values), to_arma_indices(indices));
     py::array_t<double> result(rhs.n_elem);
     std::copy(rhs.begin(), rhs.end(), result.mutable_data());
     return result;
}

py::tuple add_scalar_bc_native(
     py::object matrix_object,
     py::array rhs_object,
     arma::u16 k,
     const std::vector<arma::u32>& dimensions,
     const std::vector<double>& spacings,
     const std::vector<double>& dc_values,
     const std::vector<double>& nc_values,
     const std::vector<std::vector<double>>& boundary_values) {
     if (dimensions.empty() || dimensions.size() > 3 ||
          spacings.size() != dimensions.size()) {
          throw py::value_error("Grid dimensions and spacings must match for 1D, 2D, or 3D");
     }
     const std::size_t axis_count = dimensions.size();
     if (dc_values.size() != 2 * axis_count || nc_values.size() != 2 * axis_count ||
          boundary_values.size() != 2 * axis_count) {
          throw py::value_error("Boundary coefficients and values must match the grid dimensions");
     }

     std::vector<bool> active_axes(axis_count, false);
     arma::uword expected_size = 1;
     for (std::size_t axis = 0; axis < axis_count; ++axis) {
          active_axes[axis] = dc_values[2 * axis] != 0.0 || dc_values[2 * axis + 1] != 0.0 ||
                                   nc_values[2 * axis] != 0.0 || nc_values[2 * axis + 1] != 0.0;
          expected_size *= dimensions[axis] + (active_axes[axis] ? 2 : 0);
     }

     arma::sp_mat system_matrix = scipy_to_arma_sparse(matrix_object);
     py::array_t<double, py::array::c_style | py::array::forcecast> rhs_array(rhs_object);
     if (rhs_array.ndim() != 1 || rhs_array.shape(0) != static_cast<py::ssize_t>(expected_size) ||
          system_matrix.n_rows != expected_size || system_matrix.n_cols != expected_size) {
          throw py::value_error("Matrix and RHS shapes do not match the selected grid and BCs");
     }
     arma::vec rhs(expected_size);
     auto rhs_values = rhs_array.unchecked<1>();
     for (arma::uword index = 0; index < expected_size; ++index) {
          rhs(index) = rhs_values(index);
     }

     arma::vec dc = to_arma_vector(dc_values);
     arma::vec nc = to_arma_vector(nc_values);
     if (axis_count == 1) {
          if (boundary_values[0].size() != 1 || boundary_values[1].size() != 1) {
               throw py::value_error("1D boundary values must contain left and right scalars");
          }
          AddScalarBC::BC1D bc;
          bc.dc = dc;
          bc.nc = nc;
          bc.v = to_arma_vector({boundary_values[0][0], boundary_values[1][0]});
          AddScalarBC::addScalarBC(system_matrix, rhs, k, dimensions[0], spacings[0], bc);
     } else if (axis_count == 2) {
          AddScalarBC::BC2D bc;
          bc.dc = dc;
          bc.nc = nc;
          for (std::size_t side = 0; side < boundary_values.size(); ++side) {
               bc.v[side] = to_arma_vector(boundary_values[side]);
          }
          AddScalarBC::addScalarBC(
               system_matrix, rhs, k, dimensions[0], spacings[0],
               dimensions[1], spacings[1], bc);
     } else {
          AddScalarBC::BC3D bc;
          bc.dc = dc;
          bc.nc = nc;
          for (std::size_t side = 0; side < boundary_values.size(); ++side) {
               bc.v[side] = to_arma_vector(boundary_values[side]);
          }
          AddScalarBC::addScalarBC(
               system_matrix, rhs, k, dimensions[0], spacings[0],
               dimensions[1], spacings[1], dimensions[2], spacings[2], bc);
     }

     py::array_t<double> result_rhs(expected_size);
     std::copy(rhs.begin(), rhs.end(), result_rhs.mutable_data());
     return py::make_tuple(sparse_to_scipy<arma::sp_mat>(system_matrix), result_rhs);
}

/**
 * Apply operator to a numpy array (dense vector)
 */
template<typename T>
py::array_t<double> apply_operator(
    const T& op,
    py::array_t<double, py::array::c_style | py::array::forcecast> values) {
    if (values.ndim() != 1 && values.ndim() != 2) {
        throw py::value_error("Operator input must be a vector or matrix");
    }

    const sp_mat& matrix = static_cast<const sp_mat&>(op);
    if (static_cast<arma::uword>(values.shape(0)) != matrix.n_cols) {
        throw py::value_error("Input rows must match the operator column count");
    }

    if (values.ndim() == 1) {
        arma::vec vector(matrix.n_cols);
        std::copy(
            values.data(), values.data() + values.shape(0), vector.begin());
        const arma::vec result = matrix * vector;
        py::array_t<double> output(result.n_elem);
        std::copy(result.begin(), result.end(), output.mutable_data());
        return output;
    }

    const py::ssize_t column_count = values.shape(1);
    py::array_t<double> output({
        static_cast<py::ssize_t>(matrix.n_rows), column_count
    });
    const auto input = values.unchecked<2>();
    auto result_array = output.mutable_unchecked<2>();
    for (py::ssize_t column = 0; column < column_count; ++column) {
        arma::vec vector(matrix.n_cols);
        for (arma::uword row = 0; row < matrix.n_cols; ++row) {
            vector(row) = input(static_cast<py::ssize_t>(row), column);
        }
        const arma::vec result = matrix * vector;
        for (arma::uword row = 0; row < matrix.n_rows; ++row) {
            result_array(static_cast<py::ssize_t>(row), column) = result(row);
        }
    }
    return output;
}

template<typename T>
void bind_operator_algebra(py::class_<T>& type, const char* operator_name) {
     type.def("__mul__", [operator_name](
          const T& matrix, py::object other) -> py::object {
          const std::string left_name(operator_name);

          if (py::isinstance<py::array>(other)) {
               const py::array input = py::reinterpret_borrow<py::array>(other);
               if (input.ndim() != 1) {
                    throw py::value_error(
                         "MOLE operator multiplication requires a vector");
               }
               const py::array_t<double> vector =
                    py::array_t<double>::ensure(input);
               if (!vector) {
                    throw py::type_error("Vector values must be numeric");
               }
               const std::set<std::string> vector_operators = {
                    "Divergence", "Gradient", "Laplacian", "Interpol",
                    "InterpolCtoF", "InterpolCtoN", "InterpolFtoC",
                    "InterpolNtoC"
               };
               if (vector_operators.count(left_name) == 0) {
                    return py::reinterpret_borrow<py::object>(Py_NotImplemented);
               }
               return apply_operator<T>(matrix, vector);
          }

          if (PyNumber_Check(other.ptr())) {
               const std::set<std::string> right_scalar_operators = {
                    "Interpol", "Laplacian", "RobinBC", "InterpolCtoF",
                    "InterpolCtoN", "InterpolFtoC", "InterpolNtoC"
               };
               if (right_scalar_operators.count(left_name) != 0) {
                    const double scalar = py::cast<double>(other);
                    const py::object self =
                         py::cast(&matrix, py::return_value_policy::reference);
                    if (left_name == "Interpol") {
                         const arma::sp_mat result =
                              py::cast<const Interpol&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    if (left_name == "Laplacian") {
                         const arma::sp_mat result =
                              py::cast<const Laplacian&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    if (left_name == "RobinBC") {
                         const arma::sp_mat result =
                              py::cast<const RobinBC&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    if (left_name == "InterpolCtoF") {
                         const arma::sp_mat result =
                              py::cast<const InterpolCtoF&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    if (left_name == "InterpolCtoN") {
                         const arma::sp_mat result =
                              py::cast<const InterpolCtoN&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    if (left_name == "InterpolFtoC") {
                         const arma::sp_mat result =
                              py::cast<const InterpolFtoC&>(self) * scalar;
                         return sparse_to_scipy<arma::sp_mat>(result);
                    }
                    const arma::sp_mat result =
                         py::cast<const InterpolNtoC&>(self) * scalar;
                    return sparse_to_scipy<arma::sp_mat>(result);
               }
          }

          const py::object self =
               py::cast(&matrix, py::return_value_policy::reference);
          if (left_name == "Divergence" && py::isinstance<Gradient>(other)) {
               const arma::sp_mat result =
                    py::cast<const Divergence&>(self) *
                    py::cast<const Gradient&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          if (left_name == "InterpolCtoF" &&
              py::isinstance<Divergence>(other)) {
               const arma::sp_mat result =
                    py::cast<const InterpolCtoF&>(self) *
                    py::cast<const Divergence&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          if (left_name == "InterpolFtoC" && py::isinstance<Gradient>(other)) {
               const arma::sp_mat result =
                    py::cast<const InterpolFtoC&>(self) *
                    py::cast<const Gradient&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          if (left_name == "Divergence" &&
              py::isinstance<InterpolCtoF>(other)) {
               const arma::sp_mat result =
                    py::cast<const Divergence&>(self) *
                    py::cast<const InterpolCtoF&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          if (left_name == "Gradient" &&
              py::isinstance<InterpolFtoC>(other)) {
               const arma::sp_mat result =
                    py::cast<const Gradient&>(self) *
                    py::cast<const InterpolFtoC&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          return py::reinterpret_borrow<py::object>(Py_NotImplemented);
     })
     .def("__rmul__", [operator_name](
          const T& matrix, py::object other) -> py::object {
          if (!PyNumber_Check(other.ptr())) {
               return py::reinterpret_borrow<py::object>(Py_NotImplemented);
          }
          const std::string name(operator_name);
          const std::set<std::string> left_scalar_operators = {
               "Interpol", "Laplacian", "RobinBC"
          };
          if (left_scalar_operators.count(name) == 0) {
               return py::reinterpret_borrow<py::object>(Py_NotImplemented);
          }
          const double scalar = py::cast<double>(other);
          const py::object self =
               py::cast(&matrix, py::return_value_policy::reference);
          if (name == "Interpol") {
               const arma::sp_mat result =
                    scalar * py::cast<const Interpol&>(self);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          if (name == "Laplacian") {
               const arma::sp_mat result =
                    scalar * py::cast<const Laplacian&>(self);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          const arma::sp_mat result =
               scalar * py::cast<const RobinBC&>(self);
          return sparse_to_scipy<arma::sp_mat>(result);
     })
     .def("__add__", [operator_name](
          const T& matrix, py::object other) -> py::object {
          const std::string left_name(operator_name);
          if (left_name != "Laplacian" ||
              (!py::isinstance<RobinBC>(other) &&
               !py::isinstance<MixedBC>(other))) {
               return py::reinterpret_borrow<py::object>(Py_NotImplemented);
          }
          const py::object self =
               py::cast(&matrix, py::return_value_policy::reference);
          if (py::isinstance<RobinBC>(other)) {
               const arma::sp_mat result =
                    py::cast<const Laplacian&>(self) +
                    py::cast<const RobinBC&>(other);
               return sparse_to_scipy<arma::sp_mat>(result);
          }
          const arma::sp_mat result =
               py::cast<const Laplacian&>(self) +
               py::cast<const MixedBC&>(other);
          return sparse_to_scipy<arma::sp_mat>(result);
     });
}

template<typename T>
void bind_sparse_matrix_methods(py::class_<T>& type, const char* name) {
     type.def("to_scipy_sparse", &sparse_to_scipy<T>)
         .def("apply", &apply_operator<T>, py::arg("v"))
         .def("__matmul__", &apply_operator<T>)
         .def("shape", [](const T& matrix) {
              const sp_mat& sparse_matrix = static_cast<const sp_mat&>(matrix);
              return py::make_tuple(
                   static_cast<int>(sparse_matrix.n_rows),
                   static_cast<int>(sparse_matrix.n_cols));
         })
         .def("nnz", [](const T& matrix) {
              return static_cast<int>(
                   static_cast<const sp_mat&>(matrix).n_nonzero);
         });
     bind_operator_algebra(type, name);
}

template<typename T>
void bind_directional_interpolator(py::module_& module, const char* name) {
      py::class_<T> type(module, name);
      type.def(py::init([](int k, arma::u32 m,
                                const std::vector<int>& dc, const std::vector<int>& nc) {
                 validate_stencil_inputs(k, {m}, {1.0}, true, false, &dc, &nc);
                 return T(static_cast<arma::u16>(k), m, to_arma_ivec(dc), to_arma_ivec(nc));
            }), py::arg("k"), py::arg("m"), py::arg("dc"), py::arg("nc"))
           .def(py::init([](int k, arma::u32 m, arma::u32 n,
                                const std::vector<int>& dc, const std::vector<int>& nc) {
                 validate_stencil_inputs(k, {m, n}, {1.0, 1.0}, true, false, &dc, &nc);
                 return T(static_cast<arma::u16>(k), m, n, to_arma_ivec(dc), to_arma_ivec(nc));
            }), py::arg("k"), py::arg("m"), py::arg("n"),
                py::arg("dc"), py::arg("nc"))
           .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                                const std::vector<int>& dc, const std::vector<int>& nc) {
                 validate_stencil_inputs(k, {m, n, o}, {1.0, 1.0, 1.0}, true, false, &dc, &nc);
                 return T(static_cast<arma::u16>(k), m, n, o, to_arma_ivec(dc), to_arma_ivec(nc));
            }), py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"),
                py::arg("dc"), py::arg("nc"));
      bind_sparse_matrix_methods(type, name);
}

PYBIND11_MODULE(_operators, m) {
    m.doc() = "PyMOLE C++ backend - Mimetic operators library";

     m.def("add_scalar_bc", &add_scalar_bc_native,
            py::arg("matrix"), py::arg("rhs"), py::arg("k"),
            py::arg("dimensions"), py::arg("spacings"), py::arg("dc"),
            py::arg("nc"), py::arg("boundary_values"),
            "Apply MOLE scalar boundary conditions to a sparse system.");
         m.def("create_scalar_bc_lhs", &create_scalar_bc_lhs_native,
              py::arg("k"), py::arg("dimensions"), py::arg("spacings"),
              py::arg("dc"), py::arg("nc"),
              "Build MOLE scalar boundary-condition matrices for each side.");
         m.def("apply_scalar_bc_rhs", &apply_scalar_bc_rhs_native,
              py::arg("rhs"), py::arg("dc"), py::arg("nc"),
              py::arg("boundary_values"), py::arg("side_rows"),
              "Apply MOLE scalar boundary values to indexed RHS entries.");
         m.def("apply_scalar_bc_rhs_1d", &apply_scalar_bc_rhs_1d_native,
              py::arg("rhs"), py::arg("boundary_values"), py::arg("indices"),
              "Apply the MOLE 1D scalar boundary RHS overload.");
    
    // ==================== Gradient Operator ====================
     py::class_<Gradient> gradient_type(m, "Gradient");
     gradient_type
        .def(py::init([](int k, arma::u32 m, double dx) {
            validate_stencil_inputs(k, {m}, {dx}, false);
            return Gradient(static_cast<arma::u16>(k), m, dx);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"),
             "1D Gradient operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points\n"
             "  dx: Grid spacing")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, double dx, double dy) {
            validate_stencil_inputs(k, {m, n}, {dx, dy}, false);
            return Gradient(static_cast<arma::u16>(k), m, n, dx, dy);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("dx"), py::arg("dy"),
             "2D Gradient operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                         double dx, double dy, double dz) {
            validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, false);
            return Gradient(static_cast<arma::u16>(k), m, n, o, dx, dy, dz);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"), 
             py::arg("dx"), py::arg("dy"), py::arg("dz"),
             "3D Gradient operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  dz: Grid spacing in z-direction")
        .def(py::init([](int k, arma::u32 m, double dx,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m}, {dx}, false, false, &dc, &nc);
             return Gradient(static_cast<arma::u16>(k), m, dx,
                             to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("dc"), py::arg("nc"))
        .def(py::init([](int k, arma::u32 m, arma::u32 n, double dx, double dy,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m, n}, {dx, dy}, false, false, &dc, &nc);
             return Gradient(static_cast<arma::u16>(k), m, n, dx, dy,
                             to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("n"), py::arg("dx"),
             py::arg("dy"), py::arg("dc"), py::arg("nc"))
        .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                         double dx, double dy, double dz,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, false, false, &dc, &nc);
             return Gradient(static_cast<arma::u16>(k), m, n, o, dx, dy, dz,
                             to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"),
             py::arg("dx"), py::arg("dy"), py::arg("dz"), py::arg("dc"), py::arg("nc"))
        
        .def("to_scipy_sparse", &sparse_to_scipy<Gradient>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<Gradient>,
             py::arg("v"),
             "Apply gradient operator to a vector: result = G @ v")
        
        .def("__matmul__", &apply_operator<Gradient>,
             "Operator overloading: G @ v")
        
        .def("shape", [](const Gradient& g) {
            const sp_mat& sp = static_cast<const sp_mat&>(g);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix (rows, cols)")
        
        .def("nnz", [](const Gradient& g) {
            const sp_mat& sp = static_cast<const sp_mat&>(g);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements")
     .def("getP", [](Gradient& g) {
             const arma::vec weights = g.getP();
             return std::vector<double>(weights.begin(), weights.end());
        });
     bind_operator_algebra(gradient_type, "Gradient");
    
    // ==================== Divergence Operator ====================
     py::class_<Divergence> divergence_type(m, "Divergence");
     divergence_type
        .def(py::init([](int k, arma::u32 m, double dx) {
            validate_stencil_inputs(k, {m}, {dx}, true, true);
            return Divergence(static_cast<arma::u16>(k), m, dx);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"),
             "1D Divergence operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points\n"
             "  dx: Grid spacing")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, double dx, double dy) {
            validate_stencil_inputs(k, {m, n}, {dx, dy}, true, true);
            return Divergence(static_cast<arma::u16>(k), m, n, dx, dy);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("dx"), py::arg("dy"),
             "2D Divergence operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                         double dx, double dy, double dz) {
            validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, true, true);
            return Divergence(static_cast<arma::u16>(k), m, n, o, dx, dy, dz);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"), 
             py::arg("dx"), py::arg("dy"), py::arg("dz"),
             "3D Divergence operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  dz: Grid spacing in z-direction")
        .def(py::init([](int k, arma::u32 m, double dx,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m}, {dx}, true, true, &dc, &nc);
             return Divergence(static_cast<arma::u16>(k), m, dx,
                               to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("dc"), py::arg("nc"))
        .def(py::init([](int k, arma::u32 m, arma::u32 n, double dx, double dy,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m, n}, {dx, dy}, true, true, &dc, &nc);
             return Divergence(static_cast<arma::u16>(k), m, n, dx, dy,
                               to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("n"), py::arg("dx"),
             py::arg("dy"), py::arg("dc"), py::arg("nc"))
        .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                         double dx, double dy, double dz,
                         const std::vector<int>& dc, const std::vector<int>& nc) {
             validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, true, true, &dc, &nc);
             return Divergence(static_cast<arma::u16>(k), m, n, o, dx, dy, dz,
                               to_arma_ivec(dc), to_arma_ivec(nc));
        }), py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"),
             py::arg("dx"), py::arg("dy"), py::arg("dz"), py::arg("dc"), py::arg("nc"))
        
        .def("to_scipy_sparse", &sparse_to_scipy<Divergence>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<Divergence>,
             py::arg("v"),
             "Apply divergence operator to a vector: result = D @ v")
        
        .def("__matmul__", &apply_operator<Divergence>,
             "Operator overloading: D @ v")
        
        .def("shape", [](const Divergence& d) {
            const sp_mat& sp = static_cast<const sp_mat&>(d);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix (rows, cols)")
        
        .def("nnz", [](const Divergence& d) {
            const sp_mat& sp = static_cast<const sp_mat&>(d);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements")
     .def("getQ", [](Divergence& d) {
             const arma::vec weights = d.getQ();
             return std::vector<double>(weights.begin(), weights.end());
        });
     bind_operator_algebra(divergence_type, "Divergence");
    
    // ==================== Laplacian Operator ====================
     py::class_<Laplacian> laplacian_type(m, "Laplacian");
     laplacian_type
        .def(py::init([](int k, arma::u32 m, double dx) {
            validate_stencil_inputs(k, {m}, {dx}, true);
            return Laplacian(static_cast<arma::u16>(k), m, dx);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"),
             "1D Laplacian operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points\n"
             "  dx: Grid spacing")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, double dx, double dy) {
            validate_stencil_inputs(k, {m, n}, {dx, dy}, true);
            return Laplacian(static_cast<arma::u16>(k), m, n, dx, dy);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("dx"), py::arg("dy"),
             "2D Laplacian operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction")
        
        .def(py::init([](int k, arma::u32 m, arma::u32 n, arma::u32 o,
                         double dx, double dy, double dz) {
            validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, true);
            return Laplacian(static_cast<arma::u16>(k), m, n, o, dx, dy, dz);
        }),
             py::arg("k"), py::arg("m"), py::arg("n"), py::arg("o"), py::arg("dx"), py::arg("dy"), py::arg("dz"),
             "3D Laplacian operator constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  dz: Grid spacing in z-direction")
        
        .def("to_scipy_sparse", &sparse_to_scipy<Laplacian>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<Laplacian>,
             py::arg("v"),
             "Apply Laplacian operator to a vector: result = L @ v")
        
        .def("__matmul__", &apply_operator<Laplacian>,
             "Operator overloading: L @ v")
        
        .def("shape", [](const Laplacian& l) {
            const sp_mat& sp = static_cast<const sp_mat&>(l);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix (rows, cols)")
        
        .def("nnz", [](const Laplacian& l) {
            const sp_mat& sp = static_cast<const sp_mat&>(l);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements");
     bind_operator_algebra(laplacian_type, "Laplacian");
    
    // ==================== Interpolation Operator ====================
     py::class_<Interpol> interpol_type(m, "Interpol");
     interpol_type
        .def(py::init([](arma::u32 m, double c) {
            validate_interpolation_inputs({m}, {c});
            return Interpol(m, c);
        }),
             py::arg("m"), py::arg("c"),
             "1D Interpolation operator constructor\n"
             "Args:\n"
             "  m: Number of grid points\n"
             "  c: Weight for ends (0.0 <= c <= 1.0)")
        
        .def(py::init([](arma::u32 m, arma::u32 n, double c1, double c2) {
            validate_interpolation_inputs({m, n}, {c1, c2});
            return Interpol(m, n, c1, c2);
        }),
             py::arg("m"), py::arg("n"), py::arg("c1"), py::arg("c2"),
             "2D Interpolation operator constructor\n"
             "Args:\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  c1: Weight for ends in x-direction (0.0 <= c1 <= 1.0)\n"
             "  c2: Weight for ends in y-direction (0.0 <= c2 <= 1.0)")
        
        .def(py::init([](arma::u32 m, arma::u32 n, arma::u32 o,
                         double c1, double c2, double c3) {
            validate_interpolation_inputs({m, n, o}, {c1, c2, c3});
            return Interpol(m, n, o, c1, c2, c3);
        }),
             py::arg("m"), py::arg("n"), py::arg("o"), 
             py::arg("c1"), py::arg("c2"), py::arg("c3"),
             "3D Interpolation operator constructor\n"
             "Args:\n"
             "  m: Number of grid points in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  c1: Weight for ends in x-direction (0.0 <= c1 <= 1.0)\n"
             "  c2: Weight for ends in y-direction (0.0 <= c2 <= 1.0)\n"
             "  c3: Weight for ends in z-direction (0.0 <= c3 <= 1.0)")
        
        .def("to_scipy_sparse", &sparse_to_scipy<Interpol>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<Interpol>,
             py::arg("v"),
             "Apply interpolation operator to a vector")
        
        .def("__matmul__", &apply_operator<Interpol>,
             "Operator overloading: I @ v")
        
        .def("shape", [](const Interpol& i) {
            const sp_mat& sp = static_cast<const sp_mat&>(i);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix")
        
        .def("nnz", [](const Interpol& i) {
            const sp_mat& sp = static_cast<const sp_mat&>(i);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements");
     bind_operator_algebra(interpol_type, "Interpol");
    
    // ==================== RobinBC Boundary Condition ====================
     py::class_<RobinBC> robin_type(m, "RobinBC");
     robin_type
        .def(py::init([](int k, arma::u32 m, double dx, double a, double b) {
            validate_stencil_inputs(k, {m}, {dx}, false);
            return RobinBC(static_cast<arma::u16>(k), m, dx, a, b);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("a"), py::arg("b"),
             "1D Robin Boundary Condition constructor\n"
             "Boundary condition: a*u + b*du/dn = f\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points\n"
             "  dx: Grid spacing\n"
             "  a: Coefficient of Dirichlet component\n"
             "  b: Coefficient of Neumann component")
        
        .def(py::init([](int k, arma::u32 m, double dx, arma::u32 n,
                         double dy, double a, double b) {
            validate_stencil_inputs(k, {m, n}, {dx, dy}, false);
            return RobinBC(static_cast<arma::u16>(k), m, dx, n, dy, a, b);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("n"), 
             py::arg("dy"), py::arg("a"), py::arg("b"),
             "2D Robin Boundary Condition constructor\n"
             "Boundary condition: a*u + b*du/dn = f\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  a: Coefficient of Dirichlet component\n"
             "  b: Coefficient of Neumann component")
        
        .def(py::init([](int k, arma::u32 m, double dx, arma::u32 n, double dy,
                         arma::u32 o, double dz, double a, double b) {
            validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, false);
            return RobinBC(static_cast<arma::u16>(k), m, dx, n, dy, o, dz, a, b);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("n"), py::arg("dy"), 
             py::arg("o"), py::arg("dz"), py::arg("a"), py::arg("b"),
             "3D Robin Boundary Condition constructor\n"
             "Boundary condition: a*u + b*du/dn = f\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  dz: Grid spacing in z-direction\n"
             "  a: Coefficient of Dirichlet component\n"
             "  b: Coefficient of Neumann component")
        
        .def("to_scipy_sparse", &sparse_to_scipy<RobinBC>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<RobinBC>,
             py::arg("v"),
             "Apply Robin BC operator to a vector: result = R @ v")
        
        .def("__matmul__", &apply_operator<RobinBC>,
             "Operator overloading: R @ v")
        
        .def("shape", [](const RobinBC& r) {
            const sp_mat& sp = static_cast<const sp_mat&>(r);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix (rows, cols)")
        
        .def("nnz", [](const RobinBC& r) {
            const sp_mat& sp = static_cast<const sp_mat&>(r);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements");
     bind_operator_algebra(robin_type, "RobinBC");
    
    // ==================== MixedBC Boundary Condition ====================
     py::class_<MixedBC> mixed_type(m, "MixedBC");
     mixed_type
        .def(py::init([](int k, arma::u32 m, double dx,
                         const std::string& left, const std::vector<double>& coeffs_left,
                         const std::string& right, const std::vector<double>& coeffs_right) {
            validate_stencil_inputs(k, {m}, {dx}, false);
            validate_boundary_condition(left, coeffs_left);
            validate_boundary_condition(right, coeffs_right);
            return MixedBC(static_cast<arma::u16>(k), m, dx, left, coeffs_left,
                           right, coeffs_right);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), 
             py::arg("left"), py::arg("coeffs_left"),
             py::arg("right"), py::arg("coeffs_right"),
             "1D Mixed Boundary Condition constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points\n"
             "  dx: Grid spacing\n"
             "  left: BC type at left boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_left: Coefficients for left BC\n"
             "  right: BC type at right boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_right: Coefficients for right BC")
        
        .def(py::init([](int k, arma::u32 m, double dx, arma::u32 n, double dy,
                         const std::string& left, const std::vector<double>& coeffs_left,
                         const std::string& right, const std::vector<double>& coeffs_right,
                         const std::string& bottom, const std::vector<double>& coeffs_bottom,
                         const std::string& top, const std::vector<double>& coeffs_top) {
            validate_stencil_inputs(k, {m, n}, {dx, dy}, false);
            validate_boundary_condition(left, coeffs_left);
            validate_boundary_condition(right, coeffs_right);
            validate_boundary_condition(bottom, coeffs_bottom);
            validate_boundary_condition(top, coeffs_top);
            return MixedBC(static_cast<arma::u16>(k), m, dx, n, dy,
                           left, coeffs_left, right, coeffs_right,
                           bottom, coeffs_bottom, top, coeffs_top);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("n"), py::arg("dy"),
             py::arg("left"), py::arg("coeffs_left"),
             py::arg("right"), py::arg("coeffs_right"),
             py::arg("bottom"), py::arg("coeffs_bottom"),
             py::arg("top"), py::arg("coeffs_top"),
             "2D Mixed Boundary Condition constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  left: BC type at left boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_left: Coefficients for left BC\n"
             "  right: BC type at right boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_right: Coefficients for right BC\n"
             "  bottom: BC type at bottom boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_bottom: Coefficients for bottom BC\n"
             "  top: BC type at top boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_top: Coefficients for top BC")
        
        .def(py::init([](int k, arma::u32 m, double dx, arma::u32 n, double dy,
                         arma::u32 o, double dz,
                         const std::string& left, const std::vector<double>& coeffs_left,
                         const std::string& right, const std::vector<double>& coeffs_right,
                         const std::string& bottom, const std::vector<double>& coeffs_bottom,
                         const std::string& top, const std::vector<double>& coeffs_top,
                         const std::string& front, const std::vector<double>& coeffs_front,
                         const std::string& back, const std::vector<double>& coeffs_back) {
            validate_stencil_inputs(k, {m, n, o}, {dx, dy, dz}, false);
            validate_boundary_condition(left, coeffs_left);
            validate_boundary_condition(right, coeffs_right);
            validate_boundary_condition(bottom, coeffs_bottom);
            validate_boundary_condition(top, coeffs_top);
            validate_boundary_condition(front, coeffs_front);
            validate_boundary_condition(back, coeffs_back);
            return MixedBC(static_cast<arma::u16>(k), m, dx, n, dy, o, dz,
                           left, coeffs_left, right, coeffs_right,
                           bottom, coeffs_bottom, top, coeffs_top,
                           front, coeffs_front, back, coeffs_back);
        }),
             py::arg("k"), py::arg("m"), py::arg("dx"), py::arg("n"), py::arg("dy"),
             py::arg("o"), py::arg("dz"),
             py::arg("left"), py::arg("coeffs_left"),
             py::arg("right"), py::arg("coeffs_right"),
             py::arg("bottom"), py::arg("coeffs_bottom"),
             py::arg("top"), py::arg("coeffs_top"),
             py::arg("front"), py::arg("coeffs_front"),
             py::arg("back"), py::arg("coeffs_back"),
             "3D Mixed Boundary Condition constructor\n"
             "Args:\n"
             "  k: Order of accuracy\n"
             "  m: Number of grid points in x-direction\n"
             "  dx: Grid spacing in x-direction\n"
             "  n: Number of grid points in y-direction\n"
             "  dy: Grid spacing in y-direction\n"
             "  o: Number of grid points in z-direction\n"
             "  dz: Grid spacing in z-direction\n"
             "  left: BC type at left boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_left: Coefficients for left BC\n"
             "  right: BC type at right boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_right: Coefficients for right BC\n"
             "  bottom: BC type at bottom boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_bottom: Coefficients for bottom BC\n"
             "  top: BC type at top boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_top: Coefficients for top BC\n"
             "  front: BC type at front boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_front: Coefficients for front BC\n"
             "  back: BC type at back boundary ('Dirichlet', 'Neumann', 'Robin')\n"
             "  coeffs_back: Coefficients for back BC")
        
        .def("to_scipy_sparse", &sparse_to_scipy<MixedBC>,
             "Convert to scipy sparse matrix (CSC format)")
        
        .def("apply", &apply_operator<MixedBC>,
             py::arg("v"),
             "Apply Mixed BC operator to a vector: result = M @ v")
        
        .def("__matmul__", &apply_operator<MixedBC>,
             "Operator overloading: M @ v")
        
        .def("shape", [](const MixedBC& m) {
            const sp_mat& sp = static_cast<const sp_mat&>(m);
            return py::make_tuple((int)sp.n_rows, (int)sp.n_cols);
        }, "Return shape of operator matrix (rows, cols)")
        
        .def("nnz", [](const MixedBC& m) {
            const sp_mat& sp = static_cast<const sp_mat&>(m);
            return (int)sp.n_nonzero;
        }, "Return number of non-zero elements");
     bind_operator_algebra(mixed_type, "MixedBC");

     bind_directional_interpolator<InterpolCtoF>(m, "InterpolCtoF");
     bind_directional_interpolator<InterpolCtoN>(m, "InterpolCtoN");
     bind_directional_interpolator<InterpolFtoC>(m, "InterpolFtoC");
     bind_directional_interpolator<InterpolNtoC>(m, "InterpolNtoC");

     py::class_<Utils>(m, "Utils")
          .def(py::init<>())
          .def_static("spkron", [](py::object matrix_a, py::object matrix_b) {
               const arma::sp_mat left = to_arma_sparse(matrix_a);
               const arma::sp_mat right = to_arma_sparse(matrix_b);
               return sparse_to_scipy<arma::sp_mat>(
                    Utils::spkron(left, right));
          }, py::arg("A"), py::arg("B"))
          .def_static("spjoin_rows", [](py::object matrix_a, py::object matrix_b) {
               const arma::sp_mat left = to_arma_sparse(matrix_a);
               const arma::sp_mat right = to_arma_sparse(matrix_b);
               if (left.n_rows != right.n_rows) {
                    throw py::value_error(
                         "Matrices must have the same number of rows");
               }
               return sparse_to_scipy<arma::sp_mat>(
                    Utils::spjoin_rows(left, right));
          }, py::arg("A"), py::arg("B"))
          .def_static("spjoin_cols", [](py::object matrix_a, py::object matrix_b) {
               const arma::sp_mat top = to_arma_sparse(matrix_a);
               const arma::sp_mat bottom = to_arma_sparse(matrix_b);
               if (top.n_cols != bottom.n_cols) {
                    throw py::value_error(
                         "Matrices must have the same number of columns");
               }
               return sparse_to_scipy<arma::sp_mat>(
                    Utils::spjoin_cols(top, bottom));
          }, py::arg("A"), py::arg("B"))
          .def("meshgrid", [](Utils& utilities,
                               py::array_t<double, py::array::forcecast> x,
                               py::array_t<double, py::array::forcecast> y) {
               const std::vector<double> x_values = to_std_vector(x);
               const std::vector<double> y_values = to_std_vector(y);
               if (x_values.empty() || y_values.empty()) {
                    throw py::value_error(
                         "meshgrid coordinate vectors must be nonempty");
               }
               arma::mat x_grid;
               arma::mat y_grid;
               utilities.meshgrid(
                    to_arma_vector(x_values), to_arma_vector(y_values),
                    x_grid, y_grid);
               return py::make_tuple(
                    to_numpy_array(x_grid), to_numpy_array(y_grid));
          }, py::arg("x"), py::arg("y"))
          .def("meshgrid", [](Utils& utilities,
                               py::array_t<double, py::array::forcecast> x,
                               py::array_t<double, py::array::forcecast> y,
                               py::array_t<double, py::array::forcecast> z) {
               const std::vector<double> x_values = to_std_vector(x);
               const std::vector<double> y_values = to_std_vector(y);
               const std::vector<double> z_values = to_std_vector(z);
               if (x_values.empty() || y_values.empty() || z_values.empty()) {
                    throw py::value_error(
                         "meshgrid coordinate vectors must be nonempty");
               }
               arma::cube x_grid;
               arma::cube y_grid;
               arma::cube z_grid;
               utilities.meshgrid(
                    to_arma_vector(x_values), to_arma_vector(y_values),
                    to_arma_vector(z_values), x_grid, y_grid, z_grid);
               return py::make_tuple(
                    to_numpy_array(x_grid), to_numpy_array(y_grid),
                    to_numpy_array(z_grid));
          }, py::arg("x"), py::arg("y"), py::arg("z"))
          .def_static("trapz", [](
               py::array_t<double, py::array::forcecast> x,
               py::array_t<double, py::array::forcecast> y) {
               const std::vector<double> x_values = to_std_vector(x);
               const std::vector<double> y_values = to_std_vector(y);
               if (x_values.size() != y_values.size()) {
                    throw py::value_error(
                         "x and y must have the same number of values");
               }
               if (x_values.size() < 2) {
                    return 0.0;
               }
               return Utils::trapz(
                    to_arma_vector(x_values), to_arma_vector(y_values));
          }, py::arg("x"), py::arg("y"));
}
