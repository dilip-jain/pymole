# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0a2] - 2026-12-03

### Added
- Added MOLE operator algebra and sparse/grid utilities to both backends.
- Added interpolation operators and expanded backend parity coverage.

### Fixed
- Aligned operator application, constructor validation, boundary RHS behavior,
  and public exports across the Python and C++ backends.
- Pinned upstream MOLE source for reproducible parity comparisons.

### Limitations
- The upstream `Interpol(bool type, ...)` overloads are not exposed.
- `spsolve_eigen` is unavailable because this build does not enable Eigen.

## [0.1.0a1] - 2026-10-02

### Changed
- Improved C++ binding compatibility with the MinGW UCRT runtime.
- Added type declarations for the compiled operator module.
- Expanded native binding tests and aligned sparse matrix behavior across backends.
- Included pybind11 in isolated build requirements.

## [0.1.0-alpha] - 2025-09-06

### Added
- Initial release
- Pure Python implementation of mimetic operators
- C++ implementation bindings using pybind11
- Support for gradient, divergence, and Laplacian operators
- Periodic and non-periodic boundary conditions
