# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed
- `SplineLinear` computes its bases from one line of rows and one of columns, not from every weight position. The
  functions and the saved weights are the same; outputs can differ in the last few digits of a `float32`.
- With `basis="bspline"`, `forward` applies the three small factors in turn and never writes out the weight matrix.

## [1.0.1]

### Fixed
- Package metadata carried no project links; they now point at SuperInstance/tensor-spline.
- `numpy` and `scipy` are declared as dependencies (1.0.0 imported with a NumPy warning in a clean environment).

## [1.0.0] - 2025-05-20

### Added
- `SplineLinear` — nn.Linear replacement with Eisenstein lattice control points.
- `LowRankLinear` / `LowRankClassifier` — learned U@V factorization layers.
- `HierarchicalSplineLinear` / `HierarchicalSplineClassifier` — multi-scale coarse+fine interpolation.
- `inject_spline`, `inject_low_rank`, `inject_hierarchical_spline` — model surgery utilities.
- `compression_ratio` — compute compression stats for a model.
- `recommend_variant` — task-aware compression selection.
- JavaScript/TypeScript port (`npm/dist/index.js`).
- `py.typed` marker for PEP 561 type-checking support.
- `__all__` exports in `tensor_spline.__init__`.
- Input validation in `SplineLinear.__init__` (in_features, out_features, n_control_points).
- `SplineLinear.toString()` in JS port for human-readable representation.
- CHANGELOG.md and CONTRIBUTING.md.
