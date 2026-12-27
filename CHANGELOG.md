# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Versioning follows the Python semantic versioning rules: the public API of v1.x
keeps working in v2.x, and the new features are additive.

## [2.0.2] — 2026-12-27

### Fixed

- `tensor_spline.__version__` was a string written by hand, so the published
  2.0.1 reported itself as 2.0.0. It now comes from the installed
  distribution metadata, and a new test checks that the metadata, the module
  and `pyproject.toml` all agree, so a forgotten version bump fails the
  build instead of shipping.

## [2.0.1] — 2026-12-27

### Fixed

- The CI check that the core depends on torch alone was not checking
  anything. Its blocker defined `find_module`, which Python removed from the
  finder protocol in 3.12, so numpy was never actually blocked and the check
  passed for the wrong reason. The blocker now uses `find_spec` and raises
  `ModuleNotFoundError`, the specific type torch catches when it looks for
  numpy, and the job asserts that the blocker really blocks before it imports
  the package.
- `tensor_spline.spline_nd` raised a bare `ModuleNotFoundError: No module
  named 'numpy'` when the `nd` extra was missing. It now names the extra, the
  same way `plot_surface` names the `plot` extra. A new test checks all three
  messages: `nd`, `plot`, and the core importing with both blocked.

## [2.0.0] — 2026-12-26

The release that makes the library honest about what a spline is good for, and
useful on pretrained models.

### Added

- **`SplineLoRALinear`** (`tensor_spline.spline_lora`) — a frozen `nn.Linear`
  plus a trainable spline update, `W = W₀ + scale · Δ`, with
  `merge_and_unload()` to bake the update back into a plain `nn.Linear`. The
  update starts at exactly zero, so the adapted model is the base model until
  the first optimizer step.
- **`inject_spline_lora(model, target_modules=..., n_control_points=...,
  alpha=...)`** — wraps the matching layers of a PyTorch or Hugging Face model
  in a spline adapter and returns a report with the injection map, the
  adapters and a per-layer summary.
- **`SplineLinear.from_pretrained(linear_layer)`** — fits a spline to an
  existing dense layer by least squares, including a row/column reordering
  derived from the leading singular vectors, and reports the real
  reconstruction error with and without the reordering in `fit_report`. The
  permutation buffers are stored with the layer and applied transparently.
- **Chunked forward passes.** The eisenstein and gaussian bases no longer
  materialise the whole `out × in × n_control_points` kernel; the weight
  matrix is reconstructed one block of output rows at a time (about 32 MB of
  kernel at a time), so a 4096×4096 layer no longer needs a gigabyte of
  scratch memory. The bspline basis stays fully factored.
- **`use_cache=True` and `freeze()`** — cache the reconstructed weight matrix
  for inference and reuse it until a parameter changes. Training never uses
  the cache, so a cached weight can never hide a gradient.
- **`to_dense()` and `export_linear()`** — bake a spline layer into a plain
  `nn.Linear` for ONNX, TensorRT or INT8/FP16 deployment.
- **`inject_spline()` v2 — smart profiling.** `mode="target_ratio"` (or
  `budget=`) hands the control points out across the layers under a parameter
  budget, `auto_basis=True` picks the basis per layer from its shape,
  `skip_layers=` leaves sensitive layers alone, and `verbose=True` prints the
  per-layer summary table. The v1 calling convention is unchanged.
- **`SplineConv2d` and `SplineEmbedding`** — convolution kernels and embedding
  tables parameterised the same way, with the same `to_dense()` export and the
  same accounting helpers.
- **`SplineLinear.plot_surface()`** — plots the reconstructed weight surface
  with the control points on top (optional `plot` extra; matplotlib is
  imported inside the method, never at package import time).
- **`benchmarks/run_benchmarks.py`** — a reproducible comparison of the dense
  baseline, `LowRankLinear`, the three spline bases,
  `HierarchicalSplineLinear` and the spline adapter across smooth regression,
  image classification and a transformer adapter task. The measured table is
  written to `benchmarks/RESULTS.md`.
- Type annotations and docstrings throughout the package, and a `py.typed`
  marker that is now actually shipped in the wheel.

### Changed

- **The core dependency is torch alone.** numpy and scipy moved to the
  optional `nd` extra (they are only used by `tensor_spline.spline_nd`), and
  matplotlib to the `plot` extra. `scipy` was never imported by the package
  at all.
- The tests moved out of the package: `tensor_spline/tests/` is now `tests/`,
  so the wheel no longer ships test modules that import numpy.
- The README no longer claims that a trained dense layer has correlated
  neighbours. `docs/SHAPES.md` measured the opposite — 16 Eisenstein control
  points held 2.02% of the energy of a trained 128×128 layer, against 1.77%
  for the mean alone — so the README now says what the measurement says, and
  points at the adapter form and the low-rank form for pretrained layers.
- `SplineLinear` computes its bases from one line of rows and one of columns,
  not from every weight position. The functions and the saved weights are the
  same; outputs can differ in the last few digits of a `float32`.
- With `basis="bspline"`, `forward` applies the three small factors in turn
  and never writes out the weight matrix.

### Fixed

- The `.gitignore` held one line containing the literal characters `\n`, so
  none of its patterns ever matched: `npm/node_modules/` (135 files) and
  fifteen `.pyc` files were tracked in git. The file now has real newlines
  and the build artefacts are untracked.
- The `pyproject.toml` excluded `tests*`, which did not match
  `tensor_spline.tests`, so the test package was shipped in the wheel.
- `EisensteinLattice.nearest_k` only accepted a tensor, so the example in the
  README raised `AttributeError` on a plain list. It now takes any sequence of
  two coordinates and rejects anything else with a clear error.
- The README examples were not runnable: the quickstart assigned the result of
  `inject_spline` back to the model, but that call edits the model in place
  and returns an injection map. A new test now executes every Python block in
  the README, so the documentation is checked instead of trusted.

### Honest boundaries

- Fitting a spline to an existing dense layer is usually not worth it. The
  `fit_report` says so with numbers: for an unstructured matrix the relative
  reconstruction error sits near 1.0, which means the spline explains no more
  than the mean would. The reordering step helps when there is structure to
  find, and the report shows the difference.
- For a 3×3 convolution kernel a spline kernel has more parameters than the
  dense kernel. The default control-point count adapts to the kernel size,
  and `LowRankLinear` is the better tool for very small kernels.
- The compression ratios quoted for a 512×512 layer with 16 control points
  (497×) are parameter counts, not accuracy claims. `benchmarks/RESULTS.md`
  has the measured accuracy numbers, including where the dense and the
  low-rank layers win.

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