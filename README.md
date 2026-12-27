# tensor-spline

Compressed neural network layers: weights parameterised by control points on an
Eisenstein (hexagonal) lattice, by a learned low-rank factorisation, or by both
at once as an adapter.

```
pip install tensor-spline              # core: torch only
pip install "tensor-spline[plot]"      # + matplotlib, for plot_surface()
pip install "tensor-spline[nd]"         # + numpy/scipy, for tensor_spline.spline_nd
pip install "tensor-spline[dev]"        # + pytest
```

## What a spline layer is

A regular `nn.Linear` stores every weight independently:

```text
W[i][j] = learned_float          # 512x512 -> 262,144 numbers
```

A `SplineLinear` stores a handful of control points and interpolates:

```text
W[i][j] = interpolate(control_points, position(i, j))   # 16 control points + bias
```

The control points sit on a hexagonal lattice. Each weight position maps to a
2-D coordinate, and the value there is a normalised inverse-distance-squared
blend of the control points:

```
W(p) = Σ_k c_k · d_k⁻² / Σ_k d_k⁻²,   d_k = ||p − L_k|| + ε
```

Gradients flow back through the interpolation to the control points, so the
optimizer only ever touches `n_control_points` scalars.

For a `nn.Linear(512, 512)` with 16 control points that is 262,144 parameters
becoming 528 — a 497× reduction.

## What a spline layer is *not*

**A spline is a statement about neighbours.** It says that `W[i][j]` should be
close to `W[i+1][j]`. In a layer that was *trained* as a spline, training is
what makes that true. In a layer that was trained densely, nothing makes it
true: the rows and columns of a trained matrix are in no order.

The project's own measurement ([`docs/SHAPES.md`](docs/SHAPES.md)) on a trained
128×128 layer:

| Layout | Share of the energy |
|---|---|
| The mean, 1 number | 1.77% |
| 16 points, Eisenstein | 2.02% |
| 16 points, at random | 1.92% |
| Rank 4, 1,024 numbers | 47.8% |

Sixteen control points on a trained layer are worth barely more than the mean.
That is why this library offers the adapter form, and why
`SplineLinear.from_pretrained` reports its real reconstruction error instead
of pretending.

## Quickstart

```python
import torch
from tensor_spline import SplineLinear, SplineLoRALinear, inject_spline, inject_spline_lora

# One layer.
layer = SplineLinear(512, 512, n_control_points=16)

# An adapter on a frozen layer: the update starts at exactly zero, so the
# adapted model is the base model until the first optimizer step.
adapter = SplineLoRALinear(torch.nn.Linear(512, 512), n_control_points=16, alpha=32)

# Bake it back into a plain nn.Linear for deployment.
dense = adapter.merge_and_unload()

# A model with the layers worth compressing.
class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(512, 512)
        self.v_proj = torch.nn.Linear(512, 512)

    def forward(self, x):
        return self.q_proj(x) + self.v_proj(x)

# Whole model: replace every nn.Linear. The model is changed in place.
model = Block()
inject_spline(model, n_control_points=16)

# ... or wrap the interesting ones in an adapter, leaving the base frozen.
model = Block()
report = inject_spline_lora(model, target_modules=["q_proj", "v_proj"])
print(report.summary())
```

`inject_spline` also does smart profiling: give it a parameter budget and it
hands the control points out across the layers, choosing a basis per layer and
printing the plan.

```python
inject_spline(Block(), mode="target_ratio", target_ratio=0.05, auto_basis=True, verbose=True)
```

## Which layer should you use?

| | Use it when | Watch out for |
|---|---|---|
| `SplineLinear` | you are training the layer from scratch and the inputs are smooth in the weight index — sensor drift, spatial fields, sampled signals | the compression is real; the accuracy is only there if the layer is *trained* as a spline |
| `SplineLoRALinear` | you want to adapt a pretrained model: the base weights stay frozen and only a few control points move | the adapter can only express a smooth, low-rank-ish update |
| `LowRankLinear` | the dense layer has sharp structure, or the task is classification rather than smooth regression | the factorisation is a different bias: it is rank-limited, not smoothness-limited |
| `HierarchicalSplineLinear` | you want a coarse global shape plus local patches | two grids, more parameters than a single-scale spline |

`recommend_variant("smooth drift regression")` gives a task-aware hint, and
`VARIANT_GUIDE` explains what each variant is for.

## Fitting an existing dense layer

```python
import torch
from tensor_spline import SplineLinear

existing_linear = torch.nn.Linear(512, 512)
layer = SplineLinear.from_pretrained(existing_linear, n_control_points=16)
print(layer.fit_report)
```

`from_pretrained` fits the control points by least squares, and also fits a
row/column reordering derived from the leading singular vectors (correlated
neurons end up next to each other, so local patches can emerge). It fits both
ways, keeps the better one, and reports the real numbers:

```json
{
  "mse_direct": 0.00519,            # fitted without reordering
  "mse_permuted": 0.00503,          # fitted with reordering
  "relative_error_direct": 0.995,   # as a share of the weight variance
  "relative_error_permuted": 0.963,
  "used_permutation": True,
  "compression_ratio": 48.75,
}
```

A relative error near 1.0 means the spline explains no more than the mean
would. That is the honest answer for an unstructured matrix, and it is the
signal to use `SplineLoRALinear` or `LowRankLinear` instead.

## Memory and deployment

The eisenstein and gaussian bases need one kernel row per (weight position,
control point). Materialising all of that at once costs
`out × in × n_control_points` numbers — a gigabyte for a 4096×4096 layer with
16 control points. The forward pass therefore works in chunks of output rows
and never allocates more than about 32 MB of kernel; the bspline basis stays
fully factored and never materialises the weight matrix at all.

For inference, `use_cache=True` (or `freeze()`) caches the reconstructed
weight matrix and reuses it until a parameter changes:

```python
layer.freeze()          # no gradients, cached weights
layer.to_dense()        # a plain nn.Linear, for ONNX / TensorRT / INT8
layer.export_linear()   # the same thing, named for deployment pipelines
```

## Convolution and embeddings

```python
from tensor_spline import SplineConv2d, SplineEmbedding

conv = SplineConv2d(3, 16, kernel_size=7)        # the kernel is a spline over (kh, kw)
emb = SplineEmbedding(10000, 256, n_control_points=16)   # per-token spline over the embedding axis
```

For a 3×3 kernel a spline kernel has *more* parameters than the dense kernel;
the default control-point count adapts to the kernel size, and for very small
kernels `LowRankLinear` is the better tool.

## Visualising a layer

```python
layer.plot_surface()      # needs the `plot` extra (matplotlib)
```

The reconstructed weight surface with the control points drawn on top — the
quickest way to see an under-fitted layer (a flat surface with a few peaks)
apart from an over-parameterised one (a surface that wiggles between control
points).

## Benchmarks

`benchmarks/run_benchmarks.py` compares the dense baseline, `LowRankLinear`,
the three spline bases and `HierarchicalSplineLinear` at matched parameter
counts across three tasks (smooth regression, image classification, and a
transformer adapter task), and writes the measured table to
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

```bash
python benchmarks/run_benchmarks.py           # the full run
python benchmarks/run_benchmarks.py --quick   # a fast smoke run
```

Every number in that table was measured by the script, not estimated. The
headline rows:

| Task | Model | Params | Score | Against the dense layer |
|---|---|---|---|---|
| Smooth regression (MSE, lower is better) | Dense `nn.Linear` | 4160 | 0.00447 | — |
| | `LowRankLinear`, rank 1 | 192 | 0.00269 | better |
| | `SplineLinear`, eisenstein, 128 points | 192 | 0.00282 | better |
| | `SplineLinear`, bspline, 128 points | 192 | 0.00301 | better |
| Synthetic vision (accuracy, higher is better) | Dense `nn.Linear` | 16448 | 0.8440 | — |
| | `LowRankLinear`, rank 4 | 1344 | 0.8550 | +1.1 points |
| | `SplineLinear`, eisenstein, 320 points | 384 | 0.8030 | −4.1 points, 42.8× fewer parameters |
| | `SplineLinear`, bspline, 320 points | 384 | 0.4720 | −37.2 points |
| Transformer adapter (accuracy, higher is better) | Dense update | 1176 | 0.6933 | — |
| | Plain LoRA, rank 4 | 288 | 0.7133 | +2.0 points |
| | `SplineLoRA`, 288 points | 288 | 0.6833 | −1.0 point |
| | `SplineLoRA`, 16 points | 16 | 0.6867 | −0.7 points, 73.5× fewer parameters |

The honest reading: the splines win on the **size** axis, not automatically on
the accuracy axis. At a matched parameter count they land close to a low-rank
layer of the same size — sometimes well above it (the eisenstein spline beat
the matched low-rank layer by 34.6 accuracy points on the vision task),
sometimes below. The basis matters more than the parameter count: the same
budget scores 0.8030 with eisenstein and 0.4720 with bspline on the vision
task. And every layer in that table was *trained* as a spline — nothing there
tests converting a trained dense layer, which is what
[`docs/SHAPES.md`](docs/SHAPES.md) says does not work.

Compression is not free in time. The eisenstein basis rebuilds its weight
matrix on every forward pass (about 17.6 ms per call at batch 64, against
0.006 ms for the low-rank layer); `freeze()` caches it. The full table — seeds, machine,
training settings, per-row caveats — is in
[`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

## The Eisenstein lattice

```python
from tensor_spline import EisensteinLattice

lattice = EisensteinLattice(7)
lattice.positions()          # (7, 2) — the first point is always the origin
lattice.nearest_k([0.0, 0.0], k=4)
```

The lattice is spanned by {1, ω} with ω = e^(2πi/3); a point (a, b) maps to
(a − b/2, b·√3/2). The n points closest to the origin are used, normalised so
the outermost sits at unit radius, which maximises the density where it
matters most.

## Related repos

- [`docs/SHAPES.md`](docs/SHAPES.md) — the experiments behind the choice of
  control-point layout, including the measurements that say when a spline is
  the wrong tool.
- [plato-papers](https://github.com/SuperInstance/plato-papers) — the paper
  "What the Icosahedron Is Good For".
- [SuperInstance/freecps](https://github.com/SuperInstance/freecps) — the
  free-probability workbench this library grew out of.

## License

MIT.