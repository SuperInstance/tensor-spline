# Benchmarks

`run_benchmarks.py` measures the real trade-offs between the layer types in
`tensor-spline`: the dense `nn.Linear` baseline, `LowRankLinear`,
`SplineLinear` (eisenstein / bspline / gaussian bases),
`HierarchicalSplineLinear`, and — for the adapter task — `SplineLoRALinear`
against a plain low-rank LoRA update.

## Running it

`bash
# full run: writes benchmarks/RESULTS.md
python benchmarks/run_benchmarks.py

# much faster smoke run (same rows, fewer samples and steps)
python benchmarks/run_benchmarks.py --quick

# write the Markdown somewhere else
python benchmarks/run_benchmarks.py --output /tmp/results.md

# pick a different master seed
python benchmarks/run_benchmarks.py --seed 7
`

No arguments are required, and there are no dependencies beyond torch and
numpy. The script prints the Markdown table to stdout and writes the same
document, with the machine description, seeds, commands and summary, to
`benchmarks/RESULTS.md`.

Two practical notes:

* **Every row runs in its own subprocess.** That keeps the CPU peak-memory
  measurement of a row free of the allocations made by the rows before it.
* **Nothing is hard-coded.** Every number in the table comes from a
  measurement performed during that run. If you change the seed, the numbers
  change accordingly.

## The three tasks

| # | Task | What it is | Metric |
|---|---|---|---|
| 1 | Smooth regression (sensor drift) | A smooth random field over 64 sensor positions; the target is `tanh` of a low-frequency projection of that signal, so the useful regression direction is smooth along the sensor index. | **MSE** (lower is better) |
| 2 | Synthetic vision | 16x16 greyscale images with a strong blob of the true class, a weaker blob of a distractor class, pixel jitter and noise. | **Accuracy** (higher is better) |
| 3 | Adapter fine-tuning | A 2-layer tiny transformer encoder is pre-trained on an order-dependent sequence task, then frozen; only one adapter (the last block's second feed-forward projection) is trained. | **Accuracy** (higher is better) |

The compressed layers share a parameter budget so that the comparison is
about the *parameterisation*, not the size: the budget is the parameter count
of a rank-1 factorisation, and the spline layers are given that many control
points. One extra `LowRankLinear` row with a larger budget is included so
that "what happens when the budget grows" is visible too.

## What each column means

| Column | Meaning |
|---|---|
| **Task** | Which of the three tasks the row belongs to. |
| **Model** | The layer under test. |
| **Config** | The layer's own hyper-parameters (control-point count, rank, basis, patch size). |
| **Metric** | Which metric the row is scored on, and its direction. |
| **Score** | The measured score on held-out data: MSE for task 1, accuracy for tasks 2 and 3. |
| **Layer Params** | Trainable parameters of the layer under test. For task 3 this is the adapter only — everything else is frozen. |
| **Dense Equiv** | Parameters of the equivalent dense layer (@in * out + out`). For task 3 this is the dense update the adapter replaces. |
| **Compression** | `Dense Equiv / Layer Params`. 1.00x means the row is the dense layer itself. |
| **Peak Mem (MB)** | Peak memory of the row. On CUDA: `torch.cuda.max_memory_allocated()`. On CPU: the `ru_maxrss` high-water-mark delta from just before the model is built to the end of training. The document states which method was used, and a CUDA number is never reported on a CPU box. |
| **Fwd Latency (ms)** | Mean time of one inference-mode (`torch.no_grad()`) forward call of the layer under test, at batch 64, over a warmed-up loop. |
| **Train Time (s)** | Wall time of the training loop only (not data synthesis or evaluation). The number of steps actually run is listed per row in the document. |

## Things worth knowing before reading the numbers

* The spline layers rebuild their weight matrix on every forward pass by
  default, which dominates their latency. The `bspline` basis is the
  exception because it is evaluated in factored form, and
  `SplineLinear.freeze()` enables a cached path that this benchmark does
  not use.
* Every spline layer here was **trained** as a spline, never converted from a
  trained dense layer. That is the regime `docs/SHAPES.md` says can work
  ("a layer trained as a spline can work, because training makes the order").
  This benchmark says nothing about the conversion path.
* Peak memory on CPU is a process-level resident-set high-water mark, so it
  includes allocator overhead and torch's lazily initialised CPU math
  backend. It is comparable between rows, not an exact byte count.
* These are small synthetic tasks, chosen so the whole thing runs on CPU in
  a few minutes. They compare parameterisations; they do not measure
  absolute model quality.
