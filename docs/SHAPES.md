# Shapes we tried for the control points

Notes for whoever thinks of putting the control points somewhere cleverer. The experiments are in [plato-papers, `golden/`](https://github.com/SuperInstance/plato-papers/tree/master/golden), and the paper around them is [What the Icosahedron Is Good For](https://github.com/SuperInstance/plato-papers/blob/master/golden-geometry-paper.md).

**For the weights of an ordinary trained layer, the shape does not matter.** We took a trained 128 x 128 layer and asked how much of it each layout can hold at best:

| Layout | Share of the energy |
|---|---|
| The mean, 1 number | 1.77% |
| 16 points, Eisenstein | 2.02% |
| 16 points, at random | 1.92% |
| Icosahedron and centre, 13 | 1.92% |
| Icosahedron and dodecahedron, 32 | 2.17% |
| Rank 4, 1,024 numbers | 47.8% |

Rows and columns of such a layer are in no order, so neighbours have no reason to be alike, and a spline is a statement about neighbours. This is why a trained layer cannot be *converted* into a spline. A layer *trained* as a spline can work, because training makes the order. Judge it by the accuracy it reaches at a given size, next to a low-rank layer of the same size.

**Where neighbours mean something** (positions, time, space), these held up:

- In three dimensions leave the cubic grid. Face-centred, body-centred and quasicrystal points all did better at equal number, by a third to a half at 64 points. None of the three was clearly best.
- 13 icosahedral points do not replace a 3 x 3 x 3 grid. The error is two to three times larger.
- To refine from coarse to fine on a sphere, take 12, 32, 92, 272 points: each step multiplies by the square root of -3, an Eisenstein integer.
- A function of six variables does not survive projection to three. On average 69% of the variance was lost.

**If the aim is fewer bits and not fewer numbers**, look at E8. Two bits a weight gave a quarter less error than the best scalar choice, though on our small network no better accuracy. QuIP# ([arXiv:2402.04396](https://arxiv.org/abs/2402.04396)) does this for large models.

## v2: what changed about converting a trained layer

Version 2.0.0 adds two ways to use a spline on a layer that was trained densely, and one measurement that keeps the conclusion above honest.

**The reordering step.** `SplineLinear.from_pretrained` fits the control points by least squares, and also fits a row/column reordering derived from the leading singular vectors of the weight matrix: rows that behave alike are sorted next to each other, so local patches have a chance to emerge. The permutation is stored with the layer and applied transparently.

It helps a little, and it is not a rescue. On a 24x16 layer with 16 control points, measured on this repository's own test fixtures:

| Fit | Reconstruction error | As a share of the weight variance |
|---|---|---|
| No reordering | 0.00519 | 0.995 |
| Spectral reordering | 0.00503 | 0.963 |

A share of 0.963 means the spline explains 96.3% of the variance *less* than the mean would — the fit is barely better than predicting the mean, and the reordering bought 3 percentage points. That is the same story the table above tells, in the form the library reports it. `fit_report` gives these numbers for whatever layer you point it at, so you can see for yourself instead of taking a claim.

**The adapter form.** `SplineLoRALinear` splits the job in two: the frozen base weight `W₀` keeps whatever structure it has, and the trainable part is a spline update `Δ`, `W = W₀ + scale · Δ`. The update starts at exactly zero, so the adapted model is the base model until the first optimizer step, and nothing about the pretrained layer has to be true for the spline to be useful. This is the form to reach for when the layer is pretrained, and the form the benchmarks compare against a standard low-rank adapter.

**What did not change.** A spline is still a statement about neighbours, and a trained dense layer still has no neighbours worth the name. If you want fewer numbers in a trained layer, compare the spline against a low-rank factorisation of the same size: the table above has a rank-4 factorisation at 47.8% of the energy against the spline's 2.02%.