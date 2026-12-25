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
