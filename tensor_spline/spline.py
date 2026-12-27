"""
Tensor-Spline module for PLATO Training Rooms.

Weights are parameterised by control points on an Eisenstein (hexagonal)
lattice instead of being independent floats — enabling dramatic compression.

Standard:       W[i][j] = learned_float          (262K params for 512×512)
Tensor-Spline:  W[i][j] = interpolate(control_points, position(i,j))
                                                  (16 params with 16 control points)

The Eisenstein lattice uses ω = e^(2πi/3). Lattice points are a + bω
where a, b ∈ ℤ. In Cartesian coordinates: (a − b/2, b·√3/2).

Public API
----------
EisensteinLattice     Hexagonal control-point layout.
SplineLinear          nn.Linear replacement; weights materialised from lattice.
inject_spline         Replace all nn.Linear layers in a model in-place.
compression_ratio     Dense-equivalent param count ÷ actual spline param count.

v2 additions (2026-12-26)
-------------------------
* ``SplineLinear.from_pretrained`` — permutation-aware post-hoc fitting of an
  existing dense layer, with an honest fit report (see the module docstring of
  ``tensor_spline.spline_lora`` and ``docs/SHAPES.md``).
* Chunked forward passes, so a 4096×4096 layer no longer needs a
  ``(4096, 4096, n_control_points)`` kernel in memory.
* ``use_cache`` / ``freeze()`` — cache the reconstructed weight matrix for
  inference, trading storage for zero interpolation latency.
* ``to_dense()`` / ``export_linear()`` — bake a spline layer into a plain
  ``nn.Linear`` for ONNX, TensorRT or INT8/FP16 deployment.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# EisensteinLattice
# ---------------------------------------------------------------------------

class EisensteinLattice:
    """
    Places N control points on a hexagonal (Eisenstein) lattice.

    The Eisenstein lattice is spanned by {1, ω} where ω = e^(2πi/3).
    A lattice point (a, b) maps to the Cartesian coordinate::

        x = a − b/2          (real part of a + bω)
        y = b · √3/2         (imaginary part of a + bω)

    Control points are the N lattice points closest to the origin,
    normalised so the outermost selected point has unit Euclidean norm.
    This choice maximises density near the centre — the region that most
    influences weight interpolation.

    Args:
        n_points: Number of control points to place on the lattice.
        device:   Torch device for position tensors. Defaults to CPU.

    Raises:
        ValueError: If ``n_points < 1``.

    Example::

        >>> lattice = EisensteinLattice(7)
        >>> lattice.positions().shape
        torch.Size([7, 2])
        >>> # First point is always the origin.
        >>> lattice.positions()[0]
        tensor([0., 0.])
    """

    _SQRT3_HALF: float = math.sqrt(3.0) / 2.0   # sin(60°) ≈ 0.866

    def __init__(
        self,
        n_points: int,
        device: Optional[torch.device] = None,
    ) -> None:
        if n_points < 1:
            raise ValueError(f"n_points must be ≥ 1, got {n_points}")
        self.n_points = n_points
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        self._positions: torch.Tensor = self._build_lattice(n_points).to(self._device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_lattice(self, n: int) -> torch.Tensor:
        """
        Select the *n* Eisenstein integers closest to the origin.

        The search radius R is chosen conservatively: ring r of the
        Eisenstein lattice contains 6r points (r > 0), so the cumulative
        count up to ring R is 1 + 3R(R+1). Solving 1 + 3R(R+1) ≥ n
        gives R ≈ √(n/3). We add a small margin to avoid off-by-one.

        Returns:
            Float32 tensor of shape (n, 2). The origin is always included
            (closest point, distance 0). Positions are normalised so the
            outermost selected point has unit Euclidean norm.
        """
        R = max(int(math.ceil(math.sqrt(n / 3.0))) + 2, 3)

        candidates: List[Tuple[float, float, float]] = []
        for a in range(-R, R + 1):
            for b in range(-R, R + 1):
                x = float(a) - float(b) * 0.5         # Re(a + bω)
                y = float(b) * self._SQRT3_HALF        # Im(a + bω)
                dist_sq = x * x + y * y
                candidates.append((dist_sq, x, y))

        # Primary sort: squared distance; secondary: (x, y) for determinism.
        candidates.sort(key=lambda t: (round(t[0], 9), t[1], t[2]))
        selected = candidates[:n]

        positions = torch.tensor(
            [[x, y] for _, x, y in selected],
            dtype=torch.float32,
        )  # (n, 2)

        # Normalise so the most distant selected point sits at unit radius.
        # Guard against the degenerate n=1 case (only the origin).
        max_dist = positions.norm(dim=1).max()
        if max_dist > 0.0:
            positions = positions / max_dist

        return positions

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def positions(self) -> torch.Tensor:
        """
        Return the control-point coordinates.

        Returns:
            Float32 tensor of shape ``(n_points, 2)`` on the lattice's
            device, with positions normalised to the unit disk.
        """
        return self._positions

    def nearest_k(
        self,
        point: Union[torch.Tensor, Sequence[float]],
        k: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find the k nearest control points to a 2-D query point.

        Args:
            point: Query coordinates, shape ``(2,)``. A tensor on any device,
                   or any sequence of two numbers such as ``[0.0, 0.0]``.
            k:     Number of nearest neighbours. Clamped to ``n_points``
                   if larger.

        Returns:
            Tuple ``(distances, indices)`` sorted nearest-first, each of
            shape ``(min(k, n_points),)``.

        Raises:
            ValueError: If ``point`` does not have exactly two coordinates.
        """
        query = torch.as_tensor(point, dtype=self._positions.dtype, device=self._device)
        if query.shape != (2,):
            raise ValueError(
                f"point must have exactly 2 coordinates, got shape {tuple(query.shape)}"
            )
        dists = torch.norm(self._positions - query, dim=1)   # (n_points,)
        k = min(k, self.n_points)
        distances, indices = torch.topk(dists, k, largest=False)
        return distances, indices

    def to(self, device: torch.device) -> "EisensteinLattice":
        """Move position tensor to *device* in-place and return ``self``."""
        self._device = torch.device(device)
        self._positions = self._positions.to(device)
        return self

    def __repr__(self) -> str:
        return (
            f"EisensteinLattice(n_points={self.n_points}, "
            f"device={self._device})"
        )


# ---------------------------------------------------------------------------
# SplineLinear
# ---------------------------------------------------------------------------

class SplineLinear(nn.Module):
    """
    Drop-in replacement for ``nn.Linear`` with lattice-parameterised weights.

    The weight matrix W (shape ``out_features × in_features``) is defined
    by the control-point scalar values on every forward pass. Gradients flow back
    through the interpolation to the control
    points via standard autograd — the optimizer only updates
    ``n_control_points`` scalars instead of ``out × in`` independent
    weights.

    **Basis functions**

    ``"eisenstein"``
        Normalised inverse-distance-squared weighting using control points
        on the Eisenstein hexagonal lattice. Each weight element receives
        a smooth interpolant from *all* control points, weighted by
        proximity::

            W(p) = Σ_k c_k · d_k⁻² / Σ_k d_k⁻²,   d_k = ||p − L_k|| + ε

    ``"bspline"``
        Bicubic interpolation, as ``torch.nn.functional.grid_sample``. Control
        points are arranged on a regular K×K grid (K = ⌈√n_control_points⌉)
        and sampled at each weight position. Excellent locality: each
        weight element is only affected by its 4×4 neighbourhood.

    ``"gaussian"``
        Gaussian radial-basis-function interpolation on the Eisenstein
        lattice with a single learnable log-bandwidth parameter::

            W(p) = Σ_k c_k · exp(−||p − L_k||² / 2σ²) / Σ_k (·),
                   σ = exp(log_bandwidth)

        Bandwidth is trained alongside control values, trading off between
        global smoothness (large σ) and local precision (small σ).

    **Memory behaviour (v2)**

    The eisenstein and gaussian bases need one kernel row per (weight
    position, control point). Materialising all of it at once costs
    ``out × in × n_control_points`` numbers — for a 4096×4096 layer with 16
    control points that is a gigabyte. The forward pass therefore works in
    chunks of output rows and never allocates more than about 32 MB of
    kernel. The bspline basis stays fully factored and never materialises
    the weight matrix at all.

    **Honest note on post-hoc fitting (v2)**

    A trained dense layer usually has *no* structure along its rows and
    columns: neighbours are unrelated, so a spline — which is a statement
    about neighbours — is the wrong model for it. ``docs/SHAPES.md`` measured
    this: on a trained 128×128 layer, 16 Eisenstein control points held
    2.02 % of the energy while the mean alone held 1.77 %. ``from_pretrained``
    can still fit such a layer, and it reports the real reconstruction
    error, but the honest conclusion is usually "use the adapter form
    (``SplineLoRALinear``) or ``LowRankLinear`` instead".

    Args:
        in_features:      Input width (same semantics as ``nn.Linear``).
        out_features:     Output width.
        n_control_points: Number of scalar control-point parameters.
        basis:            One of ``"eisenstein"``, ``"bspline"``,
                          ``"gaussian"``.
        bias:             If True (default), add a learnable bias vector.
        use_cache:        Cache the reconstructed weight matrix for
                          inference. Only used when gradients are not
                          required; see ``freeze()``.

    Raises:
        ValueError: If *basis* is not one of the three supported strings.

    Example::

        >>> layer = SplineLinear(512, 512, n_control_points=16)
        >>> x = torch.randn(4, 512)
        >>> layer(x).shape
        torch.Size([4, 512])
        >>> layer.num_trainable_params()   # 16 ctrl + 512 bias
        528
    """

    _VALID_BASES: frozenset = frozenset({"eisenstein", "bspline", "gaussian"})

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_control_points: int = 16,
        basis: str = "eisenstein",
        bias: bool = True,
        use_cache: bool = False,
    ) -> None:
        super().__init__()

        if in_features < 1:
            raise ValueError(f"in_features must be >= 1, got {in_features}")
        if out_features < 1:
            raise ValueError(f"out_features must be >= 1, got {out_features}")
        if n_control_points < 2:
            raise ValueError(f"n_control_points must be >= 2, got {n_control_points}")

        if basis not in self._VALID_BASES:
            raise ValueError(
                f"basis must be one of {set(self._VALID_BASES)}, "
                f"got '{basis!r}'"
            )

        self.in_features = in_features
        self.out_features = out_features
        self.n_control_points = n_control_points
        self.basis = basis

        # ---- Control-point values (the only "weight-like" parameters) ----
        # Kaiming-style initialisation: bound ∝ 1/√fan_in where fan_in is
        # n_control_points, keeping activations well-scaled at init.
        bound = 1.0 / math.sqrt(n_control_points)
        self.control_values = nn.Parameter(
            torch.empty(n_control_points).uniform_(-bound, bound)
        )

        # ---- Basis-specific setup ----------------------------------------
        if basis in ("eisenstein", "gaussian"):
            lattice = EisensteinLattice(n_control_points)
            # Register positions as a buffer: moves with the module on
            # .to(device) / .cuda() calls, but has no gradient.
            self.register_buffer("_lattice_pos", lattice.positions())  # (n_cp, 2)

        if basis == "gaussian":
            # log_bandwidth: exp(0) = 1 at init; trained during forward passes.
            self.log_bandwidth = nn.Parameter(torch.zeros(1))

        if basis == "bspline":
            # K is the grid side length; K² ≥ n_control_points.
            self._grid_k: int = math.ceil(math.sqrt(n_control_points))

        # ---- Fixed weight-matrix sampling grid (registered as buffer) ----
        # Maps every weight element W[i, j] to a 2-D coordinate in [-1, 1]².
        # Row index i → y-axis; column index j → x-axis.
        row_coords = torch.linspace(-1.0, 1.0, out_features)
        col_coords = torch.linspace(-1.0, 1.0, in_features)
        grid_y, grid_x = torch.meshgrid(row_coords, col_coords, indexing="ij")
        # Shape: (out_features * in_features, 2)  — columns are [x, y].
        self.register_buffer(
            "_grid_positions",
            torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1),
        )

        # Each basis below splits into a part along the rows and a part along
        # the columns, so it needs only these two lines of the grid. They are
        # rebuilt from the sizes, and so are not saved with the weights.
        if basis == "bspline":
            self.register_buffer(
                "_row_basis", self._cubic_basis(row_coords, self._grid_k), persistent=False
            )
            self.register_buffer(
                "_col_basis", self._cubic_basis(col_coords, self._grid_k), persistent=False
            )
        else:
            # Squared distance to each control point, along one axis.
            self.register_buffer(
                "_row_dist_sq",
                (row_coords[:, None] - self._lattice_pos[:, 1]) ** 2,
                persistent=False,
            )
            self.register_buffer(
                "_col_dist_sq",
                (col_coords[:, None] - self._lattice_pos[:, 0]) ** 2,
                persistent=False,
            )

        # ---- Optional bias -----------------------------------------------
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # ---- Optional inference cache -----------------------------------
        # When enabled, the reconstructed weight matrix is computed once and
        # reused until a parameter changes. Training always takes the
        # differentiable path, so the cache can never hide a gradient.
        self.use_cache = use_cache
        self._cached_weight: Optional[torch.Tensor] = None
        self._cache_key: Optional[Tuple[int, ...]] = None

        # ---- Optional row/column permutation ----------------------------
        # Set by ``from_pretrained``: the weight matrix is reconstructed in a
        # permuted layout and un-permuted on the way out.
        self.register_buffer("_row_perm", None, persistent=False)
        self.register_buffer("_col_perm", None, persistent=False)
        self.register_buffer("_row_inv", None, persistent=False)
        self.register_buffer("_col_inv", None, persistent=False)

        # Populated by ``from_pretrained``; empty otherwise.
        self.fit_report: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Weight materialisation
    # ------------------------------------------------------------------

    def _materialize(self) -> torch.Tensor:
        """
        Compute the full weight matrix from control-point values.

        Returns:
            Float tensor of shape ``(out_features, in_features)``
            on the same device as ``control_values``.
        """
        if self.basis == "bspline":
            return self._row_basis @ self._control_grid() @ self._col_basis.T
        return torch.cat(
            [
                self._materialize_block(start, end)
                for start, end in self._row_blocks()
            ],
            dim=0,
        )

    def _materialize_block(self, start: int, end: int) -> torch.Tensor:
        """
        Materialise rows ``[start, end)`` of the weight matrix.

        Args:
            start: First output row (inclusive).
            end:   Last output row (exclusive).

        Returns:
            Tensor of shape ``(end - start, in_features)``.
        """
        if self.basis == "bspline":
            return self._row_basis[start:end] @ self._control_grid() @ self._col_basis.T
        rows = self._row_dist_sq[start:end]              # (C, n_cp)
        cols = self._col_dist_sq                         # (in, n_cp)
        if self.basis == "eisenstein":
            kernel = 1.0 / (rows[:, None] + cols[None, :] + 1e-6)   # (C, in, n_cp)
            return (kernel @ self.control_values) / kernel.sum(dim=2)
        # gaussian
        sigma = self.log_bandwidth.exp().clamp(min=1e-3)
        scale = -1.0 / (2.0 * sigma ** 2)
        r = torch.exp(rows * scale)                      # (C, n_cp)
        c = torch.exp(cols * scale)                      # (in, n_cp)
        numerator = (r * self.control_values) @ c.T      # (C, in)
        denominator = r @ c.T + 1e-8                     # (C, in)
        return numerator / denominator

    def _row_chunk_size(self) -> int:
        """
        How many output rows to materialise at once.

        The chunk is sized so that the intermediate kernel
        ``(rows, in_features, n_control_points)`` stays around 32 MB.
        """
        per_row = max(1, self.in_features * self.n_control_points * 4)
        budget = (32 * 1024 * 1024) // per_row
        return max(1, min(self.out_features, int(budget)))

    def _row_blocks(self) -> List[Tuple[int, int]]:
        """The (start, end) row blocks used by the chunked forward pass."""
        step = self._row_chunk_size()
        return [
            (start, min(start + step, self.out_features))
            for start in range(0, self.out_features, step)
        ]

    def _basis_eisenstein(self) -> torch.Tensor:
        """
        Normalised inverse-distance-squared weighting on the Eisenstein lattice.

        The kernel ``d^{-2}`` gives strong locality (nearby control points
        dominate) while remaining smooth everywhere. A small ε prevents
        division by zero if a weight position coincides with a lattice point.
        """
        # d² = dx² + dy², so no square root is needed only to undo it.
        kernel = 1.0 / (self._row_dist_sq[:, None] + self._col_dist_sq[None, :] + 1e-6)
        return (kernel @ self.control_values) / kernel.sum(dim=2)

    @staticmethod
    def _cubic_basis(coords: torch.Tensor, k: int) -> torch.Tensor:
        """
        How much each of *k* evenly spaced knots counts at each coordinate.

        This is ``F.grid_sample``'s bicubic kernel along one axis, read off
        by sampling *k* columns that are 1 at one knot and 0 at the others.

        Returns:
            Tensor of shape ``(len(coords), k)``.
        """
        knots = torch.eye(k, dtype=coords.dtype, device=coords.device).reshape(1, k, k, 1)
        where = torch.stack([torch.zeros_like(coords), coords], dim=1).reshape(1, -1, 1, 2)
        sampled = F.grid_sample(
            knots, where, mode="bicubic", padding_mode="border", align_corners=True
        )  # (1, k, len(coords), 1)
        return sampled[0, :, :, 0].T.contiguous()

    def _control_grid(self) -> torch.Tensor:
        """The control values on their K×K grid; unused places are zero."""
        k = self._grid_k
        return F.pad(self.control_values, (0, k * k - self.n_control_points)).reshape(k, k)

    def _basis_gaussian(self) -> torch.Tensor:
        """
        Gaussian RBF interpolation on the Eisenstein lattice.

        The bandwidth σ = exp(``log_bandwidth``) is trained jointly with the
        control values. A large σ gives globally smooth weights; a
        small σ gives locally precise weights. The ``clamp(min=1e-3)``
        prevents σ from collapsing to zero during training.

        A Gaussian of dx² + dy² is a Gaussian of dx² times one of dy², so
        the exponentials are taken along the edges of the matrix only.
        """
        sigma = self.log_bandwidth.exp().clamp(min=1e-3)
        scale = -1.0 / (2.0 * sigma ** 2)
        rows = torch.exp(self._row_dist_sq * scale)   # (out, n_cp)
        cols = torch.exp(self._col_dist_sq * scale)   # (in, n_cp)
        return ((rows * self.control_values) @ cols.T) / (rows @ cols.T + 1e-8)

    # ------------------------------------------------------------------
    # Inference cache
    # ------------------------------------------------------------------

    def _cache_key_now(self) -> Tuple[int, ...]:
        """A key that changes whenever any parameter of this layer changes."""
        keys: List[int] = []
        for name in ("control_values", "log_bandwidth", "bias"):
            tensor = getattr(self, name, None)
            if isinstance(tensor, torch.Tensor):
                keys.append(id(tensor))
                keys.append(int(tensor._version))
        return tuple(keys)

    def _cached_weight_tensor(self) -> torch.Tensor:
        """The reconstructed weight matrix, cached until a parameter changes."""
        key = self._cache_key_now()
        if self._cached_weight is None or self._cache_key != key:
            with torch.no_grad():
                self._cached_weight = self._materialize().detach()
            self._cache_key = key
        return self._cached_weight

    def _cache_is_usable(self) -> bool:
        """The cache may only be used when no gradient has to be produced."""
        if not self.use_cache:
            return False
        if torch.is_grad_enabled():
            for param in self.parameters():
                if param.requires_grad:
                    return False
        return True

    # ------------------------------------------------------------------
    # Permutation support
    # ------------------------------------------------------------------

    def _has_permutation(self) -> bool:
        """Whether this layer reconstructs its weight in a permuted layout."""
        return self._row_perm is not None and self._col_perm is not None

    def _set_permutation(
        self,
        row_perm: Optional[torch.Tensor],
        col_perm: Optional[torch.Tensor],
    ) -> None:
        """Install the row/column permutation used for fitting."""
        if row_perm is None or col_perm is None:
            return
        row_perm = row_perm.to(torch.long)
        col_perm = col_perm.to(torch.long)
        identity = (
            torch.equal(row_perm, torch.arange(row_perm.numel(), device=row_perm.device))
            and torch.equal(col_perm, torch.arange(col_perm.numel(), device=col_perm.device))
        )
        if identity:
            # Nothing to undo: keep the fast path.
            return
        self._row_perm = row_perm
        self._col_perm = col_perm
        self._row_inv = torch.argsort(self._row_perm)
        self._col_inv = torch.argsort(self._col_perm)
        # The permutation is part of the layer's state: make it persistent.
        self._non_persistent_buffers_set.difference_update(
            {"_row_perm", "_col_perm", "_row_inv", "_col_inv"}
        )

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transform.

        A B-spline's weight matrix is ``rows @ control @ cols.T`` with only
        K columns in the middle, so it is applied one factor at a time and
        never written out. The other two bases divide each weight by its own
        total, which does not factor, so their matrix is materialised — but
        in chunks of output rows, so the peak memory stays bounded no
        matter how large the layer is.

        Args:
            x: Input tensor of shape ``(*, in_features)``.

        Returns:
            Output tensor of shape ``(*, out_features)``.
        """
        if self._has_permutation():
            # The weight is reconstructed in the permuted layout, so the
            # input columns have to be permuted the same way.
            x = x.index_select(-1, self._col_perm)

        if self.basis == "bspline":
            squeezed = x @ self._col_basis @ self._control_grid().T
            y = F.linear(squeezed, self._row_basis, None)
        elif self._cache_is_usable():
            y = F.linear(x, self._cached_weight_tensor(), None)
        else:
            y = self._forward_chunked(x)

        if self._has_permutation():
            # The rows come back in their original order here. The bias is
            # added after this step, because a bias belongs to an output
            # row, not to a permuted one.
            y = y.index_select(-1, self._row_inv)
        if self.bias is not None:
            y = y + self.bias
        return y

    def _forward_chunked(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transform without materialising the whole matrix.

        The weight matrix is reconstructed one block of output rows at a
        time; the blocks are accumulated into the output. Mathematically
        identical to multiplying by the full matrix, but the largest
        intermediate is ``(chunk_rows, in_features, n_control_points)``
        rather than the whole weight matrix at once.
        """
        flat = x.reshape(-1, self.in_features)
        out: Optional[torch.Tensor] = None
        for start, end in self._row_blocks():
            weight = self._materialize_block(start, end)
            part = flat @ weight.T
            out = part if out is None else out + part
        assert out is not None  # out_features >= 1
        return out.reshape(*x.shape[:-1], self.out_features)

    def num_trainable_params(self) -> int:
        """Total number of parameters that receive gradients."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_equivalent_dense_params(self) -> int:
        """Parameters that an equivalent ``nn.Linear`` would use."""
        n = self.out_features * self.in_features
        if self.bias is not None:
            n += self.out_features
        return n

    def compression_ratio(self) -> float:
        """
        Compression ratio for this layer versus an equivalent ``nn.Linear``.

        Returns:
            ``dense_equivalent_params / actual_trainable_params``. A value
            of 64 means this layer uses 64× fewer parameters than a dense
            layer of the same shape. Always ≥ 1.0.
        """
        actual = self.num_trainable_params()
        dense = self.num_equivalent_dense_params()
        return float(dense) / float(max(actual, 1))

    # ------------------------------------------------------------------
    # Deployment helpers
    # ------------------------------------------------------------------

    def to_dense(self) -> nn.Linear:
        """
        Bake this layer into a standard ``nn.Linear``.

        The reconstructed weight matrix is written into a fresh
        ``nn.Linear`` (including the permutation, if this layer carries
        one). Use it for ONNX, TensorRT or INT8/FP16 export, where a
        parameterised interpolation is not supported.

        Returns:
            An ``nn.Linear`` with the same shape and the same numerical
            behaviour as this layer.
        """
        with torch.no_grad():
            weight = self._materialize().detach()
            if self._has_permutation():
                weight = weight.index_select(0, self._row_inv).index_select(1, self._col_inv)
            weight = weight.clone()
        layer = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        with torch.no_grad():
            layer.weight.copy_(weight)
            if self.bias is not None:
                layer.bias.copy_(self.bias.detach())
        return layer

    def export_linear(self) -> nn.Linear:
        """
        Alias of :meth:`to_dense`, named for deployment pipelines.

        Returns:
            An ``nn.Linear`` equivalent to this layer.
        """
        return self.to_dense()

    def freeze(self) -> "SplineLinear":
        """
        Stop training this layer and cache its reconstructed weights.

        All parameters stop requiring gradients and the inference cache is
        enabled, so the weight matrix is reconstructed once instead of on
        every forward pass.

        Returns:
            ``self``, for chaining.
        """
        for param in self.parameters():
            param.requires_grad_(False)
        self.use_cache = True
        self._cached_weight = None
        self._cache_key = None
        return self

    def unfreeze(self) -> "SplineLinear":
        """Undo :meth:`freeze` and allow training again.

        Returns:
            ``self``, for chaining.
        """
        for param in self.parameters():
            param.requires_grad_(True)
        self.use_cache = False
        self._cached_weight = None
        self._cache_key = None
        return self

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"n_control_points={self.n_control_points}, "
            f"basis='{self.basis}', "
            f"bias={self.bias is not None}"
        )

    # ------------------------------------------------------------------
    # Visualisation (optional matplotlib extra)
    # ------------------------------------------------------------------

    def plot_surface(
        self,
        ax: Optional[object] = None,
        cmap: str = "viridis",
        figsize: Tuple[float, float] = (6.0, 5.0),
        show: bool = False,
        title: Optional[str] = None,
    ) -> object:
        """
        Plot the reconstructed weight surface with the control points.

        The surface is the reconstructed weight matrix; the control points
        are drawn on top at the positions they occupy in the interpolation
        grid. It is the quickest way to tell an under-fitted layer (a flat
        surface with a few peaks) from an over-parameterised one (a
        surface that wiggles between control points).

        Requires the optional ``plot`` extra (matplotlib). The import is
        done inside the method, so the core package stays torch-only.

        Args:
            ax:       An existing matplotlib axes to draw on.
            cmap:     The matplotlib colour map.
            figsize:  Figure size, when a new figure is made.
            show:     Call ``plt.show()`` before returning.
            title:    Title of the plot.

        Returns:
            The matplotlib axes the plot was drawn on.

        Raises:
            ImportError: If matplotlib is not installed.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "plot_surface needs matplotlib. Install the optional extra: "
                "pip install 'tensor-spline[plot]'"
            ) from exc

        if ax is None:
            figure, ax = plt.subplots(figsize=figsize)

        with torch.no_grad():
            weight = self._materialize().detach().cpu().numpy()

        image = ax.imshow(weight, cmap=cmap, aspect="auto", origin="upper")
        ax.figure.colorbar(image, ax=ax, label="weight")

        if self.basis in ("eisenstein", "gaussian"):
            positions = self._lattice_pos.detach().cpu().numpy()
            columns = (positions[:, 0] + 1.0) * 0.5 * (self.in_features - 1)
            rows = (1.0 - positions[:, 1]) * 0.5 * (self.out_features - 1)
            ax.scatter(columns, rows, s=18, c="white", edgecolors="black", zorder=3)
            ax.set_xlabel("control-point column")
            ax.set_ylabel("control-point row")

        ax.set_title(title or f"{self.basis} spline, {self.n_control_points} control points")
        if show:
            plt.show()
        return ax

    # ------------------------------------------------------------------
    # Post-hoc fitting of an existing dense layer
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        linear: nn.Linear,
        n_control_points: int = 16,
        basis: str = "eisenstein",
        permutation: str = "spectral",
        selection: str = "auto",
        bias: Optional[bool] = None,
        ridge: float = 1e-6,
        max_fit_elements: int = 4_000_000,
        seed: int = 0,
    ) -> "SplineLinear":
        """
        Fit a spline layer to an existing dense ``nn.Linear``.

        The dense weights are projected onto the spline basis by least
        squares. A row/column reordering (default: a spectral ordering
        derived from the leading singular vectors) is fitted as well and
        the better of the two fits is kept — the report says which.

        **What this is and is not.** A trained dense layer has no
        meaningful row/column neighbours, so a spline is usually a poor
        model for it (see ``docs/SHAPES.md``: 16 Eisenstein control points
        held 2.02 % of the energy of a trained 128×128 layer, against
        1.77 % for the mean alone). The reordering step exists precisely
        because that is the case where naive fitting fails: it clusters
        correlated neurons so local patches can emerge. If the report shows
        a large relative error, the honest conclusion is that this layer
        should be adapted (``SplineLoRALinear``) or replaced
        (``LowRankLinear``) rather than converted.

        Args:
            linear:           The dense layer to fit.
            n_control_points: Number of control points to fit.
            basis:            Basis function to fit with.
            permutation:      ``"spectral"`` (default), ``"none"``, or
                              ``"greedy"``.
            selection:        ``"auto"`` keeps whichever fit has the lower
                              reconstruction error; ``"permuted"`` and
                              ``"direct"`` force one of them.
            bias:             Whether the fitted layer has a bias. Defaults
                              to the dense layer's setting.
            ridge:            Ridge term added to the normal equations.
            max_fit_elements: If the layer has more than this many
                              weights, the fit uses a deterministic
                              subsample of the rows.
            seed:             Seed for the subsample.

        Returns:
            A ``SplineLinear`` whose ``fit_report`` attribute holds the
            real numbers: reconstruction error with and without the
            reordering, the compression ratio, and which fit was kept.

        Raises:
            TypeError: If *linear* is not an ``nn.Linear``.
            ValueError: If *permutation* or *selection* is unknown.
        """
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"expected an nn.Linear, got {type(linear).__name__}")
        if permutation not in ("spectral", "none", "greedy"):
            raise ValueError(f"unknown permutation {permutation!r}")
        if selection not in ("auto", "permuted", "direct"):
            raise ValueError(f"unknown selection {selection!r}")

        weight = linear.weight.detach().to(torch.float32)
        out_features, in_features = weight.shape
        has_bias = linear.bias is not None if bias is None else bool(bias)

        row_perm, col_perm = _permutation_indices(weight, permutation)
        permuted = weight.index_select(0, row_perm).index_select(1, col_perm)

        direct_fit = cls(in_features, out_features, n_control_points, basis, bias=False)
        permuted_fit = cls(in_features, out_features, n_control_points, basis, bias=False)

        direct_values = direct_fit._fit_control_values(weight, ridge, max_fit_elements, seed)
        permuted_values = permuted_fit._fit_control_values(permuted, ridge, max_fit_elements, seed)

        # The report must describe the *fitted* layer, so the fitted control
        # values go in before the reconstruction error is measured.
        with torch.no_grad():
            direct_fit.control_values.copy_(direct_values)
            permuted_fit.control_values.copy_(permuted_values)

        direct_mse = direct_fit._reconstruction_mse(weight)
        permuted_mse = permuted_fit._reconstruction_mse(permuted)

        if selection == "direct":
            use_permuted = False
        elif selection == "permuted":
            use_permuted = True
        else:
            use_permuted = permuted_mse <= direct_mse

        if use_permuted:
            layer = permuted_fit
            values = permuted_values
            layer._set_permutation(row_perm, col_perm)
        else:
            layer = direct_fit
            values = direct_values

        with torch.no_grad():
            layer.control_values.copy_(values)
        if has_bias:
            layer.bias = nn.Parameter(
                linear.bias.detach().clone() if linear.bias is not None
                else torch.zeros(out_features)
            )

        variance = float(weight.var().item())
        layer.fit_report = {
            "basis": basis,
            "permutation": permutation if use_permuted else "none",
            "selection": selection,
            "used_permutation": bool(use_permuted),
            "n_control_points": n_control_points,
            "mse_direct": direct_mse,
            "mse_permuted": permuted_mse,
            "mse_used": permuted_mse if use_permuted else direct_mse,
            "relative_error_direct": direct_mse / variance if variance > 0 else float("nan"),
            "relative_error_permuted": permuted_mse / variance if variance > 0 else float("nan"),
            "weight_variance": variance,
            "dense_params": out_features * in_features + (out_features if has_bias else 0),
            "spline_params": n_control_points + (out_features if has_bias else 0),
            "compression_ratio": (
                (out_features * in_features + (out_features if has_bias else 0))
                / max(1, n_control_points + (out_features if has_bias else 0))
            ),
        }
        return layer

    # -- fitting helpers ------------------------------------------------

    def _design_block(self, start: int, end: int) -> torch.Tensor:
        """
        The normalised spline basis for the weight positions of rows
        ``[start, end)``.

        Returns:
            Tensor of shape ``((end - start) * in_features, n_effective)``
            where ``n_effective`` is ``n_control_points`` for the
            eisenstein and gaussian bases and ``n_control_points`` for the
            bspline basis too (the K×K grid is padded, and only the first
            ``n_control_points`` cells are used).
        """
        if self.basis == "bspline":
            rb = self._row_basis[start:end]                      # (C, K)
            cb = self._col_basis                                 # (in, K)
            full = rb[:, :, None] * cb[None, :, :]                # (C, in, K*K)
            design = full.reshape(-1, self._grid_k * self._grid_k)
            return design[:, : self.n_control_points]

        rows = self._row_dist_sq[start:end]                      # (C, n_cp)
        cols = self._col_dist_sq                                 # (in, n_cp)
        if self.basis == "eisenstein":
            kernel = 1.0 / (rows[:, None] + cols[None, :] + 1e-6)  # (C, in, n_cp)
            norm = kernel.sum(dim=2, keepdim=True)
            design = kernel / norm
        else:
            sigma = self.log_bandwidth.exp().clamp(min=1e-3)
            scale = -1.0 / (2.0 * sigma ** 2)
            r = torch.exp(rows * scale)                          # (C, n_cp)
            c = torch.exp(cols * scale)                          # (in, n_cp)
            kernel = r[:, None, :] * c[None, :, :]               # (C, in, n_cp)
            norm = kernel.sum(dim=2, keepdim=True)
            design = kernel / norm
        return design.reshape(-1, self.n_control_points)

    def _fit_control_values(
        self,
        target: torch.Tensor,
        ridge: float = 1e-6,
        max_fit_elements: int = 4_000_000,
        seed: int = 0,
    ) -> torch.Tensor:
        """
        Least-squares fit of the control values to *target*.

        The normal equations are accumulated in blocks, so the memory
        needed does not grow with the size of the layer.

        Args:
            target:           The matrix to fit, shape ``(out, in)``.
            ridge:            Ridge term for the normal equations.
            max_fit_elements: Above this many weights, a deterministic
                              subsample of the rows is used.
            seed:             Seed of that subsample.

        Returns:
            The fitted control values, shape ``(n_control_points,)``.
        """
        out_features, in_features = target.shape
        n_eff = self.n_control_points
        device = self.control_values.device
        dtype = torch.float64

        gram = torch.zeros((n_eff, n_eff), dtype=dtype, device=device)
        rhs = torch.zeros(n_eff, dtype=dtype, device=device)

        row_indices = torch.arange(out_features)
        if out_features * in_features > max_fit_elements:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            keep = max(1, max_fit_elements // max(1, in_features))
            perm = torch.randperm(out_features, generator=generator)[:keep]
            row_indices = perm.sort().values.to(device)

        block = max(1, min(64, (4_000_000 // max(1, in_features * n_eff)) or 1))
        for start in range(0, int(row_indices.numel()), block):
            chunk_rows = row_indices[start:start + block]
            design = torch.cat(
                [self._design_block(int(r), int(r) + 1) for r in chunk_rows.tolist()],
                dim=0,
            ).to(dtype)
            values = target.index_select(0, chunk_rows).reshape(-1).to(dtype)
            gram += design.T @ design
            rhs += design.T @ values

        gram = gram + ridge * torch.eye(n_eff, dtype=dtype, device=device)
        try:
            solution = torch.linalg.solve(gram, rhs)
        except Exception:
            solution = torch.linalg.lstsq(gram, rhs).solution
        return solution.to(self.control_values.dtype)

    def _reconstruction_mse(self, target: torch.Tensor) -> float:
        """
        Mean squared error between this layer's reconstruction and *target*.

        Args:
            target: The matrix to compare against, shape ``(out, in)``.

        Returns:
            The mean squared error as a float.
        """
        total = 0.0
        count = 0
        with torch.no_grad():
            for start, end in self._row_blocks():
                block = self._materialize_block(start, end)
                diff = block - target[start:end]
                total += float(diff.pow(2).sum().item())
                count += int(diff.numel())
        return total / max(1, count)


def _permutation_indices(
    weight: torch.Tensor,
    permutation: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute a row and column reordering for a weight matrix.

    ``"spectral"``
        Sort the rows by their projection onto the leading left singular
        vector and the columns by their projection onto the leading right
        singular vector. Rows that behave alike end up next to each other,
        so a locally smooth surface can emerge.

    ``"greedy"``
        A cheap greedy ordering: start from the row with the largest norm
        and repeatedly append the row whose profile is closest to the one
        just appended. Quadratic, so only used for small layers.

    ``"none"``
        The identity.

    Args:
        weight:     The matrix to order, shape ``(out, in)``.
        permutation: One of ``"spectral"``, ``"greedy"``, ``"none"``.

    Returns:
        ``(row_perm, col_perm)``, both ``LongTensor`` of the right length.
    """
    out_features, in_features = weight.shape
    if permutation == "none":
        return (
            torch.arange(out_features, device=weight.device),
            torch.arange(in_features, device=weight.device),
        )

    if permutation == "greedy":
        row_perm = _greedy_order(weight)
        col_perm = _greedy_order(weight.T.contiguous())
        return row_perm, col_perm

    matrix = weight.to(torch.float64)
    try:
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        row_key = u[:, 0] * s[0]
        col_key = vh[0, :] * s[0]
    except Exception:
        row_key = matrix.norm(dim=1)
        col_key = matrix.norm(dim=0)
    row_perm = torch.argsort(row_key).to(weight.device)
    col_perm = torch.argsort(col_key).to(weight.device)
    return row_perm, col_perm


def _greedy_order(matrix: torch.Tensor) -> torch.Tensor:
    """
    Greedy similarity ordering of the rows of *matrix*.

    The first row is the one with the largest norm; each following row is
    the one most similar to the row just chosen.

    Args:
        matrix: The matrix whose rows are ordered, shape ``(n, m)``.

    Returns:
        A ``LongTensor`` of the row order.
    """
    n = matrix.shape[0]
    if n <= 2:
        return torch.arange(n, device=matrix.device)
    work = matrix.to(torch.float64)
    norms = work.norm(dim=1)
    first = int(torch.argmax(norms).item())
    order = [first]
    remaining = set(range(n)) - {first}
    current = work[first]
    while remaining:
        distances = torch.stack([(work[i] - current).pow(2).sum() for i in sorted(remaining)])
        nxt = sorted(remaining)[int(torch.argmin(distances).item())]
        order.append(nxt)
        remaining.discard(nxt)
        current = work[nxt]
    return torch.tensor(order, dtype=torch.long, device=matrix.device)


# ---------------------------------------------------------------------------
# Model-level utilities
# ---------------------------------------------------------------------------

def inject_spline(
    model: nn.Module,
    n_control_points: int = 16,
    basis: str = "eisenstein",
    target_modules: Optional[List[str]] = None,
    skip_layers: Optional[List[str]] = None,
    mode: str = "uniform",
    budget: Optional[float] = None,
    target_ratio: Optional[float] = None,
    auto_basis: bool = False,
    verbose: bool = False,
    min_control_points: int = 2,
    max_control_points: int = 64,
) -> Dict[str, str]:
    """
    Replace every ``nn.Linear`` in *model* with a :class:`SplineLinear`.

    Follows the same structural-surgery pattern as ``inject_lora``:

    1. Snapshot ``model.named_modules()`` before modification.
    2. Navigate to the parent of each ``nn.Linear`` via attribute traversal.
    3. Call ``setattr`` to swap the layer in-place.

    The model is mutated. Original ``nn.Linear`` weight tensors are
    discarded; only the new ``SplineLinear`` control points remain as
    trainable parameters for the replaced layers.

    **v2 — smart profiling.** With ``mode="budget"`` (or ``target_ratio``)
    the number of control points per layer is chosen so that the *whole*
    model keeps a given share of its dense parameter count: the budget is
    handed out in proportion to the square root of each layer's size, so
    big layers get more control points and small layers are not starved.
    With ``auto_basis=True`` each layer gets the basis that suits its
    shape: a small layer is cheapest with the eisenstein kernel, a large
    one is best served by the fully factored bspline, and a wide, flat
    layer by the gaussian kernel. Layers whose name matches
    ``skip_layers`` are left alone.

    Args:
        model:            The ``nn.Module`` to modify in-place.
        n_control_points: Control points per replaced layer (``"uniform"``
                          mode only).
        basis:            Basis function for every injected layer
                          (``"uniform"`` mode only).
        target_modules:   Only replace layers whose name contains one of
                          these strings.
        skip_layers:      Never replace layers whose name contains one of
                          these strings.
        mode:             ``"uniform"`` (v1 behaviour), ``"budget"`` or
                          ``"target_ratio"``.
        budget:           Share of the dense parameter count to keep, in
                          ``(0, 1]``. Same as ``target_ratio``.
        target_ratio:     Alias for ``budget``.
        auto_basis:       Choose the basis per layer from its shape.
        verbose:          Print the per-layer summary table.
        min_control_points: Lower bound for the per-layer control points.
        max_control_points: Upper bound for the per-layer control points.

    Returns:
        ``injection_map``: dict mapping each replaced module path to the
        string ``"spline"``. Compatible with the ``injection_map`` format
        from ``inject_lora``.

    Raises:
        ValueError: If ``mode`` is unknown, or neither ``budget`` nor
                    ``target_ratio`` is given in a budget mode.

    Example::

        >>> model = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 10))
        >>> imap = inject_spline(model, n_control_points=8)
        >>> list(imap.values())
        ['spline', 'spline']
    """
    if mode not in ("uniform", "budget", "target_ratio"):
        raise ValueError(f"unknown mode {mode!r}")
    ratio = budget if budget is not None else target_ratio
    if mode in ("budget", "target_ratio") and ratio is None:
        raise ValueError(f"mode={mode!r} needs budget or target_ratio")

    # Snapshot before mutation to avoid iterator invalidation.
    named = list(model.named_modules())
    injection_map: Dict[str, str] = {}

    candidates: List[Tuple[str, nn.Linear]] = []
    for name, module in named:
        if not isinstance(module, nn.Linear):
            continue
        if target_modules is not None and not any(t in name for t in target_modules):
            continue
        if skip_layers is not None and any(s in name for s in skip_layers):
            continue
        candidates.append((name, module))

    if not candidates:
        return injection_map

    if mode == "uniform":
        plan = {name: (n_control_points, basis) for name, _ in candidates}
    else:
        plan = _plan_control_points(
            candidates,
            float(ratio),
            auto_basis=auto_basis,
            min_control_points=min_control_points,
            max_control_points=max_control_points,
        )
        if verbose:
            print(format_injection_table(candidates, plan))

    for name, module in candidates:
        points, chosen_basis = plan[name]
        spline = SplineLinear(
            in_features=module.in_features,
            out_features=module.out_features,
            n_control_points=points,
            basis=chosen_basis,
            bias=module.bias is not None,
        )

        # Navigate to the parent and replace the child attribute.
        parts = name.split(".")
        parent: nn.Module = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], spline)

        injection_map[name] = "spline"

    return injection_map


def _plan_control_points(
    candidates: List[Tuple[str, nn.Linear]],
    ratio: float,
    auto_basis: bool = False,
    min_control_points: int = 2,
    max_control_points: int = 64,
) -> Dict[str, Tuple[int, str]]:
    """
    Choose control points and basis for each layer under a parameter budget.

    Args:
        candidates:        The ``(name, layer)`` pairs to plan for.
        ratio:             Share of the dense parameter count to keep.
        auto_basis:        Choose the basis from the layer's shape.
        min_control_points: Lower bound per layer.
        max_control_points: Upper bound per layer.

    Returns:
        ``{name: (n_control_points, basis)}``.
    """
    dense_total = 0
    for _, layer in candidates:
        dense_total += layer.in_features * layer.out_features
        if layer.bias is not None:
            dense_total += layer.out_features

    budget = max(1.0, ratio * dense_total)
    # The biases are unavoidable: they stay as they are, and the control
    # points share what is left of the budget.
    bias_total = sum(
        layer.out_features for _, layer in candidates if layer.bias is not None
    )
    control_budget = max(
        float(min_control_points * len(candidates)), budget - float(bias_total)
    )

    # Hand the control points out in proportion to sqrt(size): big layers
    # get more, but no layer is starved below the minimum.
    weights = [math.sqrt(layer.in_features * layer.out_features) for _, layer in candidates]
    weight_sum = sum(weights) or 1.0
    allocation = [control_budget * w / weight_sum for w in weights]

    plan: Dict[str, Tuple[int, str]] = {}
    for (name, layer), allowance in zip(candidates, allocation):
        points = int(round(allowance))
        points = max(min_control_points, min(max_control_points, points))
        chosen = _recommend_basis(layer) if auto_basis else "eisenstein"
        plan[name] = (points, chosen)
    return plan


def _recommend_basis(layer: nn.Linear) -> str:
    """
    Choose a basis for a layer from its shape.

    * Small layers: the eisenstein kernel is the cheapest and has the
      strongest locality.
    * Large, roughly square layers: the bspline basis stays factored, so
      the weight matrix is never materialised at all.
    * Wide, flat layers: the gaussian kernel, whose row/column separation
      keeps the kernel small.

    Args:
        layer: The layer to judge.

    Returns:
        One of ``"eisenstein"``, ``"bspline"``, ``"gaussian"``.
    """
    size = layer.in_features * layer.out_features
    ratio = max(layer.in_features, layer.out_features) / max(
        1, min(layer.in_features, layer.out_features)
    )
    if size <= 4096:
        return "eisenstein"
    if ratio <= 2:
        return "bspline"
    return "gaussian"


def format_injection_table(
    candidates: List[Tuple[str, nn.Linear]],
    plan: Dict[str, Tuple[int, str]],
) -> str:
    """
    Render the per-layer summary table of a planned injection.

    Args:
        candidates: The ``(name, layer)`` pairs.
        plan:        ``{name: (n_control_points, basis)}``.

    Returns:
        A printable table.
    """
    header = (
        f"{'layer':38s} {'shape':>14s} {'dense':>9s} {'spline':>8s} "
        f"{'ratio':>7s} {'basis':>10s}"
    )
    lines = [header, "-" * len(header)]
    total_dense = 0
    total_spline = 0
    for name, layer in candidates:
        points, basis = plan.get(name, (0, ""))
        dense = layer.in_features * layer.out_features
        if layer.bias is not None:
            dense += layer.out_features
        spline = points + (layer.out_features if layer.bias is not None else 0)
        total_dense += dense
        total_spline += spline
        lines.append(
            f"{name[:38]:38s} {f'{layer.in_features}x{layer.out_features}':>14s} "
            f"{dense:>9d} {spline:>8d} {dense / max(1, spline):>7.1f} {basis:>10s}"
        )
    lines.append("-" * len(header))
    lines.append(
        f"{'total':38s} {'':>14s} {total_dense:>9d} {total_spline:>8d} "
        f"{total_dense / max(1, total_spline):>7.1f}"
    )
    return "\n".join(lines)


def compression_ratio(model: nn.Module) -> Dict[str, object]:
    """
    Compute the compression achieved by :class:`SplineLinear` layers.

    For each ``SplineLinear``, computes:

    * **Dense equivalent** — ``out_features × in_features`` (+ bias).
    * **Actual spline params** — ``control_values`` (+ ``log_bandwidth``
      for Gaussian) (+ bias).

    Non-``SplineLinear`` parameters (batch-norm, embeddings, etc.)
    contribute equally to numerator and denominator (ratio = 1 for those).

    Args:
        model: An ``nn.Module`` that may contain :class:`SplineLinear`
               modules.

    Returns:
        ``equivalent_params / actual_params``. Values > 1 indicate
        compression. Returns ``1.0`` if the model has no parameters.

    Example::

        >>> layer = SplineLinear(512, 512, n_control_points=16, bias=False)
        >>> compression_ratio(layer)   # 262144 / 16 = 16384.0
        16384.0
    """
    equivalent_total = 0
    actual_total = 0
    n_spline_layers = 0
    n_dense_layers = 0

    # Track fully-qualified parameter names handled inside SplineLinear
    # modules to avoid double-counting when sweeping model.named_parameters().
    accounted: Set[str] = set()

    for mod_name, module in model.named_modules():
        if isinstance(module, SplineLinear):
            n_spline_layers += 1

            # Dense equivalent: full matrix + optional bias.
            dense = module.out_features * module.in_features
            if module.bias is not None:
                dense += module.out_features
            equivalent_total += dense

            # Actual: control_values (+ log_bandwidth for gaussian) (+ bias).
            actual = module.control_values.numel()
            if module.basis == "gaussian":
                actual += module.log_bandwidth.numel()
            if module.bias is not None:
                actual += module.bias.numel()
            actual_total += actual

            # Mark all parameters inside this SplineLinear as handled.
            prefix = f"{mod_name}." if mod_name else ""
            for pname, _ in module.named_parameters():
                accounted.add(f"{prefix}{pname}")

        elif isinstance(module, nn.Linear):
            n_dense_layers += 1

    # Non-SplineLinear parameters count at face value (no compression).
    for pname, param in model.named_parameters():
        if pname not in accounted:
            n = param.numel()
            equivalent_total += n
            actual_total += n

    ratio = (
        float(equivalent_total) / float(actual_total)
        if actual_total > 0
        else 1.0
    )

    return {
        "original_params": equivalent_total,
        "spline_params": actual_total,
        "ratio": ratio,
        "n_spline_layers": n_spline_layers,
        "n_dense_layers": n_dense_layers,
    }
