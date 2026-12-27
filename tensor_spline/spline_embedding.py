"""
Spline-parameterised embedding table.

:class:`SplineEmbedding` is a drop-in replacement for
``torch.nn.Embedding`` whose rows are not stored: every embedding row
is the interpolation of a small set of control values along the embedding
dimension.

The memory win is direct::

    dense:    num_embeddings * embedding_dim      numbers
    spline:   num_embeddings * n_control_points   numbers

**Schemes**

The embedding dimension is treated as one continuous axis. Dimension
``d`` sits at the coordinate ``t_d = linspace(-1, 1, embedding_dim)[d]``.

``"eisenstein"``
    The axis is laid along the x-axis of the plane and the control points
    are the 2-D Eisenstein lattice positions ``L_k``, exactly the lattice
    ``tensor_spline.spline.SplineLinear`` uses. The row value is the
    normalised inverse-distance-squared interpolation

        row[d] = SUM_k c_k * w_k(t_d) / SUM_k w_k(t_d),
        w_k(t) = 1 / (||p_d - L_k||^2 + eps),  p_d = (t_d, 0)

``"gaussian"``
    The same lattice positions with a Gaussian radial basis and a
    learned bandwidth, again the rule ``SplineLinear`` uses.

``"bspline"``
    The control values sit on a one-dimensional knot grid spanning the
    axis and are interpolated with the bicubic rule of
    ``F.grid_sample``, i.e. the same cubic rule ``SplineLinear`` uses
    for its bspline basis, restricted to one axis.

Public API
----------
SplineEmbedding   ``nn.Embedding`` replacement with control values.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spline import EisensteinLattice


class SplineEmbedding(nn.Module):
    """Embedding table whose rows are spline-interpolated.

    Each token owns ``n_control_points`` control values. The embedding
    row for a token is the interpolation of those values over the
    embedding dimension, so a table of ``num_embeddings`` tokens of width
    ``embedding_dim`` costs ``num_embeddings * n_control_points``
    parameters instead of ``num_embeddings * embedding_dim``.

    Args:
        num_embeddings:   Number of rows in the table.
        embedding_dim:    Width of each row.
        n_control_points: Control values per row. Defaults to 16.
        basis:            ``"eisenstein"``, ``"gaussian"`` or
                          ``"bspline"``; see the module docstring for
                          the scheme of each.
        init_values:      Optional dense table of shape
                          ``(num_embeddings, embedding_dim)``. When given,
                          the control values are the least-squares
                          projection of this table onto the basis, so the
                          layer starts as the closest spline fit of the
                          dense table. This is the deterministic path
                          used by :meth:`from_dense`.
        seed:             Seed of the private random generator used to
                          initialise the control values when *init_values*
                          is not given. The generator is local to the
                          layer, so the global RNG state is never touched
                          and two layers built with the same seed always
                          start from identical weights. Defaults to 0.

    Raises:
        ValueError: If a size argument is invalid or *basis* is
            unsupported.
        TypeError: If *init_values* is not a tensor.

    Example::

        >>> layer = SplineEmbedding(10000, 256, n_control_points=16)
        >>> layer(torch.tensor([0, 7])).shape
        torch.Size([2, 256])
        >>> layer.num_trainable_params()
        160000
    """

    _VALID_BASES: frozenset = frozenset({"eisenstein", "gaussian", "bspline"})

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        n_control_points: int = 16,
        basis: str = "eisenstein",
        init_values: Optional[torch.Tensor] = None,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()

        if not isinstance(num_embeddings, int) or isinstance(num_embeddings, bool):
            raise ValueError(
                f"num_embeddings must be an int, got {num_embeddings!r}"
            )
        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool):
            raise ValueError(
                f"embedding_dim must be an int, got {embedding_dim!r}"
            )
        if num_embeddings < 1:
            raise ValueError(
                f"num_embeddings must be >= 1, got {num_embeddings}"
            )
        if embedding_dim < 1:
            raise ValueError(
                f"embedding_dim must be >= 1, got {embedding_dim}"
            )
        if not isinstance(n_control_points, int) or isinstance(
            n_control_points, bool
        ):
            raise ValueError(
                f"n_control_points must be an int, got {n_control_points!r}"
            )
        if n_control_points < 1:
            raise ValueError(
                f"n_control_points must be >= 1, got {n_control_points}"
            )
        if basis not in self._VALID_BASES:
            raise ValueError(
                f"basis must be one of {set(self._VALID_BASES)}, "
                f"got '{basis!r}'"
            )

        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.n_control_points = n_control_points
        self.basis = basis

        # ---- Basis-specific setup ------------------------------------
        # Built before the control values, because a dense table can be
        # projected onto the basis.
        axis = torch.linspace(-1.0, 1.0, embedding_dim)

        if basis in ("eisenstein", "gaussian"):
            lattice = EisensteinLattice(n_control_points)
            self.register_buffer("_lattice_pos", lattice.positions())
            # The axis is laid along x; y is pinned to zero.
            axis_points = torch.stack(
                [axis, torch.zeros_like(axis)], dim=1
            )  # (embedding_dim, 2)
            self.register_buffer(
                "_axis_points", axis_points, persistent=False
            )
            if basis == "eisenstein":
                basis_matrix = self._eisenstein_basis()
                self.register_buffer(
                    "_basis", basis_matrix, persistent=False
                )
            else:
                # log_bandwidth: exp(0) = 1 at init; trained with the row.
                self.log_bandwidth = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer(
                "_basis", self._bspline_basis(axis), persistent=False
            )

        # ---- Control values -------------------------------------------
        bound = 1.0 / math.sqrt(n_control_points)
        if init_values is None:
            generator = torch.Generator()
            generator.manual_seed(int(seed))
            values = torch.empty(
                (num_embeddings, n_control_points), dtype=torch.float32
            ).uniform_(-bound, bound, generator=generator)
        else:
            values = self._project(init_values)
        self.control_values = nn.Parameter(values)

    # ------------------------------------------------------------------
    # Basis construction
    # ------------------------------------------------------------------

    def _dist_sq(self) -> torch.Tensor:
        """Squared distance from each axis point to each control point.

        Returns:
            Float tensor of shape ``(embedding_dim, n_control_points)``.
        """
        diff = self._axis_points[:, None, :] - self._lattice_pos[None, :, :]
        return (diff ** 2).sum(dim=2)

    def _eisenstein_basis(self) -> torch.Tensor:
        """Normalised inverse-distance-squared basis over the lattice.

        Returns:
            Float tensor of shape ``(embedding_dim, n_control_points)``
            whose rows sum to one.
        """
        weights = 1.0 / (self._dist_sq() + 1e-6)
        return weights / weights.sum(dim=1, keepdim=True)

    def _bspline_basis(self, coords: torch.Tensor) -> torch.Tensor:
        """Bicubic interpolation weights along one axis.

        This is the one-dimensional restriction of the bicubic rule
        ``SplineLinear`` uses for its bspline basis: the knot values are
        sampled with ``F.grid_sample(mode="bicubic")``, which is read off
        here by sampling a diagonal indicator grid along one axis.

        Args:
            coords: Axis coordinates, shape ``(embedding_dim,)``.

        Returns:
            Float tensor of shape ``(embedding_dim, n_control_points)``
            whose rows sum to one.
        """
        n_cp = self.n_control_points
        if n_cp == 1:
            # A single knot cannot carry a bicubic stencil; the rule
            # degenerates to the constant row.
            return torch.ones(coords.shape[0], 1, dtype=coords.dtype)
        knots = torch.eye(n_cp, dtype=coords.dtype).reshape(1, n_cp, n_cp, 1)
        where = torch.stack(
            [torch.zeros_like(coords), coords], dim=1
        ).reshape(1, -1, 1, 2)
        sampled = F.grid_sample(
            knots, where, mode="bicubic", padding_mode="border", align_corners=True
        )
        return sampled[0, :, :, 0].T.contiguous()

    def _basis_matrix(self) -> torch.Tensor:
        """The interpolation basis of the embedding axis.

        Returns:
            Float tensor of shape ``(embedding_dim, n_control_points)``.
            Rows sum to one, so the row of a constant control vector is
            that constant.
        """
        if self.basis == "gaussian":
            sigma = self.log_bandwidth.exp().clamp(min=1e-3)
            weights = torch.exp(self._dist_sq() * (-1.0 / (2.0 * sigma ** 2)))
            return weights / (weights.sum(dim=1, keepdim=True) + 1e-8)
        return self._basis

    # ------------------------------------------------------------------
    # Deterministic construction from a dense table
    # ------------------------------------------------------------------

    def _project(self, init_values: torch.Tensor) -> torch.Tensor:
        """Least-squares projection of a dense table onto the basis.

        Args:
            init_values: Dense table of shape ``(num_embeddings,
                embedding_dim)``.

        Returns:
            Float tensor of shape ``(num_embeddings, n_control_points)``
            holding the closest control values in the least-squares
            sense.

        Raises:
            TypeError: If *init_values* is not a tensor.
            ValueError: If *init_values* has the wrong shape.
        """
        if not isinstance(init_values, torch.Tensor):
            raise TypeError(
                f"init_values must be a torch.Tensor, got "
                f"{type(init_values).__name__}"
            )
        if tuple(init_values.shape) != (
            self.num_embeddings,
            self.embedding_dim,
        ):
            raise ValueError(
                f"init_values must have shape "
                f"({self.num_embeddings}, {self.embedding_dim}), got "
                f"{tuple(init_values.shape)}"
            )
        table = init_values.detach().to(dtype=torch.float32)
        basis = self._basis_matrix()
        solution = torch.linalg.pinv(basis) @ table.T  # (n_cp, num_embeddings)
        return solution.T.contiguous()

    @classmethod
    def from_dense(
        cls,
        dense: Union[torch.Tensor, nn.Embedding],
        n_control_points: int = 16,
        basis: str = "eisenstein",
        *,
        seed: int = 0,
    ) -> "SplineEmbedding":
        """Build a spline embedding from a dense table.

        The control values are the least-squares projection of *dense*
        onto the interpolation basis, so the layer starts as the closest
        spline fit of the dense table.

        Args:
            dense:           A tensor of shape ``(num_embeddings,
                              embedding_dim)``, or an ``nn.Embedding``
                              whose weight is used.
            n_control_points: Control values per row.
            basis:           ``"eisenstein"``, ``"gaussian"`` or
                              ``"bspline"``.
            seed:            Seed of the private random generator; unused
                              when the table is dense, but kept for a
                              uniform signature.

        Returns:
            A new :class:`SplineEmbedding`.

        Raises:
            TypeError: If *dense* is neither a tensor nor an
                ``nn.Embedding``.
            ValueError: If *dense* is not a 2-D table.
        """
        if isinstance(dense, nn.Embedding):
            table = dense.weight
        elif isinstance(dense, torch.Tensor):
            table = dense
        else:
            raise TypeError(
                f"dense must be a torch.Tensor or nn.Embedding, got "
                f"{type(dense).__name__}"
            )
        if table.dim() != 2:
            raise ValueError(
                f"dense must be a 2-D table, got {table.dim()} dims"
            )
        return cls(
            num_embeddings=int(table.shape[0]),
            embedding_dim=int(table.shape[1]),
            n_control_points=n_control_points,
            basis=basis,
            init_values=table,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Look up the interpolated embedding rows.

        Args:
            indices: Long tensor of token indices, any shape.

        Returns:
            Tensor of shape ``(*indices.shape, embedding_dim)``.

        Raises:
            TypeError: If *indices* is not an integer tensor.
            IndexError: If an index is out of range for the table.
        """
        if not isinstance(indices, torch.Tensor):
            raise TypeError(
                f"indices must be a torch.Tensor, got "
                f"{type(indices).__name__}"
            )
        if indices.dtype not in (torch.long, torch.int, torch.int32):
            raise TypeError(
                f"indices must be an integer tensor, got {indices.dtype}"
            )
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= self.num_embeddings
        ):
            raise IndexError(
                f"index out of range in self: the table holds "
                f"{self.num_embeddings} rows"
            )
        rows = self.control_values[indices.to(torch.long)]
        return rows @ self._basis_matrix().t()

    def to_dense(self) -> nn.Embedding:
        """Return an equivalent ``nn.Embedding`` with the same values.

        The returned module is a standalone copy of the materialised
        table; gradients do not flow back into this layer from it.

        Returns:
            A fresh ``torch.nn.Embedding`` holding the same rows.
        """
        with torch.no_grad():
            table = self._materialize().detach().clone()
        dense = nn.Embedding(self.num_embeddings, self.embedding_dim)
        with torch.no_grad():
            dense.weight.copy_(table)
        return dense

    def _materialize(self) -> torch.Tensor:
        """Build the dense table from the control values.

        Returns:
            Float tensor of shape ``(num_embeddings, embedding_dim)``.
        """
        return self.control_values @ self._basis_matrix().t()

    def num_trainable_params(self) -> int:
        """Total number of parameters that receive gradients."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_equivalent_dense_params(self) -> int:
        """Parameters that an equivalent ``nn.Embedding`` would use."""
        return self.num_embeddings * self.embedding_dim

    def compression_ratio(self) -> float:
        """Compression ratio for this layer versus an equivalent ``nn.Embedding``.

        Returns:
            ``dense_equivalent_params / actual_trainable_params``. A
            value of 16 means the table uses 16x fewer parameters than a
            dense table of the same shape.
        """
        actual = self.num_trainable_params()
        dense = self.num_equivalent_dense_params()
        return float(dense) / float(max(actual, 1))

    def extra_repr(self) -> str:
        return (
            f"{self.num_embeddings}, {self.embedding_dim}, "
            f"n_control_points={self.n_control_points}, "
            f"basis='{self.basis}'"
        )
