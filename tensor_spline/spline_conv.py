"""
Spline-parameterised 2-D convolution.

:class:`SplineConv2d` is a drop-in replacement for ``torch.nn.Conv2d``
whose kernel weights are not free parameters: every kernel element is the
interpolation of a small set of control values sitting on a 2-D Eisenstein
(hexagonal) lattice. The interpolation rules are the ones
``tensor_spline.spline.SplineLinear`` uses, so the two layer families
agree in spirit:

.. code-block:: text

    K[o, i, y, x] = SUM_k c[o, i, k] * w_k(p) / SUM_k w_k(p)

with ``w_k(p) = 1 / (||p - L_k||^2 + eps)`` for the ``"eisenstein"``
basis and ``w_k(p) = exp(-||p - L_k||^2 / 2 sigma^2)`` for the
``"gaussian"`` basis. The control values are the only weight-like
parameters; gradients reach them through the interpolation on every
forward pass.

Public API
----------
SplineConv2d   ``nn.Conv2d`` replacement with lattice control points.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spline import EisensteinLattice

_Pair = Tuple[int, int]


def _as_pair(
    value: Union[int, Sequence[int]],
    name: str,
    minimum: int = 1,
) -> _Pair:
    """Normalise *value* to a ``(first, second)`` pair of integers.

    Args:
        value:   An int, or a two-element sequence of ints.
        name:    Parameter name, used in error messages.
        minimum: Smallest legal value for each component.

    Returns:
        The normalised ``(first, second)`` pair.

    Raises:
        ValueError: If *value* is not an int or a two-element sequence of
            ints, or if a component is below *minimum*.
    """
    if isinstance(value, bool) or not isinstance(value, (int, tuple, list)):
        raise ValueError(
            f"{name} must be an int or a pair of ints, got {value!r}"
        )
    if isinstance(value, int):
        pair = (int(value), int(value))
    else:
        if len(value) != 2:
            raise ValueError(
                f"{name} must have exactly two entries, got {len(value)}"
            )
        pair = (int(value[0]), int(value[1]))
    if pair[0] < minimum or pair[1] < minimum:
        raise ValueError(
            f"{name} entries must be >= {minimum}, got {pair}"
        )
    return pair


def _resolve_padding(
    padding: Union[int, Sequence[int], str],
    stride: _Pair,
    kernel_size: _Pair,
    dilation: _Pair,
) -> Tuple[Union[int, _Pair, str], _Pair, Tuple[int, int, int, int]]:
    """Work out how a padding argument is applied.

    Args:
        padding: ``int``, a ``(pad_h, pad_w)`` pair, or one of the
            strings ``"same"`` / ``"valid"``.
        stride:  The convolution stride, needed because ``"same"`` is
            only defined for stride 1.
        kernel_size: The ``(kh, kw)`` kernel size, needed for
            ``"same"``.
        dilation: The ``(dh, dw)`` dilation, needed for ``"same"``.

    Returns:
        A triple ``(original, explicit_pair, same_ltrb)`` where
        *original* is the argument as it should be handed to
        ``nn.Conv2d``, *explicit_pair* is the symmetric padding used by
        ``F.conv2d`` (``"valid"`` becomes ``(0, 0)``) and
        *same_ltrb* is the asymmetric ``(left_w, right_w, left_h,
        right_h)`` padding that reproduces ``nn.Conv2d(padding="same")``.

    Raises:
        ValueError: If *padding* is not one of the supported forms, or if
            ``"same"`` is combined with a stride other than 1.
    """
    if isinstance(padding, str):
        name = padding.lower()
        if name == "valid":
            return "valid", (0, 0), (0, 0, 0, 0)
        if name == "same":
            if stride != (1, 1):
                raise ValueError(
                    "padding='same' is not supported for strided "
                    f"convolutions, got stride={stride}"
                )
            # Same convention as nn.Conv2d(padding="same"): the total
            # padding is split with the extra element on the far side.
            pad_h = dilation[0] * (kernel_size[0] - 1)
            pad_w = dilation[1] * (kernel_size[1] - 1)
            left_h = pad_h // 2
            left_w = pad_w // 2
            return "same", (0, 0), (
                left_w,
                pad_w - left_w,
                left_h,
                pad_h - left_h,
            )
        raise ValueError(
            f"padding must be an int, a pair of ints, 'same' or 'valid', "
            f"got {padding!r}"
        )
    return padding, _as_pair(padding, "padding", minimum=0), (0, 0, 0, 0)


class SplineConv2d(nn.Module):
    """Drop-in replacement for ``nn.Conv2d`` with spline kernel weights.

    The kernel of every ``(out_channel, in_channel)`` pair is a smooth
    function over the ``(kh, kw)`` spatial grid, evaluated from
    ``n_control_points`` control values placed on a 2-D Eisenstein
    (hexagonal) lattice. Only the control values are trainable; the
    kernel is materialised on every forward pass and handed to
    ``torch.nn.functional.conv2d``.

    **Honest parameter accounting**

    A dense ``nn.Conv2d`` of the same shape needs
    ``out_channels * (in_channels // groups) * kh * kw`` weights. This
    layer needs ``out_channels * (in_channels // groups) *
    n_control_points``. The default ``n_control_points`` is adaptive::

        n_control_points = min(16, max(4, (kh * kw) // 2))

    so a 3x3 kernel uses 4 control points against 9 dense weights, and a
    7x7 kernel uses 16 against 49. For *very small* kernels the spline
    kernel can have MORE parameters than the dense kernel - a 1x1 kernel
    uses 4 control points where a dense one needs a single weight. That
    is a real limitation of the parameterisation, not a rounding
    artefact: for tiny kernels use
    :class:`tensor_spline.low_rank.LowRankLinear``, or a plain dense
    layer, instead.

    **Bases**

    ``"eisenstein"``
        Normalised inverse-distance-squared weighting over the
        Eisenstein lattice, the same rule ``SplineLinear`` uses.

    ``"gaussian"``
        Gaussian radial-basis interpolation over the same lattice, with a
        learned log-bandwidth, again the same rule ``SplineLinear``
        uses.

    ``"bspline"`` is deliberately not offered here: the bicubic rule
    of ``SplineLinear`` interpolates a *weight matrix* laid out on a
    regular grid, which is a different object from a spatial kernel.

    Args:
        in_channels:      Input channels (same semantics as
                          ``nn.Conv2d``).
        out_channels:     Output channels.
        kernel_size:      Kernel size, an int or a ``(kh, kw)`` pair.
        n_control_points: Control values per ``(out_channel,
                          in_channel)`` pair. ``None`` (default) picks
                          the adaptive rule ``min(16, max(4, (kh*kw)//2))``.
        basis:            ``"eisenstein"`` or ``"gaussian"``.
        stride:           Stride, an int or a ``(sh, sw)`` pair.
        padding:          Padding, an int, a ``(ph, pw)`` pair, or one of
                          the strings ``"same"`` / ``"valid"``.
        dilation:         Dilation, an int or a ``(dh, dw)`` pair.
        groups:           Number of blocked connections. The kernel is
                          materialised per ``(out_channel, in_channel)``
                          pair of the *grouped* layout, i.e. per
                          ``(out_channel, in_channel // groups)`` pair.
        bias:             If True (default), add a learnable bias.
        seed:             Seed of the private random generator used to
                          initialise the control values. The generator
                          is local to the layer, so the global RNG state is
                          never touched and two layers built with the same
                          seed always start from identical weights.
                          Defaults to 0.

    Raises:
        ValueError: If a size argument is invalid, if *groups* does not
            divide the channel counts, if *basis* is unsupported, or if
            ``padding="same"`` is combined with a stride other than 1.

    Example::

        >>> layer = SplineConv2d(3, 8, 3)          # 4 control points
        >>> x = torch.randn(2, 3, 16, 16)
        >>> layer(x).shape
        torch.Size([2, 8, 14, 14])
        >>> layer.num_trainable_params()
        104
    """

    _VALID_BASES: frozenset = frozenset({"eisenstein", "gaussian"})

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Sequence[int]],
        n_control_points: Optional[int] = None,
        basis: str = "eisenstein",
        stride: Union[int, Sequence[int]] = 1,
        padding: Union[int, Sequence[int], str] = 0,
        dilation: Union[int, Sequence[int]] = 1,
        groups: int = 1,
        bias: bool = True,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()

        if not isinstance(in_channels, int) or isinstance(in_channels, bool):
            raise ValueError(
                f"in_channels must be an int, got {in_channels!r}"
            )
        if not isinstance(out_channels, int) or isinstance(out_channels, bool):
            raise ValueError(
                f"out_channels must be an int, got {out_channels!r}"
            )
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}")
        if out_channels < 1:
            raise ValueError(f"out_channels must be >= 1, got {out_channels}")

        kernel = _as_pair(kernel_size, "kernel_size", minimum=1)
        stride_pair = _as_pair(stride, "stride", minimum=1)
        dilation_pair = _as_pair(dilation, "dilation", minimum=1)

        if not isinstance(groups, int) or isinstance(groups, bool):
            raise ValueError(f"groups must be an int, got {groups!r}")
        if groups < 1:
            raise ValueError(f"groups must be >= 1, got {groups}")
        if in_channels % groups != 0:
            raise ValueError(
                f"in_channels ({in_channels}) must be divisible by "
                f"groups ({groups})"
            )
        if out_channels % groups != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by "
                f"groups ({groups})"
            )

        if basis not in self._VALID_BASES:
            raise ValueError(
                f"basis must be one of {set(self._VALID_BASES)}, "
                f"got '{basis!r}'"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel
        self.stride = stride_pair
        self.dilation = dilation_pair
        self.groups = groups
        self.basis = basis

        original_padding, explicit_padding, same_pad = _resolve_padding(
            padding, stride_pair, kernel, dilation_pair
        )
        self.padding = original_padding
        self._explicit_padding = explicit_padding
        self._same_padding = same_pad

        # ---- Control points -------------------------------------------
        if n_control_points is None:
            n_cp = min(16, max(4, (kernel[0] * kernel[1]) // 2))
        else:
            if not isinstance(n_control_points, int) or isinstance(
                n_control_points, bool
            ):
                raise ValueError(
                    f"n_control_points must be an int or None, "
                    f"got {n_control_points!r}"
                )
            if n_control_points < 1:
                raise ValueError(
                    f"n_control_points must be >= 1, got {n_control_points}"
                )
            n_cp = int(n_control_points)
        self.n_control_points = n_cp

        in_per_group = in_channels // groups
        shape = (out_channels, in_per_group, n_cp)
        bound = 1.0 / math.sqrt(n_cp)
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        self.control_values = nn.Parameter(
            torch.empty(shape, dtype=torch.float32).uniform_(
                -bound, bound, generator=generator
            )
        )

        # ---- Basis-specific setup ------------------------------------
        lattice = EisensteinLattice(n_cp)
        self.register_buffer("_lattice_pos", lattice.positions())  # (n_cp, 2)

        if basis == "gaussian":
            # log_bandwidth: exp(0) = 1 at init; trained with the kernel.
            self.log_bandwidth = nn.Parameter(torch.zeros(1))

        # Squared distance from each grid coordinate to each lattice
        # coordinate, along one axis. The joint squared distance of a
        # grid point to a control point is the sum of the two, exactly as
        # in SplineLinear.
        row_coords = torch.linspace(-1.0, 1.0, kernel[0])   # height axis
        col_coords = torch.linspace(-1.0, 1.0, kernel[1])   # width axis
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

        # ---- Optional bias --------------------------------------------
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter("bias", None)

    # ------------------------------------------------------------------
    # Weight materialisation
    # ------------------------------------------------------------------

    def _materialize(self) -> torch.Tensor:
        """Build the full conv kernel from the control values.

        Returns:
            Float tensor of shape ``(out_channels, in_channels //
            groups, kh, kw)`` on the device of ``control_values``.
        """
        dist_sq = (
            self._row_dist_sq[:, None, :] + self._col_dist_sq[None, :, :]
        )  # (kh, kw, n_cp)

        if self.basis == "eisenstein":
            weights = 1.0 / (dist_sq + 1e-6)
            weights = weights / weights.sum(dim=-1, keepdim=True)
        else:
            sigma = self.log_bandwidth.exp().clamp(min=1e-3)
            weights = torch.exp(dist_sq * (-1.0 / (2.0 * sigma ** 2)))
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

        weights = weights.reshape(-1, self.n_control_points)  # (kh*kw, n_cp)
        kernel = torch.einsum("gn,oik->oig", weights, self.control_values)
        kh, kw = self.kernel_size
        return kernel.reshape(
            self.out_channels, self.in_channels // self.groups, kh, kw
        )

    # ------------------------------------------------------------------
    # nn.Module interface
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the spline convolution.

        Args:
            x: Input tensor of shape ``(N, C_in, H, W)``.

        Returns:
            Output tensor of shape ``(N, C_out, H_out, W_out)`` with the
            usual stride / padding / dilation / groups semantics of
            ``nn.Conv2d``.

        Raises:
            ValueError: If *x* is not a 4-D tensor, or if its channel
                count does not match ``in_channels``.
        """
        if x.dim() != 4:
            raise ValueError(
                f"expected a 4-D (N, C, H, W) input, got {x.dim()} dims"
            )
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, "
                f"got {x.shape[1]}"
            )

        weight = self._materialize()

        if self.padding == "same":
            left_w, right_w, left_h, right_h = self._same_padding
            x = F.pad(x, (left_w, right_w, left_h, right_h))
            return F.conv2d(
                x, weight, self.bias, self.stride, 0, self.dilation, self.groups
            )
        return F.conv2d(
            x,
            weight,
            self.bias,
            self.stride,
            self._explicit_padding,
            self.dilation,
            self.groups,
        )

    def to_dense(self) -> nn.Conv2d:
        """Return an equivalent ``nn.Conv2d`` with the materialised kernel.

        The returned module has the same stride, padding, dilation and
        groups as this layer, and weights numerically equal to the
        materialised kernel. It is a standalone copy: gradients do not
        flow back into this layer from it.

        Returns:
            A fresh ``torch.nn.Conv2d`` holding the same function.
        """
        with torch.no_grad():
            weight = self._materialize().detach().clone()
            bias = (
                self.bias.detach().clone() if self.bias is not None else None
            )

        dense = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=self.bias is not None,
        )
        with torch.no_grad():
            dense.weight.copy_(weight)
            if bias is not None:
                dense.bias.copy_(bias)
        return dense

    def num_trainable_params(self) -> int:
        """Total number of parameters that receive gradients."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_equivalent_dense_params(self) -> int:
        """Parameters that an equivalent ``nn.Conv2d`` would use."""
        kh, kw = self.kernel_size
        n = self.out_channels * (self.in_channels // self.groups) * kh * kw
        if self.bias is not None:
            n += self.out_channels
        return n

    def compression_ratio(self) -> float:
        """Compression ratio for this layer versus an equivalent ``nn.Conv2d``.

        Returns:
            ``dense_equivalent_params / actual_trainable_params``. A value
            of 4 means the layer uses 4x fewer parameters than a dense
            convolution of the same shape. It can fall *below* 1.0 for
            very small kernels, where the spline parameterisation is
            genuinely more expensive than the dense one.
        """
        actual = self.num_trainable_params()
        dense = self.num_equivalent_dense_params()
        return float(dense) / float(max(actual, 1))

    def extra_repr(self) -> str:
        return (
            f"{self.in_channels}, {self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"n_control_points={self.n_control_points}, "
            f"basis='{self.basis}', "
            f"stride={self.stride}, padding={self.padding}, "
            f"dilation={self.dilation}, groups={self.groups}, "
            f"bias={self.bias is not None}"
        )
