"""
Spline-LoRA: an adapter form of the spline layer.

The point of an adapter is that it does not have to explain the weight
matrix it is attached to. A spline layer *trained from scratch* learns
the order of its own weights, because training makes the order. A spline
layer *fitted afterwards* to a trained dense matrix usually cannot: the
rows and columns of a trained layer are in no order (see
``docs/SHAPES.md``).

So the adapter form splits the two jobs apart:

* the frozen base weight ``W₀`` keeps whatever structure it has;
* the trainable update is a spline, ``Δ``, parameterised by a handful of
  control points.

::

    W = W₀ + scale · Δ(x),     scale = alpha / n_control_points

``Δ`` starts at exactly zero, so the adapted model is bit-for-bit the base
model before the first optimizer step. ``merge_and_unload()`` bakes the
update into the base layer, giving a plain ``nn.Linear`` with zero
inference overhead.

Public API
----------
SplineLoRALinear      A frozen ``nn.Linear`` plus a spline update.
inject_spline_lora    Wrap the matching layers of a model (PyTorch or
                      Hugging Face) in ``SplineLoRALinear``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .spline import SplineLinear


class SplineLoRALinear(nn.Module):
    """
    A frozen ``nn.Linear`` plus a trainable spline update.

    Args:
        base:             The frozen base layer. Its weights are kept as
                          they are and never receive gradients.
        n_control_points: Number of control points in the update.
        basis:            Basis of the update: ``"eisenstein"``,
                          ``"bspline"`` or ``"gaussian"``.
        alpha:            Scaling of the update. The effective scale is
                          ``alpha / n_control_points``.
        bias:             Whether the merged layer keeps a bias. Defaults
                          to the base layer's setting.

    Raises:
        TypeError: If *base* is not an ``nn.Linear``.

    Example::

        >>> base = torch.nn.Linear(64, 64)
        >>> adapter = SplineLoRALinear(base, n_control_points=8)
        >>> x = torch.randn(2, 64)
        >>> torch.allclose(adapter(x), base(x))   # the update starts at zero
        True
    """

    def __init__(
        self,
        base: nn.Linear,
        n_control_points: int = 16,
        basis: str = "eisenstein",
        alpha: float = 16.0,
        bias: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"expected an nn.Linear, got {type(base).__name__}")

        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        self.n_control_points = n_control_points
        self.basis = basis
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, n_control_points)
        self.use_bias = base.bias is not None if bias is None else bool(bias)

        self.delta = SplineLinear(
            in_features=base.in_features,
            out_features=base.out_features,
            n_control_points=n_control_points,
            basis=basis,
            bias=False,
        )
        # The update starts at exactly zero, so the adapted model is the
        # base model until the first optimizer step.
        with torch.no_grad():
            self.delta.control_values.zero_()
            if basis == "gaussian":
                self.delta.log_bandwidth.zero_()

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the base layer and add the spline update.

        Args:
            x: Input tensor of shape ``(*, in_features)``.

        Returns:
            Output tensor of shape ``(*, out_features)``.
        """
        y = F.linear(x, self.base.weight, self.base.bias if self.use_bias else None)
        return y + self.scale * self.delta(x)

    # ------------------------------------------------------------------
    # Merging
    # ------------------------------------------------------------------

    def merged_weight(self) -> torch.Tensor:
        """
        The merged weight matrix ``W₀ + scale · Δ``.

        Returns:
            Tensor of shape ``(out_features, in_features)``.
        """
        with torch.no_grad():
            weight = self.base.weight.detach().clone()
            update = self.delta._materialize()
            return weight + self.scale * update

    def merge_and_unload(self) -> nn.Linear:
        """
        Bake the update into the base layer and return it.

        The returned ``nn.Linear`` has the merged weights and no spline
        parameters left, so it costs exactly what a dense layer costs at
        inference.

        Returns:
            The merged ``nn.Linear``.
        """
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.use_bias,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.merged_weight())
            if self.use_bias and self.base.bias is not None:
                merged.bias.copy_(self.base.bias.detach())
        return merged

    # ------------------------------------------------------------------
    # Accounting
    # ------------------------------------------------------------------

    def num_trainable_params(self) -> int:
        """Parameters that receive gradients (the spline update only)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_equivalent_dense_params(self) -> int:
        """Parameters the dense update this adapter replaces would need."""
        n = self.base.in_features * self.base.out_features
        if self.use_bias:
            n += self.base.out_features
        return n

    def compression_ratio(self) -> float:
        """
        How much smaller the adapter is than the dense update it replaces.

        Returns:
            ``dense_update_params / adapter_params``.
        """
        return float(self.num_equivalent_dense_params()) / float(
            max(1, self.num_trainable_params())
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.base.in_features}, "
            f"out_features={self.base.out_features}, "
            f"n_control_points={self.n_control_points}, "
            f"basis='{self.basis}', "
            f"alpha={self.alpha}, "
            f"scale={self.scale:.4g}"
        )


@dataclass
class LoRAInjectionReport:
    """
    What ``inject_spline_lora`` did.

    The report behaves like the ``injection_map`` dict returned by
    ``inject_spline`` (it supports ``[]``, ``items()``, ``keys()``,
    ``values()`` and iteration over the names), and additionally carries
    the adapter modules and a printable summary.

    Attributes:
        injection_map: ``{module path: "spline_lora"}``.
        adapters:      ``{module path: SplineLoRALinear}``.
        skipped:       The layers that were considered but left alone.
    """

    injection_map: Dict[str, str] = field(default_factory=dict)
    adapters: Dict[str, SplineLoRALinear] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)

    def __getitem__(self, key: str) -> str:
        return self.injection_map[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.injection_map)

    def __len__(self) -> int:
        return len(self.injection_map)

    def __contains__(self, key: object) -> bool:
        return key in self.injection_map

    def keys(self) -> Iterable[str]:  # type: ignore[override]
        return self.injection_map.keys()

    def values(self) -> Iterable[str]:  # type: ignore[override]
        return self.injection_map.values()

    def items(self) -> Iterable[Tuple[str, str]]:  # type: ignore[override]
        return self.injection_map.items()

    def summary(self) -> str:
        """A one-line-per-layer summary of the injection."""
        lines = [f"{'layer':40s} {'shape':>14s} {'adapter params':>14s} {'ratio':>8s}"]
        lines.append("-" * len(lines[0]))
        for name, adapter in self.adapters.items():
            dense = adapter.num_equivalent_dense_params()
            trainable = adapter.num_trainable_params()
            lines.append(
                f"{name[:40]:40s} "
                f"{f'{adapter.base.in_features}x{adapter.base.out_features}':>14s} "
                f"{trainable:>14d} {dense / max(1, trainable):>8.1f}"
            )
        return "\n".join(lines)


def inject_spline_lora(
    model: nn.Module,
    target_modules: Optional[List[str]] = None,
    n_control_points: int = 16,
    alpha: float = 16.0,
    basis: str = "eisenstein",
    skip_layers: Optional[List[str]] = None,
) -> LoRAInjectionReport:
    """
    Wrap the matching ``nn.Linear`` layers of *model* in a spline adapter.

    Works with plain PyTorch models and with Hugging Face models: a layer
    is replaced when the last component of its name matches one of
    ``target_modules`` (the usual ``"q_proj"`` / ``"v_proj"`` names), or —
    when ``target_modules`` is None — when it is an ``nn.Linear`` at all.
    The base weight stays frozen; only the spline update is trained.

    Args:
        model:            The model to modify in place.
        target_modules:  Names of the layers to adapt. ``None`` adapts
                          every ``nn.Linear``.
        n_control_points: Control points per adapter.
        alpha:            Scaling of the update.
        basis:            Basis of the update.
        skip_layers:      Never adapt layers whose name contains one of
                          these strings.

    Returns:
        A :class:`LoRAInjectionReport`.

    Example::

        >>> model = torch.nn.Sequential(torch.nn.Linear(8, 8))
        >>> report = inject_spline_lora(model, target_modules=["0"])
        >>> list(report.injection_map.values())
        ['spline_lora']
    """
    report = LoRAInjectionReport()
    named = list(model.named_modules())

    for name, module in named:
        if not isinstance(module, nn.Linear):
            continue
        if skip_layers is not None and any(s in name for s in skip_layers):
            report.skipped.append(name)
            continue
        if target_modules is not None:
            leaf = name.split(".")[-1]
            if not (leaf in target_modules or any(t in name for t in target_modules)):
                continue

        adapter = SplineLoRALinear(
            module,
            n_control_points=n_control_points,
            basis=basis,
            alpha=alpha,
        )

        parts = name.split(".")
        parent: nn.Module = model
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], adapter)

        report.injection_map[name] = "spline_lora"
        report.adapters[name] = adapter

    return report