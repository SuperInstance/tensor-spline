"""
tensor-spline — Compressed neural network layers.

Novel weight parameterization using Eisenstein lattice control points,
plus standard low-rank factorization. Language-agnostic, framework-agnostic.

Layers:
  SplineLinear: weights interpolated from hex lattice control points
  LowRankLinear: learned U@V factorization
  HierarchicalSplineLinear: multi-scale coarse+fine interpolation
  SplineLoRALinear: a frozen nn.Linear plus a trainable spline update

Utilities:
  inject_spline: replace nn.Linear with SplineLinear
  inject_low_rank: replace nn.Linear with LowRankLinear
  inject_spline_lora: wrap nn.Linear layers in a spline adapter
  recommend_variant: task-aware compression selection

The core package depends on torch alone. numpy and scipy are needed only
by the optional tensor_spline.spline_nd module (extra: nd), and matplotlib
only by SplineLinear.plot_surface (extra: plot).
"""

from .hierarchical_spline import (
    HierarchicalSplineClassifier,
    HierarchicalSplineLinear,
    inject_hierarchical_spline,
)
from .low_rank import (
    VARIANT_GUIDE,
    LowRankClassifier,
    LowRankLinear,
    inject_low_rank,
    recommend_variant,
)
from .spline import EisensteinLattice, SplineLinear, compression_ratio, inject_spline
from .spline_conv import SplineConv2d
from .spline_embedding import SplineEmbedding
from .spline_lora import LoRAInjectionReport, SplineLoRALinear, inject_spline_lora

__all__ = [
    "SplineLinear",
    "EisensteinLattice",
    "inject_spline",
    "compression_ratio",
    "LowRankLinear",
    "LowRankClassifier",
    "inject_low_rank",
    "recommend_variant",
    "VARIANT_GUIDE",
    "HierarchicalSplineLinear",
    "HierarchicalSplineClassifier",
    "inject_hierarchical_spline",
    "SplineLoRALinear",
    "inject_spline_lora",
    "LoRAInjectionReport",
    "SplineConv2d",
    "SplineEmbedding",
    "__version__",
]

try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _distribution_version

    __version__ = _distribution_version("tensor-spline")
except PackageNotFoundError:  # pragma: no cover - not installed from a wheel
    # Running from a source tree with no distribution metadata. The release
    # version lives in pyproject.toml; tests/test_version.py checks that the
    # installed metadata and this module agree, so a forgotten bump cannot
    # ship.
    __version__ = "0+unknown"

# Auto-register with mesh if plato-core is installed
try:
    from plato_core.registry import registry

    from tensor_spline.mesh import register_tensor_spline
    register_tensor_spline(registry)
except ImportError:
    pass  # Standalone mode
