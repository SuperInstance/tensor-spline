"""SuperInstance mesh registration for tensor-spline."""

from typing import Protocol


class MeshRegistry(Protocol):
    """The subset of the SuperInstance mesh registry that tensor-spline uses."""

    def register(self, kind: str, name: str, value: object) -> None:
        """Register ``value`` under ``kind``/``name``."""
        ...


def register_tensor_spline(registry: MeshRegistry) -> None:
    """Register tensor-spline capabilities with the mesh."""
    from tensor_spline.low_rank import LowRankLinear
    from tensor_spline.spline import SplineLinear

    registry.register("compressors", "spline-linear", SplineLinear)
    registry.register("compressors", "low-rank", LowRankLinear)

    # Utility functions
    from tensor_spline.low_rank import recommend_variant
    from tensor_spline.spline import compression_ratio, inject_spline
    registry.register("compressors", "inject", lambda: inject_spline)
    registry.register("compressors", "measure", lambda: compression_ratio)
    registry.register("compressors", "recommend", lambda: recommend_variant)
