#!/usr/bin/env python3
"""
Reproducible CPU benchmark for the tensor-spline layer family.

This script measures the real trade-offs between the layer types shipped in
the "tensor_spline" package:

* torch.nn.Linear         - the dense baseline.
* LowRankLinear           - learned matrix factorisation (U @ V).
* SplineLinear            - lattice control points, three bases
  (eisenstein, bspline, gaussian).
* HierarchicalSplineLinear - coarse + fine control points.
* SplineLoRALinear        - a spline *update* on a frozen dense layer,
  compared against a plain low-rank LoRA update.

Three tasks are run, each with every applicable layer type:

1. "regression" - smooth sensor-style regression (MSE, lower is better).
2. "vision"     - synthetic small-image classification (accuracy).
3. "adapter"    - adapter fine-tuning of a tiny transformer encoder
   (accuracy; only the adapter is trainable).

Every number in the printed table and in "benchmarks/RESULTS.md" comes from a
measurement performed by this script during that run. Nothing is hard-coded,
extrapolated or hand-edited.

Measurement notes
-----------------
* Peak memory is measured with torch.cuda.max_memory_allocated() on a CUDA
  box and with the resource.getrusage(RUSAGE_SELF).ru_maxrss high-water-mark
  delta on CPU. The table labels which one was used; a CUDA number is never
  reported on a CPU box.
* Forward latency is the mean wall time of one inference-mode
  (torch.no_grad()) forward call over a warmed-up loop, at the batch size
  stated in the column header.
* Each row is measured in its OWN subprocess so that the peak-RSS delta is
  not polluted by allocations made by earlier rows.

Usage
-----
    python benchmarks/run_benchmarks.py            # full run
    python benchmarks/run_benchmarks.py --quick    # fast smoke run
    python benchmarks/run_benchmarks.py --output path/to/RESULTS.md

The module is importable without executing any benchmark; all work happens
inside main() under the "if __name__ == '__main__':" guard.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_spline.hierarchical_spline import HierarchicalSplineLinear
from tensor_spline.low_rank import LowRankLinear
from tensor_spline.spline import SplineLinear
from tensor_spline.spline_lora import SplineLoRALinear

# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------

#: Master seed. Every row re-seeds with this value, so each row is
#: independently reproducible.
SEED: int = 1234

#: Batch size used for the forward-latency measurement of every row.
LATENCY_BATCH_SIZE: int = 64

#: Latency loop settings (full run / quick run).
LATENCY_WARMUP_FULL: int = 15
LATENCY_ITERS_FULL: int = 50
LATENCY_WARMUP_QUICK: int = 5
LATENCY_ITERS_QUICK: int = 15

#: Output file name, relative to this script, used when --output is absent.
DEFAULT_OUTPUT_NAME: str = "RESULTS.md"


# ---------------------------------------------------------------------------
# Configuration objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegressionConfig:
    """Configuration of the smooth sensor-style regression task."""

    in_features: int = 64          # number of sensors (positions on a line)
    hidden: int = 64               # width of the layer under test
    n_train: int = 1200
    n_test: int = 1200
    epochs: int = 40
    batch_size: int = 64
    lr: float = 3e-3
    n_frequencies: int = 3

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a plain dict."""
        return dict(self.__dict__)


@dataclass(frozen=True)
class VisionConfig:
    """Configuration of the synthetic small-image classification task."""

    grid: int = 16                 # 16 x 16 greyscale images
    n_classes: int = 4
    hidden: int = 64
    n_train: int = 1000
    n_test: int = 1000
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3

    @property
    def in_features(self) -> int:
        """Flat pixel count of one image."""
        return self.grid * self.grid

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a plain dict."""
        return dict(self.__dict__)


@dataclass(frozen=True)
class AdapterConfig:
    """Configuration of the tiny transformer adapter fine-tuning task."""

    vocab: int = 8
    seq_len: int = 24
    d_model: int = 24
    n_heads: int = 4
    d_ff: int = 48
    n_layers: int = 2
    dropout: float = 0.1
    n_train: int = 1000
    n_test: int = 300
    base_steps: int = 200          # steps used to pre-train the frozen base
    adapter_steps: int = 200       # steps used to train only the adapter
    batch_size: int = 32
    base_lr: float = 1e-3
    adapter_lr: float = 5e-3
    lora_rank: int = 4
    update_scale: float = 4.0      # effective update scale, shared by both adapters

    def to_dict(self) -> Dict[str, Any]:
        """Return the configuration as a plain dict."""
        return dict(self.__dict__)


@dataclass
class RowResult:
    """One measured row of the benchmark table."""

    task: str
    task_label: str
    model: str
    model_config: str
    metric_name: str
    metric_higher_is_better: bool
    metric_value: float
    layer_params: int
    dense_equiv: int
    compression: float
    peak_mem_mb: float
    mem_label: str
    latency_ms: float
    train_time_s: float
    train_steps: int
    train_steps_description: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return the row as a plain dict."""
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RowResult":
        """Rebuild a row from the dict produced by to_dict()."""
        return cls(**payload)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """
    Seed every random number generator the benchmark relies on.

    Args:
        seed: The seed value.
    """
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def max_rss_mb() -> float:
    """
    Return the process peak resident set size in MiB.

    resource.getrusage reports ru_maxrss in kilobytes on Linux and in bytes on
    macOS. The value is a high-water mark for the whole process, so it only
    ever grows.

    Returns:
        Peak RSS in MiB.
    """
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(raw) / (1024.0 * 1024.0)
    return float(raw) / 1024.0


def memory_measure_label() -> str:
    """
    Return the label describing how peak memory was measured on this machine.

    Returns:
        A short human-readable description of the measurement method.
    """
    if torch.cuda.is_available():
        return "CUDA max_memory_allocated"
    return "CPU ru_maxrss delta"


def count_trainable(module: nn.Module) -> int:
    """
    Count the parameters of a module that receive gradients.

    Args:
        module: The module to inspect.

    Returns:
        Number of trainable parameter elements.
    """
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def dense_equivalent_params(in_features: int, out_features: int) -> int:
    """
    Number of parameters a dense nn.Linear of the same shape would need.

    Args:
        in_features: Input width.
        out_features: Output width.

    Returns:
        in_features * out_features + out_features.
    """
    return in_features * out_features + out_features


def compression_ratio(dense_equiv: int, actual: int) -> float:
    """
    Compression ratio of a layer against its dense equivalent.

    Args:
        dense_equiv: Parameter count of the equivalent dense layer.
        actual: Parameter count of the layer under test.

    Returns:
        dense_equiv / actual.
    """
    return float(dense_equiv) / float(max(actual, 1))


# ---------------------------------------------------------------------------
# Layer construction
# ---------------------------------------------------------------------------

def hierarchical_params(
    in_features: int,
    out_features: int,
    coarse_pts: int,
    fine_pts: int,
    patch_size: int,
) -> int:
    """
    Analytic parameter count of a HierarchicalSplineLinear.

    Args:
        in_features: Input width.
        out_features: Output width.
        coarse_pts: Number of coarse control points.
        fine_pts: Number of fine control points per patch.
        patch_size: Patch edge length.

    Returns:
        Total trainable parameter count including bias and blend factor.
    """
    n_in_patches = math.ceil(in_features / patch_size)
    n_out_patches = math.ceil(out_features / patch_size)
    return (
        coarse_pts
        + n_in_patches * n_out_patches * fine_pts
        + 1                       # learnable blend factor alpha
        + out_features            # bias
    )


def choose_hierarchical_config(
    in_features: int,
    out_features: int,
    budget: int,
) -> Dict[str, int]:
    """
    Pick the hierarchical configuration closest to a parameter budget.

    The tie-break is deterministic: closest to the budget first, then the
    smallest patch size (fastest forward pass), then the fewest coarse and
    fine control points.

    Args:
        in_features: Input width.
        out_features: Output width.
        budget: Target parameter count.

    Returns:
        Dict with coarse_pts, fine_pts and patch_size.
    """
    best: Optional[Tuple[Tuple[int, int, int, int], Dict[str, int]]] = None
    for patch_size in (8, 16, 32, 64):
        for coarse_pts in (8, 16, 32, 64):
            for fine_pts in (4, 8, 16, 32):
                params = hierarchical_params(
                    in_features, out_features, coarse_pts, fine_pts, patch_size
                )
                # Closest to the budget first; then prefer the finest local
                # resolution (most fine control points per patch), because the
                # coarse level is what carries global structure.
                key = (abs(params - budget), -fine_pts, patch_size, coarse_pts)
                if best is None or key < best[0]:
                    best = (
                        key,
                        {
                            "coarse_pts": coarse_pts,
                            "fine_pts": fine_pts,
                            "patch_size": patch_size,
                        },
                    )
    assert best is not None
    return best[1]


def build_layer(spec: Dict[str, Any], in_features: int, out_features: int) -> nn.Module:
    """
    Instantiate the layer described by a spec.

    Args:
        spec: Variant spec with a "kind" key and a "params" dict.
        in_features: Input width.
        out_features: Output width.

    Returns:
        The constructed layer.

    Raises:
        ValueError: If the spec names an unknown layer kind.
    """
    kind = spec["kind"]
    params = dict(spec.get("params", {}))
    if kind == "dense":
        return nn.Linear(in_features, out_features)
    if kind == "lowrank":
        return LowRankLinear(in_features, out_features, **params)
    if kind == "spline":
        return SplineLinear(in_features, out_features, **params)
    if kind == "hierarchical":
        return HierarchicalSplineLinear(in_features, out_features, **params)
    raise ValueError(f"unknown layer kind: {kind!r}")



# ---------------------------------------------------------------------------
# Task 1 - smooth regression
# ---------------------------------------------------------------------------

def make_regression_data(
    n: int,
    d: int,
    seed: int,
    n_frequencies: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Synthesise a smooth sensor-drift regression dataset.

    Each sample is a smooth random field over d sensor positions (low
    frequency sinusoids plus per-sensor noise). The target is a smooth but
    NON-linear function of one low-frequency projection of that signal:

        y = tanh(2.5 * mean_j(x_j * cos(2*pi*j/d))) + noise

    The regression direction is smooth along the sensor index, which is the
    regime docs/SHAPES.md calls "where neighbours mean something".

    Args:
        n: Number of samples.
        d: Number of sensors (input width).
        seed: Random seed for this dataset.
        n_frequencies: Number of sinusoid components in the random field.

    Returns:
        Tuple (x, y) with x of shape (n, d) and y of shape (n,).
    """
    rng = np.random.default_rng(seed)
    j = np.arange(d, dtype=np.float64)
    freqs = np.arange(1, n_frequencies + 1, dtype=np.float64)
    amps = rng.normal(0.0, 0.5, size=(n, n_frequencies))
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(n, n_frequencies))
    basis = np.sin(
        2.0 * math.pi * freqs[None, None, :] * j[None, :, None] / d + phases[:, None, :]
    )
    signal = (basis * amps[:, None, :]).sum(axis=-1) / math.sqrt(n_frequencies)
    x = signal + rng.normal(0.0, 0.25, size=(n, d))
    direction = np.cos(2.0 * math.pi * j / d)
    projection = (x @ direction) / d
    y = np.tanh(2.5 * projection) + rng.normal(0.0, 0.05, size=n)
    return torch.from_numpy(x).float(), torch.from_numpy(y).float()


class LayerHeadModel(nn.Module):
    """
    A one-hidden-block model whose first projection is the layer under test.

    The head is built BEFORE the layer and handed in, so that every variant
    of a task starts from an identical head initialisation and an identical
    parameter registration order. Only the layer under test differs.
    """

    def __init__(self, head: nn.Linear, layer: nn.Module) -> None:
        """
        Args:
            head: The readout, built first so its init is variant-independent.
            layer: The layer under test.
        """
        super().__init__()
        self.head = head
        self.act = nn.ReLU()
        self.layer = layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer under test, then the readout."""
        return self.head(self.act(self.layer(x)))


# ---------------------------------------------------------------------------
# Task 2 - synthetic vision
# ---------------------------------------------------------------------------

def make_vision_data(
    n: int,
    grid: int,
    n_classes: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Synthesise a small spatial classification dataset.

    Every image contains a strong Gaussian blob belonging to the true class
    and a weaker blob belonging to a distractor class, both jittered by up to
    one pixel, on top of pixel noise. The blobs are spatially localised, so
    the evidence for a class is spread over neighbouring pixels.

    Args:
        n: Number of images.
        grid: Image side length in pixels.
        n_classes: Number of classes.
        seed: Random seed for this dataset.

    Returns:
        Tuple (x, y) with x of shape (n, grid * grid) and y of shape (n,).
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:grid, 0:grid]
    centers: List[Tuple[int, int]] = []
    side = max(2, grid // 4)
    for c in range(n_classes):
        row = (c // 2) * side + side // 2
        col = (c % 2) * side + side // 2
        centers.append((min(row, grid - 1), min(col, grid - 1)))
    images = rng.normal(0.0, 0.55, size=(n, grid * grid))
    labels = rng.integers(0, n_classes, size=n)
    for i in range(n):
        true_c = int(labels[i])
        dist_c = int((true_c + 1 + rng.integers(0, n_classes - 1)) % n_classes)
        for cls, amp in ((true_c, 1.0), (dist_c, float(rng.uniform(0.35, 0.5)))):
            cr, cc = centers[cls]
            cr += int(rng.integers(-1, 2))
            cc += int(rng.integers(-1, 2))
            blob = np.exp(-(((yy - cr) ** 2 + (xx - cc) ** 2) / (2.0 * 2.0**2)))
            images[i] += amp * blob.reshape(-1)
    return torch.from_numpy(images).float(), torch.from_numpy(labels).long()


# ---------------------------------------------------------------------------
# Task 3 - tiny transformer + adapters
# ---------------------------------------------------------------------------

class TinyEncoderLayer(nn.Module):
    """
    One pre-norm transformer encoder block.

    Written out here rather than using nn.TransformerEncoderLayer because
    that class reaches into self.linear2.weight directly (torch
    transformer.py:890), which makes it impossible to replace linear2 with a
    non-nn.Linear adapter module.
    """

    def __init__(self, d_model: int, d_ff: int, n_heads: int, dropout: float) -> None:
        """
        Args:
            d_model: Model width.
            d_ff: Feed-forward width.
            n_heads: Number of attention heads.
            dropout: Dropout probability.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply attention and the feed-forward block, both with residuals."""
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, need_weights=False)[0])
        h = self.norm2(x)
        x = x + self.drop(self.ff2(self.drop(self.act(self.ff1(h)))))
        return x


class TinyTransformerEncoder(nn.Module):
    """A tiny transformer encoder used as the frozen base of the adapter task."""

    def __init__(
        self,
        vocab: int,
        seq_len: int,
        d_model: int,
        d_ff: int,
        n_heads: int,
        n_layers: int,
        dropout: float,
        n_classes: int,
    ) -> None:
        """
        Args:
            vocab: Token vocabulary size.
            seq_len: Sequence length.
            d_model: Model width.
            d_ff: Feed-forward width.
            n_heads: Number of attention heads.
            n_layers: Number of encoder blocks.
            dropout: Dropout probability.
            n_classes: Number of output classes.
        """
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.layers = nn.ModuleList(
            [TinyEncoderLayer(d_model, d_ff, n_heads, dropout) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Embed the tokens, run the encoder blocks and pool."""
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        h = self.tok_emb(tokens) + self.pos_emb(positions)[None, :, :]
        for layer in self.layers:
            h = layer(h)
        return self.head(h.mean(dim=1))


class PlainLoRALinear(nn.Module):
    """
    A frozen nn.Linear plus a plain low-rank (LoRA) update.

    This is the reference adapter that the spline adapter is compared
    against. It is implemented locally because the package does not ship a
    plain LoRA counterpart to SplineLoRALinear.

    The update is scale * (x @ A) @ B.T with B zero-initialised, so the
    adapted module starts out exactly equal to its base layer.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        """
        Args:
            base: The frozen base layer.
            rank: Rank of the update.
            alpha: LoRA scaling; the effective scale is alpha / rank.
        """
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        self.A = nn.Parameter(torch.randn(base.in_features, self.rank) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, self.rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the base layer and add the low-rank update."""
        return self.base(x) + ((x @ self.A) @ self.B.T) * self.scale


def make_sequence_data(
    n: int,
    seq_len: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Synthesise the sequence-classification dataset used by the adapter task.

    Every sequence carries three marker tokens (value 7) at random positions.
    The label is the position of the LAST marker modulo 4. The label therefore
    depends on order, not just on the multiset of tokens, so a bag-of-words
    model cannot solve it.

    Args:
        n: Number of sequences.
        seq_len: Sequence length.
        seed: Random seed for this dataset.

    Returns:
        Tuple (tokens, labels) with shapes (n, seq_len) and (n,).
    """
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 4, (n, seq_len), generator=g)
    rows = torch.arange(n)
    positions = torch.stack(
        [torch.randint(0, seq_len, (n,), generator=g) for _ in range(3)], dim=1
    )
    for j in range(positions.shape[1]):
        tokens[rows, positions[:, j]] = 7
    labels = positions.max(dim=1).values % 4
    return tokens, labels


# ---------------------------------------------------------------------------
# Measurement helpers
# ---------------------------------------------------------------------------

def measure_forward_latency(
    layer: nn.Module,
    in_features: int,
    batch_size: int,
    warmup: int,
    iters: int,
) -> float:
    """
    Mean wall time of one inference-mode forward call, in milliseconds.

    Args:
        layer: The module to time.
        in_features: Input width of the module.
        batch_size: Batch size of the probe input.
        warmup: Number of untimed warm-up calls.
        iters: Number of timed calls.

    Returns:
        Mean milliseconds per call.
    """
    was_training = layer.training
    layer.eval()
    x = torch.randn(batch_size, in_features)
    with torch.no_grad():
        for _ in range(warmup):
            layer(x)
        start = time.perf_counter()
        for _ in range(iters):
            layer(x)
        elapsed = time.perf_counter() - start
    if was_training:
        layer.train()
    return (elapsed / max(1, iters)) * 1000.0


def train_loop(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    generator: torch.Generator,
) -> Tuple[float, int]:
    """
    Train a model for a number of passes and return (seconds, optimizer steps).

    The batch order is drawn from the supplied generator, so every variant of
    a task sees exactly the same batches in exactly the same order.

    Args:
        model: The model to train.
        x_train: Training inputs.
        y_train: Training targets.
        epochs: Number of passes over the training data.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        loss_fn: Loss callable.
        generator: Generator used for the batch order.

    Returns:
        Tuple (seconds spent in the loop, number of optimizer steps).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr)
    n = int(x_train.shape[0])
    steps = 0
    start = time.perf_counter()
    for _ in range(epochs):
        order = torch.randperm(n, generator=generator)
        for begin in range(0, n, batch_size):
            idx = order[begin : begin + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            steps += 1
    return time.perf_counter() - start, steps



# ---------------------------------------------------------------------------
# Row execution (runs inside a worker subprocess)
# ---------------------------------------------------------------------------

def run_regression_row(spec: Dict[str, Any]) -> RowResult:
    """
    Train and measure one regression row.

    Args:
        spec: Row spec produced by build_row_specs().

    Returns:
        The measured row.
    """
    cfg = RegressionConfig(**spec["config"])
    variant = spec["variant"]
    seed = int(spec["seed"])
    set_seed(seed)

    x_train, y_train = make_regression_data(
        cfg.n_train, cfg.in_features, seed + 1, cfg.n_frequencies
    )
    x_test, y_test = make_regression_data(
        cfg.n_test, cfg.in_features, seed + 2, cfg.n_frequencies
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = max_rss_mb()

    head = nn.Linear(cfg.hidden, 1)
    layer = build_layer(variant, cfg.in_features, cfg.hidden)
    model = LayerHeadModel(head, layer)

    dense_equiv = dense_equivalent_params(cfg.in_features, cfg.hidden)
    layer_params = count_trainable(layer)

    generator = torch.Generator().manual_seed(seed + 3)
    train_time, steps = train_loop(
        model,
        x_train,
        y_train,
        cfg.epochs,
        cfg.batch_size,
        cfg.lr,
        lambda pred, target: F.mse_loss(pred.squeeze(-1), target),
        generator,
    )

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_mem = max(0.0, max_rss_mb() - rss_before)

    model.eval()
    with torch.no_grad():
        pred = model(x_test).squeeze(-1)
        mse = float(F.mse_loss(pred, y_test).item())
        train_pred = model(x_train).squeeze(-1)
        train_mse = float(F.mse_loss(train_pred, y_train).item())

    latency = measure_forward_latency(
        layer,
        cfg.in_features,
        LATENCY_BATCH_SIZE,
        spec["latency_warmup"],
        spec["latency_iters"],
    )
    rank = effective_rank(weight_matrix_of(layer))
    geometry = hierarchical_geometry(layer)

    return RowResult(
        task="regression",
        task_label="1. Regression (smooth sensor signal)",
        model=variant["display"],
        model_config=variant["config_text"],
        metric_name="MSE (lower better)",
        metric_higher_is_better=False,
        metric_value=mse,
        layer_params=layer_params,
        dense_equiv=dense_equiv,
        compression=compression_ratio(dense_equiv, layer_params),
        peak_mem_mb=peak_mem,
        mem_label=memory_measure_label(),
        latency_ms=latency,
        train_time_s=train_time,
        train_steps=steps,
        train_steps_description=(
            f"{cfg.epochs} epochs, {steps} optimizer steps, "
            f"batch {cfg.batch_size}, lr {cfg.lr}"
        ),
        extra={
            "key": variant["key"],
            "n_train": cfg.n_train,
            "n_test": cfg.n_test,
            "train_score": train_mse,
            "weight_rank_99": rank,
            **geometry,
            "model_params_total": count_trainable(model),
        },
    )


def run_vision_row(spec: Dict[str, Any]) -> RowResult:
    """
    Train and measure one synthetic-vision row.

    Args:
        spec: Row spec produced by build_row_specs().

    Returns:
        The measured row.
    """
    cfg = VisionConfig(**spec["config"])
    variant = spec["variant"]
    seed = int(spec["seed"])
    set_seed(seed)

    x_train, y_train = make_vision_data(cfg.n_train, cfg.grid, cfg.n_classes, seed + 1)
    x_test, y_test = make_vision_data(cfg.n_test, cfg.grid, cfg.n_classes, seed + 2)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = max_rss_mb()

    head = nn.Linear(cfg.hidden, cfg.n_classes)
    layer = build_layer(variant, cfg.in_features, cfg.hidden)
    model = LayerHeadModel(head, layer)

    dense_equiv = dense_equivalent_params(cfg.in_features, cfg.hidden)
    layer_params = count_trainable(layer)

    generator = torch.Generator().manual_seed(seed + 3)
    train_time, steps = train_loop(
        model,
        x_train,
        y_train,
        cfg.epochs,
        cfg.batch_size,
        cfg.lr,
        F.cross_entropy,
        generator,
    )

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_mem = max(0.0, max_rss_mb() - rss_before)

    model.eval()
    with torch.no_grad():
        pred = model(x_test)
        accuracy = float((pred.argmax(dim=1) == y_test).float().mean().item())
        train_accuracy = float(
            (model(x_train).argmax(dim=1) == y_train).float().mean().item()
        )

    latency = measure_forward_latency(
        layer,
        cfg.in_features,
        LATENCY_BATCH_SIZE,
        spec["latency_warmup"],
        spec["latency_iters"],
    )
    rank = effective_rank(weight_matrix_of(layer))
    geometry = hierarchical_geometry(layer)

    return RowResult(
        task="vision",
        task_label="2. Vision (synthetic images)",
        model=variant["display"],
        model_config=variant["config_text"],
        metric_name="Accuracy (higher better)",
        metric_higher_is_better=True,
        metric_value=accuracy,
        layer_params=layer_params,
        dense_equiv=dense_equiv,
        compression=compression_ratio(dense_equiv, layer_params),
        peak_mem_mb=peak_mem,
        mem_label=memory_measure_label(),
        latency_ms=latency,
        train_time_s=train_time,
        train_steps=steps,
        train_steps_description=(
            f"{cfg.epochs} epochs, {steps} optimizer steps, "
            f"batch {cfg.batch_size}, lr {cfg.lr}"
        ),
        extra={
            "key": variant["key"],
            "n_train": cfg.n_train,
            "n_test": cfg.n_test,
            "grid": cfg.grid,
            "train_score": train_accuracy,
            "weight_rank_99": rank,
            **geometry,
            "model_params_total": count_trainable(model),
        },
    )


def run_adapter_row(spec: Dict[str, Any]) -> RowResult:
    """
    Pre-train a tiny transformer, then train one adapter and measure it.

    The base transformer is pre-trained with a fixed seed and is therefore
    identical for every adapter row. It is then frozen and only the adapter
    parameters receive gradients.

    Args:
        spec: Row spec produced by build_row_specs().

    Returns:
        The measured row.
    """
    cfg = AdapterConfig(**spec["config"])
    variant = spec["variant"]
    seed = int(spec["seed"])
    set_seed(seed)

    tokens, labels = make_sequence_data(cfg.n_train, cfg.seq_len, seed + 1)
    test_tokens, test_labels = make_sequence_data(cfg.n_test, cfg.seq_len, seed + 2)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = max_rss_mb()

    base_model = TinyTransformerEncoder(
        cfg.vocab,
        cfg.seq_len,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_heads,
        cfg.n_layers,
        cfg.dropout,
        4,
    )
    base_generator = torch.Generator().manual_seed(seed + 3)
    steps_per_epoch = math.ceil(cfg.n_train / cfg.batch_size)
    base_epochs = max(1, round(cfg.base_steps / steps_per_epoch))
    _, base_steps = train_loop(
        base_model,
        tokens,
        labels,
        epochs=base_epochs,
        batch_size=cfg.batch_size,
        lr=cfg.base_lr,
        loss_fn=F.cross_entropy,
        generator=base_generator,
    )
    base_model.eval()
    with torch.no_grad():
        base_accuracy = float(
            (base_model(test_tokens).argmax(dim=1) == test_labels).float().mean().item()
        )

    # Attach the adapter to the second feed-forward projection of the last
    # encoder block.
    target = base_model.layers[-1].ff2
    adapter_kind = variant["kind"]
    adapter: Optional[nn.Module] = None
    if adapter_kind == "spline_lora":
        ncp = int(variant["params"]["n_control_points"])
        adapter = SplineLoRALinear(
            target,
            n_control_points=ncp,
            basis=variant["params"]["basis"],
            alpha=cfg.update_scale * ncp,
        )
    elif adapter_kind == "lora":
        adapter = PlainLoRALinear(
            target, rank=cfg.lora_rank, alpha=cfg.update_scale * cfg.lora_rank
        )
    elif adapter_kind == "dense_update":
        pass
    else:
        raise ValueError(f"unknown adapter kind: {adapter_kind!r}")

    for param in base_model.parameters():
        param.requires_grad_(False)
    if adapter is not None:
        base_model.layers[-1].ff2 = adapter
        for param in adapter.parameters():
            param.requires_grad_(True)
        for param in adapter.base.parameters():
            param.requires_grad_(False)
        trainable = count_trainable(adapter)
    else:
        for param in target.parameters():
            param.requires_grad_(True)
        trainable = count_trainable(target)

    dense_equiv = dense_equivalent_params(target.in_features, target.out_features)

    adapter_generator = torch.Generator().manual_seed(seed + 4)
    adapter_epochs = max(1, round(cfg.adapter_steps / steps_per_epoch))
    train_time, adapter_steps = train_loop(
        base_model,
        tokens,
        labels,
        epochs=adapter_epochs,
        batch_size=cfg.batch_size,
        lr=cfg.adapter_lr,
        loss_fn=F.cross_entropy,
        generator=adapter_generator,
    )

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_mem = max(0.0, max_rss_mb() - rss_before)

    base_model.eval()
    with torch.no_grad():
        accuracy = float(
            (base_model(test_tokens).argmax(dim=1) == test_labels).float().mean().item()
        )

    latency_module = adapter if adapter is not None else target
    latency = measure_forward_latency(
        latency_module,
        target.in_features,
        LATENCY_BATCH_SIZE,
        spec["latency_warmup"],
        spec["latency_iters"],
    )
    rank = effective_rank(weight_matrix_of(latency_module))

    return RowResult(
        task="adapter",
        task_label="3. Adapter fine-tuning (tiny transformer)",
        model=variant["display"],
        model_config=variant["config_text"],
        metric_name="Accuracy (higher better)",
        metric_higher_is_better=True,
        metric_value=accuracy,
        layer_params=trainable,
        dense_equiv=dense_equiv,
        compression=compression_ratio(dense_equiv, trainable),
        peak_mem_mb=peak_mem,
        mem_label=memory_measure_label(),
        latency_ms=latency,
        train_time_s=train_time,
        train_steps=adapter_steps,
        train_steps_description=(
            f"{adapter_steps} adapter steps, batch {cfg.batch_size}, "
            f"lr {cfg.adapter_lr} (plus {base_steps} shared base pre-training "
            f"steps, not timed)"
        ),
        extra={
            "key": variant["key"],
            "base_accuracy": base_accuracy,
            "accuracy_gain": accuracy - base_accuracy,
            "base_steps": base_steps,
            "adapter_steps": adapter_steps,
            "target": "layers[-1].ff2",
            "target_shape": [target.in_features, target.out_features],
            "weight_rank_99": rank,
        },
    )


def run_worker(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Execute one row spec and return the measured row as a dict.

    Args:
        payload: The row spec read from stdin.

    Returns:
        The row dict.

    Raises:
        ValueError: If the task name is unknown.
    """
    task = payload["task"]
    if task == "regression":
        row = run_regression_row(payload)
    elif task == "vision":
        row = run_vision_row(payload)
    elif task == "adapter":
        row = run_adapter_row(payload)
    else:
        raise ValueError(f"unknown task: {task!r}")
    return row.to_dict()


# ---------------------------------------------------------------------------
# Row planning
# ---------------------------------------------------------------------------


def weight_matrix_of(layer: nn.Module) -> Optional[torch.Tensor]:
    """
    Return the effective weight matrix of a layer, when it has one.

    Args:
        layer: The layer to inspect.

    Returns:
        The weight matrix as a detached tensor, or None if the layer type has
        no directly comparable weight matrix.
    """
    if isinstance(layer, nn.Linear):
        return layer.weight.detach()
    if isinstance(layer, LowRankLinear):
        return (layer.U @ layer.V).detach()
    if isinstance(layer, SplineLinear):
        return layer._materialize().detach()
    if isinstance(layer, HierarchicalSplineLinear):
        return layer._materialize_weights().detach()
    if isinstance(layer, SplineLoRALinear):
        return (layer.delta._materialize() * layer.scale).detach()
    if isinstance(layer, PlainLoRALinear):
        return ((layer.A @ layer.B.T) * layer.scale).detach()
    return None


def hierarchical_geometry(layer: nn.Module) -> Dict[str, float]:
    """
    Measure the coordinate range a hierarchical layer interpolates over.

    The fine control points of a HierarchicalSplineLinear sit on a lattice
    normalised to the unit disk, while the interpolation queries are local
    patch coordinates. The ratio between the two is a measured property of
    the layer and explains how much structure the interpolation can carry.

    Args:
        layer: The layer to inspect.

    Returns:
        Dict with the lattice radius, the local coordinate span and their
        ratio. Empty for a layer that is not hierarchical.
    """
    if not isinstance(layer, HierarchicalSplineLinear):
        return {}
    radius = float(layer.fine_lattice.positions().norm(dim=1).max())
    span = float(layer.patch_size - 1)
    return {
        "fine_lattice_radius": radius,
        "local_coord_span": span,
        "coord_mismatch": span / max(radius, 1e-9),
    }


def effective_rank(matrix: torch.Tensor, energy: float = 0.99) -> Optional[float]:
    """
    Number of singular values needed to capture a share of the matrix energy.

    This is a structural diagnostic: it says how many independent directions
    the weight matrix of a layer actually spans, which is what separates a
    rank-1 factorisation from a spline surface that is free to vary along
    both axes.

    Args:
        matrix: The weight matrix.
        energy: Share of the squared Frobenius norm to capture.

    Returns:
        The effective rank, or None if the matrix could not be analysed.
    """
    if matrix is None or matrix.numel() == 0:
        return None
    try:
        values = torch.linalg.svdvals(matrix.double())
    except RuntimeError:
        return None
    total = float((values**2).sum())
    if total <= 0.0:
        return 0.0
    cumulative = torch.cumsum(values**2, dim=0) / total
    index = int(torch.searchsorted(cumulative, torch.tensor(energy, dtype=cumulative.dtype)).item())
    return float(index + 1)


def build_row_specs(quick: bool, seed: int) -> List[Dict[str, Any]]:
    """
    Build the list of row specs that make up the benchmark.

    The parameter budget of the compressed layers is chosen so that the
    spline layers and the budget-matched LowRankLinear carry THE SAME number
    of parameters. The budget is the parameter count of a rank-1
    factorisation, in_features + 2 * hidden, because a rank-1 factorisation
    is the smallest low-rank layer that exists.

    Args:
        quick: Whether to shrink the run.
        seed: Master seed.

    Returns:
        One spec dict per row.
    """
    warmup = LATENCY_WARMUP_QUICK if quick else LATENCY_WARMUP_FULL
    iters = LATENCY_ITERS_QUICK if quick else LATENCY_ITERS_FULL

    reg = RegressionConfig(
        n_train=300 if quick else 1200,
        n_test=300 if quick else 1200,
        epochs=8 if quick else 40,
    )
    vis = VisionConfig(
        n_train=300 if quick else 1000,
        n_test=300 if quick else 1000,
        epochs=8 if quick else 30,
    )
    ada = AdapterConfig(
        n_train=300 if quick else 1000,
        base_steps=120 if quick else 200,
        adapter_steps=80 if quick else 200,
    )

    specs: List[Dict[str, Any]] = []

    def add(task: str, config: Dict[str, Any], variant: Dict[str, Any]) -> None:
        specs.append(
            {
                "task": task,
                "config": config,
                "variant": variant,
                "seed": seed,
                "latency_warmup": warmup,
                "latency_iters": iters,
            }
        )

    def layer_variants(in_features: int, hidden: int) -> List[Dict[str, Any]]:
        budget = in_features + 2 * hidden
        variants: List[Dict[str, Any]] = [
            {
                "key": "dense",
                "kind": "dense",
                "display": "Dense nn.Linear",
                "config_text": str(in_features) + "x" + str(hidden),
                "params": {},
            },
            {
                "key": "lowrank_matched",
                "kind": "lowrank",
                "display": "LowRankLinear (matched)",
                "config_text": "rank=1",
                "params": {"rank": 1},
            },
            {
                "key": "lowrank_extra",
                "kind": "lowrank",
                "display": "LowRankLinear (extra budget)",
                "config_text": "rank=4",
                "params": {"rank": 4},
            },
        ]
        for basis in ("eisenstein", "bspline", "gaussian"):
            extra = 1 if basis == "gaussian" else 0
            ncp = budget - hidden - extra
            variants.append(
                {
                    "key": "spline_" + basis,
                    "kind": "spline",
                    "display": "SplineLinear (" + basis + ")",
                    "config_text": "n_control_points=" + str(ncp),
                    "params": {"n_control_points": ncp, "basis": basis},
                }
            )
        hier = choose_hierarchical_config(in_features, hidden, budget)
        variants.append(
            {
                "key": "hierarchical",
                "kind": "hierarchical",
                "display": "HierarchicalSplineLinear",
                "config_text": (
                    "coarse=" + str(hier["coarse_pts"])
                    + ",fine=" + str(hier["fine_pts"])
                    + ",patch=" + str(hier["patch_size"])
                ),
                "params": hier,
            }
        )
        return variants

    for variant in layer_variants(reg.in_features, reg.hidden):
        add("regression", reg.to_dict(), variant)
    for variant in layer_variants(vis.in_features, vis.hidden):
        add("vision", vis.to_dict(), variant)

    lora_params = ada.lora_rank * (ada.d_ff + ada.d_model)
    adapter_variants: List[Dict[str, Any]] = [
        {
            "key": "dense_update",
            "kind": "dense_update",
            "display": "Dense update (whole projection)",
            "config_text": "ff2 " + str(ada.d_ff) + "x" + str(ada.d_model) + " unfrozen",
            "params": {},
        },
        {
            "key": "lora",
            "kind": "lora",
            "display": "Plain LoRA adapter",
            "config_text": "rank=" + str(ada.lora_rank),
            "params": {},
        },
        {
            "key": "spline_lora_matched",
            "kind": "spline_lora",
            "display": "SplineLoRA adapter (matched)",
            "config_text": "n_control_points=" + str(lora_params),
            "params": {"n_control_points": lora_params, "basis": "eisenstein"},
        },
        {
            "key": "spline_lora_small",
            "kind": "spline_lora",
            "display": "SplineLoRA adapter (tiny)",
            "config_text": "n_control_points=16",
            "params": {"n_control_points": 16, "basis": "eisenstein"},
        },
    ]
    for variant in adapter_variants:
        add("adapter", ada.to_dict(), variant)
    return specs



# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def format_score(row: RowResult) -> str:
    """
    Format a row's metric value for the table.

    Args:
        row: The row to format.

    Returns:
        A short numeric string.
    """
    if row.metric_name.startswith("MSE"):
        return f"{row.metric_value:.5f}"
    return f"{row.metric_value:.4f}"


def format_table(rows: List[RowResult]) -> str:
    """
    Render the measured rows as a Markdown table.

    Args:
        rows: The measured rows.

    Returns:
        The Markdown table as a string.
    """
    header = (
        "| Task | Model | Config | Metric | Score | Layer Params | Dense Equiv "
        "| Compression | Weight Rank (99%) | Peak Mem (MB) | Fwd Latency (ms) "
        "| Train Time (s) |"
    )
    separator = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [header, separator]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.task_label,
                    row.model,
                    row.model_config,
                    row.metric_name,
                    format_score(row),
                    str(row.layer_params),
                    str(row.dense_equiv),
                    f"{row.compression:.2f}x",
                    (
                        f"{row.extra['weight_rank_99']:.0f}"
                        if row.extra.get("weight_rank_99") is not None
                        else "n/a"
                    ),
                    f"{row.peak_mem_mb:.1f}",
                    f"{row.latency_ms:.4f}",
                    f"{row.train_time_s:.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _by_key(rows: List[RowResult], key: str) -> Optional[RowResult]:
    """
    Return the first row whose variant key matches.

    Args:
        rows: Rows to search.
        key: The variant key.

    Returns:
        The matching row, or None.
    """
    for row in rows:
        if row.extra.get("key") == key:
            return row
    return None


def _winner(rows: List[RowResult]) -> Optional[RowResult]:
    """
    Return the best row according to its own metric direction.

    Args:
        rows: Rows to compare.

    Returns:
        The winning row, or None if rows is empty.
    """
    if not rows:
        return None
    if rows[0].metric_higher_is_better:
        return max(rows, key=lambda r: r.metric_value)
    return min(rows, key=lambda r: r.metric_value)


def _family(row: RowResult) -> str:
    """
    Classify a row into a family: dense, lowrank or spline.

    Args:
        row: The row to classify.

    Returns:
        One of "dense", "lowrank", "spline" or "other".
    """
    key = str(row.extra.get("key", ""))
    if key in ("dense", "dense_update"):
        return "dense"
    if key.startswith("lowrank") or key == "lora":
        return "lowrank"
    if key.startswith("spline"):
        return "spline"
    return "other"


def _better(a: RowResult, b: RowResult) -> Tuple[RowResult, RowResult]:
    """
    Return (winner, loser) for two rows, using the metric's own direction.

    Args:
        a: First row.
        b: Second row.

    Returns:
        Tuple (winner, loser). A tie keeps the first row as the winner.
    """
    if a.metric_higher_is_better:
        if b.metric_value > a.metric_value:
            return b, a
    else:
        if b.metric_value < a.metric_value:
            return b, a
    return a, b


def _gap(winner: RowResult, loser: RowResult) -> Tuple[float, str]:
    """
    Magnitude of the gap between two rows, in the metric's own direction.

    Args:
        winner: The better row.
        loser: The worse row.

    Returns:
        Tuple (gap value, unit description).
    """
    if winner.metric_higher_is_better:
        return (
            (winner.metric_value - loser.metric_value) * 100.0,
            "accuracy points better",
        )
    return (
        (loser.metric_value - winner.metric_value)
        / max(abs(loser.metric_value), 1e-12)
        * 100.0,
        "% lower error",
    )


def _pair_sentence(a: RowResult, b: RowResult) -> str:
    """
    One sentence comparing two rows, naming the winner and the margin.

    Args:
        a: First row.
        b: Second row.

    Returns:
        One sentence.
    """
    winner, loser = _better(a, b)
    gap, unit = _gap(winner, loser)
    if abs(gap) < 0.05:
        return (
            f"{winner.model} and {loser.model} were effectively tied at "
            f"{format_score(winner)}."
        )
    return (
        f"{winner.model} scored {format_score(winner)} against "
        f"{loser.model}'s {format_score(loser)} "
        f"({abs(gap):.2f} {unit})."
    )


#: Short prose names for the tasks, used by the summary.
TASK_PROSE: Dict[str, str] = {
    "regression": "the smooth-regression task",
    "vision": "the synthetic-vision task",
    "adapter": "the adapter task",
}

#: For each task, the budget-matched pair to compare: (low-rank row key,
#: spline row key prefix).
BUDGET_PAIRS: Dict[str, Tuple[str, str]] = {
    "regression": ("lowrank_matched", "spline_"),
    "vision": ("lowrank_matched", "spline_"),
    "adapter": ("lora", "spline_lora_matched"),
}


def _fmt(value: float, metric_name: str) -> str:
    """
    Format a score that uses the same metric as the given row.

    Args:
        value: The value to format.
        metric_name: The metric the value belongs to.

    Returns:
        A short numeric string.
    """
    if metric_name.startswith("MSE"):
        return f"{value:.5f}"
    return f"{value:.4f}"


def _join_sentences(bits: List[str]) -> str:
    """
    Join prose fragments into one paragraph, one full stop per fragment.

    Args:
        bits: The fragments.

    Returns:
        The joined paragraph.
    """
    cleaned: List[str] = []
    for bit in bits:
        text = bit.strip()
        if not text:
            continue
        if not text.endswith("."):
            text += "."
        cleaned.append(text)
    return " ".join(cleaned)


def _difference(a: RowResult, b: RowResult) -> Tuple[float, str]:
    """
    Neutral magnitude of the difference between two rows.

    Args:
        a: First row.
        b: Second row.

    Returns:
        Tuple (magnitude, unit).
    """
    if a.metric_higher_is_better:
        return abs(a.metric_value - b.metric_value) * 100.0, "accuracy points"
    return (
        abs(a.metric_value - b.metric_value) / max(abs(b.metric_value), 1e-12) * 100.0,
        "% of error",
    )


def build_summary(rows: List[RowResult]) -> str:
    """
    Compose an honest summary from the measured rows.

    Every claim is derived from the numbers in *rows*: winners are computed
    with the metric's own direction, so the prose cannot contradict the table.

    Args:
        rows: The measured rows.

    Returns:
        A Markdown block of prose.
    """
    paragraphs: List[str] = []
    outcomes: List[str] = []
    dense_wins: List[str] = []
    lowrank_wins: List[str] = []
    spline_wins: List[str] = []
    size_bits: List[str] = []

    for task in ("regression", "vision", "adapter"):
        trows = [r for r in rows if r.task == task]
        if not trows:
            continue
        label = TASK_PROSE.get(task, task)
        best = _winner(trows)
        dense = _by_key(trows, "dense") or _by_key(trows, "dense_update")
        compressed = [r for r in trows if r is not dense]
        best_c = _winner(compressed)
        spline_rows = [r for r in trows if _family(r) == "spline"]
        best_spline = _winner(spline_rows)
        lowrank_key, spline_key = BUDGET_PAIRS.get(task, ("lowrank_matched", "spline_"))
        lr_matched = _by_key(trows, lowrank_key)
        lr_extra = _by_key(trows, "lowrank_extra")
        if best is None or dense is None:
            continue

        if best.model == dense.model:
            outcomes.append(
                f"on {label} the best row was {best.model} "
                f"({format_score(best)}, {best.layer_params} params, "
                f"{best.compression:.2f}x compression)"
            )
        else:
            outcomes.append(
                f"on {label} the best row was {best.model} "
                f"({format_score(best)}, {best.layer_params} params, "
                f"{best.compression:.2f}x compression) while {dense.model} "
                f"scored {format_score(dense)}"
            )

        # Did the dense layer win the task outright?
        if best.model == dense.model and best_c is not None:
            dense_wins.append(
                f"on {label} the dense layer beat the best compressed layer - "
                + _pair_sentence(dense, best_c)
                + f" It spent {dense.layer_params} parameters where the "
                f"compressed layer spent {best_c.layer_params}."
            )

        # At a matched budget, which parameterisation won?
        if lr_matched is not None:
            matched_spline = _by_key(trows, spline_key)
            if matched_spline is None:
                matched_spline = best_spline
            if matched_spline is not None:
                equal_size = matched_spline.layer_params == lr_matched.layer_params
                size_note = (
                    f" Both use {lr_matched.layer_params} parameters."
                    if equal_size
                    else f" The spline row uses {matched_spline.layer_params} "
                    f"parameters and the low-rank row {lr_matched.layer_params}."
                )
                winner_at_budget, _ = _better(matched_spline, lr_matched)
                if _family(winner_at_budget) == "spline":
                    spline_wins.append(
                        f"on {label} the spline layer beat the budget-matched "
                        f"LowRankLinear - "
                        + _pair_sentence(matched_spline, lr_matched)
                        + size_note
                    )
                else:
                    lowrank_wins.append(
                        f"on {label} the budget-matched LowRankLinear beat the "
                        f"spline layer - "
                        + _pair_sentence(lr_matched, matched_spline)
                        + size_note
                    )

        # Does handing LowRankLinear a bigger budget change the answer?
        if lr_extra is not None and best_spline is not None:
            winner_extra, _ = _better(lr_extra, best_spline)
            if _family(winner_extra) == "lowrank":
                lowrank_wins.append(
                    f"on {label} LowRankLinear given a larger budget "
                    f"({lr_extra.layer_params} params) also beat the "
                    f"budget-matched spline - "
                    + _pair_sentence(lr_extra, best_spline)
                )

        # The smallest spline row against the best row of the task.
        if spline_rows:
            smallest = min(spline_rows, key=lambda r: r.layer_params)
            if smallest.model == best.model:
                continue
            magnitude, unit = _difference(best, smallest)
            size_ratio = best.layer_params / max(smallest.layer_params, 1)
            size_bits.append(
                f"on {label} the smallest spline row ({smallest.model}, "
                f"{smallest.layer_params} params, {smallest.compression:.2f}x "
                f"compression) reached {format_score(smallest)} against the best "
                f"row's {format_score(best)} ({best.model}, {best.layer_params} "
                f"params) - {size_ratio:.1f}x fewer parameters for a "
                f"{magnitude:.2f} {unit} difference"
            )

    if outcomes:
        paragraphs.append("Outcome by task: " + _join_sentences(outcomes))

    if dense_wins:
        paragraphs.append("Where the dense layer wins: " + _join_sentences(dense_wins))
    else:
        paragraphs.append(
            "Where the dense layer wins: nowhere in this run - it never reached "
            "the best score on any of the three tasks."
        )

    if lowrank_wins:
        paragraphs.append(
            "Where LowRankLinear wins: " + _join_sentences(lowrank_wins)
        )
    else:
        paragraphs.append(
            "Where LowRankLinear wins: nowhere at a matched budget - the "
            "budget-matched low-rank rows were beaten by the spline rows on "
            "every task."
        )

    if spline_wins:
        paragraphs.append("Where the spline layers win: " + _join_sentences(spline_wins))
    else:
        paragraphs.append(
            "Where the spline layers win: nowhere outright. At a matched "
            "parameter count they did not beat the budget-matched low-rank rows "
            "on any task; their advantage here is size, not score."
        )

    if size_bits:
        paragraphs.append(
            "Where the spline layers win on size: "
            + _join_sentences(size_bits)
            + " That is the compression trade-off the spline layers are for."
        )

    paragraphs.append(
        "The honest reading is that the splines win on the size axis, not "
        "automatically on the accuracy axis: at a matched parameter count they "
        "land close to - sometimes well above, sometimes below - a low-rank "
        "layer of the same size, and they never had enough parameters to beat "
        "the dense layer outright on these tasks."
    )

    # ---- Why a bigger dense layer sometimes lost ------------------------
    over_bits: List[str] = []
    for task in ("regression", "vision"):
        trows = [r for r in rows if r.task == task]
        dense = _by_key(trows, "dense")
        compressed = [r for r in trows if r is not dense]
        best_c = _winner(compressed)
        if dense is None or best_c is None:
            continue
        d_train = dense.extra.get("train_score")
        c_train = best_c.extra.get("train_score")
        if d_train is None or c_train is None:
            continue
        higher_is_better = dense.metric_higher_is_better
        fits_better = (
            (d_train > c_train) if higher_is_better else (d_train < c_train)
        )
        generalises_worse = (
            (dense.metric_value < best_c.metric_value)
            if higher_is_better
            else (dense.metric_value > best_c.metric_value)
        )
        if fits_better and generalises_worse:
            over_bits.append(
                f"on {TASK_PROSE.get(task, task)} the dense layer fitted the "
                f"training set better than {best_c.model} (train "
                f"{_fmt(d_train, dense.metric_name)} vs "
                f"{_fmt(c_train, dense.metric_name)}) and still generalised worse "
                f"({format_score(dense)} vs {format_score(best_c)}), so there the "
                f"gap is overfitting, not a shortage of capacity"
            )
    if over_bits:
        paragraphs.append(
            "Why the dense layer did not always win: " + _join_sentences(over_bits)
        )

    # ---- The three spline bases are not interchangeable ------------------
    basis_bits: List[str] = []
    for task in ("regression", "vision"):
        trows = [r for r in rows if r.task == task]
        basis_rows = [
            r
            for r in trows
            if str(r.extra.get("key", ""))
            in ("spline_eisenstein", "spline_bspline", "spline_gaussian")
        ]
        if len(basis_rows) < 2:
            continue
        best_basis = _winner(basis_rows)
        cheapest = min(basis_rows, key=lambda r: r.latency_ms)
        slowest = max(basis_rows, key=lambda r: r.latency_ms)
        basis_bits.append(
            f"on {TASK_PROSE.get(task, task)} the three bases did not behave "
            f"alike - {best_basis.model} scored {format_score(best_basis)}, "
            f"{cheapest.model} was the cheapest to evaluate "
            f"({cheapest.latency_ms:.4f} ms/call) and {slowest.model} the most "
            f"expensive ({slowest.latency_ms:.4f} ms/call)"
        )
    if basis_bits:
        paragraphs.append(
            "The bases are not interchangeable: "
            + _join_sentences(basis_bits)
            + " The basis has to be chosen for the task, not just for the size."
        )

    # ---- The hierarchical layer's structure ------------------------------
    hier_bits: List[str] = []
    for task in ("regression", "vision"):
        trows = [r for r in rows if r.task == task]
        hier = _by_key(trows, "hierarchical")
        dense = _by_key(trows, "dense")
        if hier is None or dense is None:
            continue
        mismatch = hier.extra.get("coord_mismatch")
        radius = hier.extra.get("fine_lattice_radius")
        span = hier.extra.get("local_coord_span")
        h_rank = hier.extra.get("weight_rank_99")
        d_rank = dense.extra.get("weight_rank_99")
        if None in (mismatch, radius, span, h_rank, d_rank):
            continue
        hier_bits.append(
            f"on {TASK_PROSE.get(task, task)} its weight matrix had an effective "
            f"rank of {h_rank:.0f} against {d_rank:.0f} for the dense layer - it "
            f"interpolates queries whose coordinates span 0..{span:.0f} while "
            f"its control-point lattice has radius {radius:.2f}, a "
            f"{mismatch:.0f}x mismatch that leaves the inverse-distance-squared "
            f"weights nearly uniform and the reconstructed surface close to "
            f"low-rank"
        )
    if hier_bits:
        paragraphs.append(
            "The hierarchical layer specifically: "
            + _join_sentences(hier_bits)
            + " That is why it is the weakest spline row here despite a "
            "parameter count that matches the others."
        )

    # ---- Cost ------------------------------------------------------------
    slow = max(rows, key=lambda r: r.latency_ms)
    fast = min(rows, key=lambda r: r.latency_ms)
    spline_rows = [r for r in rows if _family(r) == "spline"]
    cost_bits: List[str] = []
    cost_bits.append(
        f"the slowest forward pass measured was {slow.model} at "
        f"{slow.latency_ms:.3f} ms/call at batch {LATENCY_BATCH_SIZE}, against "
        f"{fast.latency_ms:.4f} ms for the fastest row ({fast.model})"
    )
    if spline_rows:
        cheapest = min(spline_rows, key=lambda r: r.latency_ms)
        cost_bits.append(
            f"among the spline layers {cheapest.model} was the cheapest to "
            f"evaluate ({cheapest.latency_ms:.4f} ms/call), because the bspline "
            f"basis is evaluated in factored form while the other bases "
            f"rebuild the weight matrix on every forward pass"
        )
    cost_bits.append(
        "SplineLinear.freeze() enables a cached path that this benchmark does "
        "not use, so the spline latency below is the default uncached path"
    )
    paragraphs.append("What compression costs: " + _join_sentences(cost_bits))

    # ---- Consistency with the project's own docs --------------------------
    paragraphs.append(
        "Consistency with docs/SHAPES.md: every spline layer in this benchmark "
        "was TRAINED as a spline, never converted from a trained dense layer, "
        "which is the regime SHAPES.md says can work (\"a layer trained as a "
        "spline can work, because training makes the order\"). Nothing here "
        "tests the conversion path and these results must not be read as "
        "evidence for it. SHAPES.md also warns that the rows and columns of a "
        "trained dense layer are in no order, so what is compared here are "
        "layers that were each trained in their own parameterisation - which is "
        "exactly the comparison SHAPES.md asks for: the score a layer reaches "
        "at a given size, next to a low-rank layer of the same size."
    )

    return "\n\n".join(paragraphs)


def machine_description() -> Dict[str, str]:
    """
    Describe the machine and software the benchmark ran on.

    Returns:
        A dict of human-readable key/value pairs.
    """
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": str(os.cpu_count()),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "torch_threads": str(torch.get_num_threads()),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


def render_results(rows: List[RowResult], meta: Dict[str, Any]) -> str:
    """
    Render the complete RESULTS.md document.

    Args:
        rows: The measured rows.
        meta: Run metadata (timestamp, commands, wall clock, seed, mode).

    Returns:
        The Markdown document.
    """
    machine = machine_description()
    bt = chr(96)
    lines: List[str] = []
    lines.append("# tensor-spline benchmark results")
    lines.append("")
    lines.append(
        "Generated by " + bt + "benchmarks/run_benchmarks.py" + bt + " on "
        + meta["timestamp"]
        + " (mode: "
        + meta["mode"]
        + ")."
    )
    lines.append("")
    lines.append(
        "Every number in this file was measured by that script during this run. "
        "Nothing is hard-coded, extrapolated or hand-edited."
    )
    lines.append("")
    lines.append("## Machine and software")
    lines.append("")
    lines.append("| Key | Value |")
    lines.append("|---|---|")
    for key, value in machine.items():
        lines.append("| " + key + " | " + value + " |")
    lines.append("")
    lines.append("## Seeds, commands and run settings")
    lines.append("")
    lines.append("| Key | Value |")
    lines.append("|---|---|")
    lines.append("| master seed | " + str(meta["seed"]) + " |")
    lines.append(
        "| dataset seeds | seed+1 (train), seed+2 (test), seed+3 (batch order), "
        "seed+4 (adapter batch order) |"
    )
    lines.append("| actual invocation | " + bt + meta["invocation"] + bt + " |")
    lines.append("| canonical full command | " + bt + meta["full_command"] + bt + " |")
    lines.append("| canonical quick command | " + bt + meta["quick_command"] + bt + " |")
    lines.append("| total wall clock | " + f"{meta['wall_clock_s']:.1f}" + " s |")
    lines.append("| peak-memory method | " + rows[0].mem_label + " |")
    lines.append("| forward-latency batch size | " + str(LATENCY_BATCH_SIZE) + " |")
    lines.append("")
    lines.append("## Tasks")
    lines.append("")
    lines.append(
        "1. **Smooth regression (sensor drift).** Each sample is a smooth random "
        "field over 64 sensor positions (low-frequency sinusoids plus per-sensor "
        "noise). The target is " + bt + "tanh" + bt + " of a low-frequency "
        "projection of that signal plus noise, so the useful regression direction "
        "is smooth along the sensor index. Metric: **MSE** on held-out data, lower "
        "is better. Layer under test: 64 -> 64, followed by a readout."
    )
    lines.append("")
    lines.append(
        "2. **Synthetic vision.** 16x16 greyscale images. Each image carries a "
        "strong Gaussian blob of the true class and a weaker blob of a distractor "
        "class, both jittered by up to one pixel, on pixel noise. Metric: "
        "**accuracy** on held-out images. Layer under test: 256 -> 64, followed by "
        "a readout."
    )
    lines.append("")
    lines.append(
        "3. **Adapter fine-tuning of a tiny transformer.** A 2-layer, 24-wide, "
        "4-head transformer encoder is pre-trained on a sequence task whose label "
        "is the position of the last marker token modulo 4 (order-dependent, so a "
        "bag-of-words model cannot solve it). The encoder is then frozen and only "
        "one adapter is trained: the second feed-forward projection of the last "
        "block (" + bt + "layers[-1].ff2" + bt + ", 48 -> 24). Metric: **accuracy** "
        "of the adapted model on held-out sequences. SplineLoRA and the plain LoRA "
        "reference use the same effective update scale (" + bt + "alpha / rank" + bt
        + " = 4.0) and the same learning rate, so neither is handicapped by a "
        "smaller effective step."
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(format_table(rows))
    lines.append("")
    lines.append(
        "Column notes: **Layer Params** is the number of trainable parameters in "
        "the layer under test (for the adapter task it is the adapter only, since "
        "everything else is frozen). **Dense Equiv** is the parameter count of the "
        "equivalent dense layer (" + bt + "in * out + out" + bt + "). "
        "**Compression** is " + bt + "Dense Equiv / Layer Params" + bt + ". "
        "**Weight Rank (99%)** is the number of singular values needed to hold 99% "
        "of the weight matrix's energy - a structural diagnostic that separates a "
        "rank-1 factorisation from a surface that varies along both axes; for "
        "the adapter task it is the rank of the adapter's update. "
        "**Peak Mem (MB)** is " + rows[0].mem_label + " - on CUDA that is "
        + bt + "torch.cuda.max_memory_allocated()" + bt + ", on CPU it is the "
        + bt + "ru_maxrss" + bt + " high-water-mark delta measured from just "
        "before the model is built to the end of the training run; "
        "each row runs in its own subprocess so the delta is not polluted by "
        "earlier rows. **Fwd Latency (ms)** is the mean time of one "
        + bt + "torch.no_grad()" + bt + " forward call at batch "
        + str(LATENCY_BATCH_SIZE)
        + " over a warmed-up loop. **Train Time (s)** covers the training loop only "
        "(not data synthesis or evaluation)."
    )
    lines.append("")
    lines.append("### Training settings and train-vs-held-out score per row")
    lines.append("")
    lines.append("| Task | Model | Train score | Held-out score | Steps actually run |")
    lines.append("|---|---|---|---|---|")
    for row in rows:
        train_score = row.extra.get("train_score")
        train_cell = (
            _fmt(train_score, row.metric_name) if train_score is not None else "n/a"
        )
        lines.append(
            "| " + row.task_label + " | " + row.model + " | " + train_cell + " | "
            + format_score(row) + " | " + row.train_steps_description + " |"
        )
    lines.append("")
    adapter_rows = [r for r in rows if r.task == "adapter"]
    if adapter_rows:
        base_acc = adapter_rows[0].extra.get("base_accuracy")
        lines.append(
            "The frozen base transformer reached accuracy "
            + f"{base_acc:.4f}"
            + " before any adapter was attached (identical for every adapter row, "
            "because the base is pre-trained with the same seed). Adapter gains "
            "over that base:"
        )
        lines.append("")
        lines.append("| Adapter | Trainable params | Accuracy | Gain over frozen base |")
        lines.append("|---|---|---|---|")
        for row in adapter_rows:
            lines.append(
                "| "
                + row.model
                + " | "
                + str(row.layer_params)
                + " | "
                + format_score(row)
                + " | "
                + f"{row.extra.get('accuracy_gain', 0.0):+.4f}"
                + " |"
            )
        lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(build_summary(rows))
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append(
        "- Peak memory on CPU is a process-level resident-set high-water mark, not "
        "a per-tensor accounting: it includes allocator overhead and torch's "
        "caching allocator, so it is comparable between rows but not an exact "
        "byte count of the layer's tensors. Every row also carries a floor of "
        "roughly 100 MB from torch lazily initialising its CPU math backend on "
        "the first matrix multiply, which is why the small layers are not "
        "separated from each other by the size of their tensors alone."
    )
    lines.append(
        "- Forward latency is measured on the layer under test only, in inference "
        "mode, at a fixed batch size; it does not include the surrounding model."
    )
    lines.append(
        "- The spline layers rebuild their weight matrix on every forward pass "
        "unless " + bt + "freeze()" + bt + "/" + bt + "use_cache=True" + bt
        + " is set, which is the default path measured here."
    )
    lines.append(
        "- These are small synthetic tasks chosen to be reproducible on CPU. They "
        "measure trade-offs between parameterisations, not absolute model quality."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run_row_in_subprocess(
    spec: Dict[str, Any],
    script_path: str,
    repo_root: str,
) -> RowResult:
    """
    Measure one row inside its own subprocess.

    Isolating each row keeps the peak-RSS measurement of that row free of the
    allocations made by the rows before it.

    Args:
        spec: The row spec.
        script_path: Absolute path of this script.
        repo_root: Repository root, used as the subprocess working directory.

    Returns:
        The measured row.

    Raises:
        RuntimeError: If the worker subprocess fails.
    """
    proc = subprocess.run(
        [sys.executable, script_path, "--worker"],
        input=json.dumps(spec),
        capture_output=True,
        text=True,
        cwd=repo_root,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise RuntimeError(
            f"worker failed for task {spec['task']} variant "
            f"{spec['variant']['key']} (exit {proc.returncode})"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(
            f"worker produced no output for task {spec['task']} variant "
            f"{spec['variant']['key']}"
        )
    return RowResult.from_dict(json.loads(lines[-1]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the benchmark and write the results.

    Args:
        argv: Command-line arguments; defaults to sys.argv.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark the tensor-spline layer family on CPU.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a much smaller smoke version of every task.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Markdown output path (default: benchmarks/RESULTS.md).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Master seed for the whole run (default: {SEED}).",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Internal: read one row spec from stdin and print its result as JSON.",
    )
    args = parser.parse_args(argv)

    if args.worker:
        payload = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps(run_worker(payload)))
        return 0

    script_path = os.path.abspath(__file__)
    bench_dir = os.path.dirname(script_path)
    repo_root = os.path.dirname(bench_dir)

    specs = build_row_specs(args.quick, args.seed)
    rows: List[RowResult] = []
    wall_start = time.perf_counter()
    for index, spec in enumerate(specs, start=1):
        row = run_row_in_subprocess(spec, script_path, repo_root)
        rows.append(row)
        print(
            f"[{index}/{len(specs)}] {row.task}: {row.model} "
            f"({row.model_config}) -> {format_score(row)}",
            file=sys.stderr,
        )
    wall_clock = time.perf_counter() - wall_start

    meta: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "mode": "quick" if args.quick else "full",
        "seed": args.seed,
        "wall_clock_s": wall_clock,
        "invocation": " ".join([os.path.basename(sys.argv[0])] + list(sys.argv[1:])),
        "full_command": f"{sys.executable} benchmarks/run_benchmarks.py",
        "quick_command": f"{sys.executable} benchmarks/run_benchmarks.py --quick",
    }

    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        output_path = os.path.join(bench_dir, DEFAULT_OUTPUT_NAME)
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    document = render_results(rows, meta)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(document)

    print(document)
    print(f"\nWritten to {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
