"""Tests for tensor_spline.spline_conv and tensor_spline.spline_embedding."""

from __future__ import annotations

import pathlib

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_spline import spline_conv, spline_embedding
from tensor_spline.spline_conv import SplineConv2d
from tensor_spline.spline_embedding import SplineEmbedding


class TestSplineConv2dShapes:
    """Shapes and values against torch.nn.functional.conv2d."""

    @pytest.mark.parametrize(
        "stride,padding,dilation,groups",
        [
            (1, 0, 1, 1),
            (2, 1, 1, 1),
            (1, 1, 2, 1),
            (1, 1, 1, 2),
        ],
    )
    def test_matches_conv2d_with_the_same_weights(self, stride, padding, dilation, groups):
        layer = SplineConv2d(
            4, 6, 3, stride=stride, padding=padding, dilation=dilation, groups=groups
        )
        dense = layer.to_dense()
        x = torch.randn(2, 4, 12, 12)

        out = layer(x)
        reference = F.conv2d(
            x,
            dense.weight,
            dense.bias,
            dense.stride,
            dense.padding,
            dense.dilation,
            dense.groups,
        )

        assert out.shape == reference.shape
        assert out.shape == dense(x).shape
        assert torch.allclose(out, reference, atol=1e-6)

        kh = kw = 3
        assert kh == kw
        expected = (12 + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
        assert out.shape == (2, 6, expected, expected)

    def test_non_square_kernel_shape(self):
        layer = SplineConv2d(2, 3, (3, 5), padding=1)
        out = layer(torch.randn(2, 2, 10, 12))
        assert out.shape == (2, 3, 10, 10)

    def test_one_by_one_kernel_keeps_the_grid(self):
        layer = SplineConv2d(3, 4, 1)
        out = layer(torch.randn(2, 3, 7, 9))
        assert out.shape == (2, 4, 7, 9)

    def test_same_padding_matches_torch(self):
        layer = SplineConv2d(2, 3, 3, padding="same")
        dense = layer.to_dense()
        x = torch.randn(2, 2, 7, 7)
        assert torch.allclose(layer(x), dense(x), atol=1e-6)
        assert layer(x).shape[2:] == x.shape[2:]


class TestSplineConv2dToDense:
    """to_dense() must be numerically the same layer."""

    def test_to_dense_type_and_weights(self):
        layer = SplineConv2d(3, 5, 3, stride=2, padding=1, dilation=2)
        dense = layer.to_dense()
        assert isinstance(dense, nn.Conv2d)
        assert torch.allclose(dense.weight, layer._materialize(), atol=1e-6)
        assert torch.allclose(dense.bias, layer.bias, atol=1e-6)
        assert dense.stride == layer.stride
        assert dense.padding == layer._explicit_padding
        assert dense.dilation == layer.dilation
        assert dense.groups == layer.groups

    def test_to_dense_matches_forward(self):
        layer = SplineConv2d(3, 5, 3, padding=1)
        dense = layer.to_dense()
        x = torch.randn(2, 3, 9, 9)
        assert torch.allclose(layer(x), dense(x), atol=1e-6)

    def test_to_dense_without_bias(self):
        layer = SplineConv2d(3, 5, 3, bias=False)
        dense = layer.to_dense()
        assert dense.bias is None
        x = torch.randn(1, 3, 6, 6)
        assert torch.allclose(layer(x), dense(x), atol=1e-6)


class TestSplineConv2dGradients:
    """Gradients must reach the control values."""

    def test_gradient_flows_to_control_values(self):
        layer = SplineConv2d(3, 5, 3)
        x = torch.randn(2, 3, 8, 8, requires_grad=True)
        layer(x).pow(2).mean().backward()

        grad = layer.control_values.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0
        assert x.grad is not None

    def test_gradient_flows_to_gaussian_bandwidth(self):
        layer = SplineConv2d(3, 5, 3, basis="gaussian")
        layer(torch.randn(2, 3, 8, 8)).pow(2).mean().backward()
        assert layer.log_bandwidth.grad is not None
        assert torch.isfinite(layer.log_bandwidth.grad).all()

    def test_gradient_flows_to_bias(self):
        layer = SplineConv2d(3, 5, 3)
        layer(torch.randn(2, 3, 8, 8)).sum().backward()
        assert layer.bias.grad is not None
        assert torch.isfinite(layer.bias.grad).all()


class TestSplineConv2dEdgeCases:
    """Small kernels, few control points, bias and seeding."""

    def test_single_control_point_is_legal(self):
        # One control point is not clamped and does not raise: the
        # interpolation is well defined, it just yields a spatially
        # constant kernel per (out, in) pair.
        layer = SplineConv2d(2, 3, 3, n_control_points=1)
        kernel = layer._materialize()
        assert kernel.shape == (3, 2, 3, 3)
        assert torch.allclose(
            kernel, kernel[:, :, :1, :1].expand_as(kernel), atol=1e-6
        )
        out = layer(torch.randn(1, 2, 6, 6))
        assert out.shape == (1, 3, 4, 4)

    def test_one_by_one_kernel_runs(self):
        layer = SplineConv2d(2, 3, (1, 1))
        assert layer(torch.randn(1, 2, 5, 5)).shape == (1, 3, 5, 5)

    def test_non_square_kernel(self):
        layer = SplineConv2d(2, 3, (3, 5))
        assert layer.kernel_size == (3, 5)
        assert layer(torch.randn(1, 2, 8, 8)).shape == (1, 3, 6, 4)

    def test_bias_false(self):
        layer = SplineConv2d(2, 3, 3, bias=False)
        assert layer.bias is None
        assert layer.to_dense().bias is None
        assert layer.num_equivalent_dense_params() == 3 * 2 * 3 * 3
        assert layer.num_trainable_params() == 3 * 2 * 4

    def test_same_seed_gives_identical_weights(self):
        torch.manual_seed(0)
        first = SplineConv2d(3, 4, 3, seed=7)
        second = SplineConv2d(3, 4, 3, seed=7)
        assert torch.equal(first.control_values, second.control_values)
        assert torch.equal(first._materialize(), second._materialize())

    def test_different_seed_gives_different_weights(self):
        first = SplineConv2d(3, 4, 3, seed=1)
        second = SplineConv2d(3, 4, 3, seed=2)
        assert not torch.equal(first.control_values, second.control_values)

    def test_construction_does_not_touch_the_global_rng(self):
        torch.manual_seed(0)
        before = torch.random.get_rng_state()
        SplineConv2d(3, 4, 3, seed=123)
        after = torch.random.get_rng_state()
        assert torch.equal(before, after)

    def test_default_control_point_count_is_adaptive(self):
        assert SplineConv2d(1, 1, 1).n_control_points == 4
        assert SplineConv2d(1, 1, 3).n_control_points == 4
        assert SplineConv2d(1, 1, 5).n_control_points == 12
        assert SplineConv2d(1, 1, 7).n_control_points == 16
        assert SplineConv2d(1, 1, 11).n_control_points == 16

    def test_groups_control_point_layout(self):
        layer = SplineConv2d(4, 6, 3, groups=2)
        assert layer.control_values.shape == (6, 2, 4)
        assert layer.num_trainable_params() == 6 * 2 * 4 + 6
        assert layer.num_equivalent_dense_params() == 6 * 2 * 3 * 3 + 6

    def test_compression_ratio(self):
        layer = SplineConv2d(64, 64, 3)
        assert layer.compression_ratio() == pytest.approx(
            layer.num_equivalent_dense_params() / layer.num_trainable_params()
        )
        assert layer.compression_ratio() > 1.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"in_channels": 0},
            {"out_channels": 0},
            {"groups": 3},
            {"basis": "bspline"},
            {"n_control_points": 0},
        ],
    )
    def test_invalid_arguments_raise(self, kwargs):
        base = {"in_channels": 4, "out_channels": 6, "kernel_size": 3}
        base.update(kwargs)
        with pytest.raises(ValueError):
            SplineConv2d(**base)

    def test_bad_input_shape_raises(self):
        layer = SplineConv2d(3, 4, 3)
        with pytest.raises(ValueError):
            layer(torch.randn(2, 3, 8))
        with pytest.raises(ValueError):
            layer(torch.randn(2, 5, 8, 8))


class TestSplineEmbedding:
    """Shapes, ranges, density and gradients of the embedding table."""

    def test_one_dimensional_indices(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        out = layer(torch.tensor([0, 3, 9]))
        assert out.shape == (3, 8)

    def test_two_dimensional_indices(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        out = layer(torch.tensor([[0, 1], [2, 3], [4, 5]]))
        assert out.shape == (3, 2, 8)

    def test_three_dimensional_indices(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        out = layer(torch.zeros(2, 3, 4, dtype=torch.long))
        assert out.shape == (2, 3, 4, 8)

    def test_out_of_range_index_raises(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        with pytest.raises(IndexError):
            layer(torch.tensor([10]))
        with pytest.raises(IndexError):
            layer(torch.tensor([-1]))

    def test_to_dense_matches_forward(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        dense = layer.to_dense()
        assert isinstance(dense, nn.Embedding)
        indices = torch.tensor([[0, 1, 2], [3, 4, 5]])
        assert torch.allclose(dense(indices), layer(indices), atol=1e-6)

    def test_gradient_flows_to_control_values(self):
        layer = SplineEmbedding(10, 8, n_control_points=4)
        layer(torch.tensor([0, 1, 2])).pow(2).mean().backward()
        grad = layer.control_values.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0

    def test_parameter_counts(self):
        layer = SplineEmbedding(10000, 256, n_control_points=16)
        assert layer.num_trainable_params() == 10000 * 16
        assert layer.num_equivalent_dense_params() == 10000 * 256
        assert layer.compression_ratio() == pytest.approx(16.0)

    def test_from_dense_round_trip(self):
        source = SplineEmbedding(20, 16, n_control_points=6)
        table = source.to_dense().weight.detach()
        projected = SplineEmbedding.from_dense(table, n_control_points=6)
        indices = torch.arange(20)
        assert torch.allclose(projected(indices), table[indices], atol=1e-4)

    def test_from_dense_accepts_an_nn_embedding(self):
        dense = nn.Embedding(20, 16)
        projected = SplineEmbedding.from_dense(dense, n_control_points=6)
        assert projected.num_embeddings == 20
        assert projected.embedding_dim == 16

    def test_projection_beats_a_random_start(self):
        torch.manual_seed(3)
        table = torch.randn(7, 32)
        projected = SplineEmbedding.from_dense(table, n_control_points=8)
        random_start = SplineEmbedding(7, 32, n_control_points=8, seed=0)
        indices = torch.arange(7)
        projected_error = (projected(indices) - table[indices]).abs().mean()
        random_error = (random_start(indices) - table[indices]).abs().mean()
        assert projected_error < random_error

    def test_single_control_point_is_legal(self):
        layer = SplineEmbedding(6, 5, n_control_points=1)
        out = layer(torch.arange(6))
        assert out.shape == (6, 5)
        assert torch.allclose(out, out[:, :1].expand_as(out), atol=1e-6)

    def test_same_seed_gives_identical_weights(self):
        first = SplineEmbedding(10, 8, n_control_points=4, seed=11)
        second = SplineEmbedding(10, 8, n_control_points=4, seed=11)
        assert torch.equal(first.control_values, second.control_values)

    def test_different_seed_gives_different_weights(self):
        first = SplineEmbedding(10, 8, n_control_points=4, seed=1)
        second = SplineEmbedding(10, 8, n_control_points=4, seed=2)
        assert not torch.equal(first.control_values, second.control_values)

    def test_construction_does_not_touch_the_global_rng(self):
        torch.manual_seed(0)
        before = torch.random.get_rng_state()
        SplineEmbedding(10, 8, n_control_points=4, seed=99)
        after = torch.random.get_rng_state()
        assert torch.equal(before, after)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_embeddings": 0},
            {"embedding_dim": 0},
            {"n_control_points": 0},
            {"basis": "nope"},
        ],
    )
    def test_invalid_arguments_raise(self, kwargs):
        base = {"num_embeddings": 10, "embedding_dim": 8}
        base.update(kwargs)
        with pytest.raises(ValueError):
            SplineEmbedding(**base)

    def test_bad_init_values_raise(self):
        with pytest.raises(ValueError):
            SplineEmbedding(10, 8, init_values=torch.randn(9, 8))
        with pytest.raises(TypeError):
            SplineEmbedding(10, 8, init_values=[[1.0]])


class TestModuleHygiene:
    """The new modules must stay on torch and the standard library."""

    @pytest.mark.parametrize("module", [spline_conv, spline_embedding])
    def test_no_numpy_or_scipy_imports(self, module):
        source = pathlib.Path(module.__file__).read_text(encoding="utf-8")
        assert "import numpy" not in source
        assert "import scipy" not in source
        assert not hasattr(module, "numpy")
        assert not hasattr(module, "scipy")
