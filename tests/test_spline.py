"""Tests for tensor_spline.spline — EisensteinLattice, SplineLinear, inject_spline."""

import math

import pytest
import torch

from tensor_spline.spline import EisensteinLattice, SplineLinear


class TestEisensteinLattice:
    def test_basic(self):
        lattice = EisensteinLattice(7)
        assert lattice.n_points == 7
        pos = lattice.positions()
        assert pos.shape == (7, 2)

    def test_origin_first(self):
        lattice = EisensteinLattice(7)
        pos = lattice.positions()
        assert torch.allclose(pos[0], torch.zeros(2), atol=1e-6)

    def test_single_point(self):
        lattice = EisensteinLattice(1)
        pos = lattice.positions()
        assert pos.shape == (1, 2)

    def test_invalid_n_points(self):
        with pytest.raises(ValueError):
            EisensteinLattice(0)

    def test_large_lattice(self):
        lattice = EisensteinLattice(64)
        assert lattice.positions().shape == (64, 2)

    def test_nearest_k_accepts_a_plain_sequence(self):
        lattice = EisensteinLattice(7)
        from_list = lattice.nearest_k([0.0, 0.0], k=4)
        from_tensor = lattice.nearest_k(torch.tensor([0.0, 0.0]), k=4)
        assert torch.equal(from_list[1], from_tensor[1])
        assert torch.allclose(from_list[0], from_tensor[0])

    def test_nearest_k_rejects_the_wrong_number_of_coordinates(self):
        lattice = EisensteinLattice(7)
        with pytest.raises(ValueError, match="2 coordinates"):
            lattice.nearest_k([1.0, 2.0, 3.0])


class TestSplineLinear:
    def test_basic(self):
        layer = SplineLinear(32, 16, n_control_points=8)
        x = torch.randn(4, 32)
        y = layer(x)
        assert y.shape == (4, 16)

    def test_compression(self):
        layer = SplineLinear(512, 512, n_control_points=16)
        ratio = layer.compression_ratio()
        assert ratio > 1.0

    def test_internal_materialization(self):
        layer = SplineLinear(32, 16, n_control_points=8)
        W = layer._materialize()
        assert W.shape == (16, 32)

    def test_num_params(self):
        layer = SplineLinear(32, 16, n_control_points=8)
        n = layer.num_trainable_params()
        assert n > 0

    def test_dense_params(self):
        layer = SplineLinear(32, 16, n_control_points=8)
        n = layer.num_equivalent_dense_params()
        assert n == 528  # 32*16 + bias


class TestInjectSpline:
    def test_inject(self):
        from tensor_spline.spline import inject_spline
        model = torch.nn.Sequential(
            torch.nn.Linear(8, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 4),
        )
        inject_spline(model, n_control_points=4)
        has_spline = any(isinstance(m, SplineLinear) for m in model.modules())
        assert has_spline


class TestSeparableBases:
    """The factored bases against the formulas they came from."""

    SHAPES = [(1, 1, 2), (1, 9, 5), (33, 20, 7), (40, 64, 16)]

    @staticmethod
    def _points(layer):
        return layer._grid_positions, layer._lattice_pos

    @pytest.mark.parametrize("inp, out, n", SHAPES)
    def test_bspline_is_grid_sample(self, inp, out, n):
        layer = SplineLinear(inp, out, n, basis="bspline")
        k = math.ceil(math.sqrt(n))
        grid = torch.nn.functional.pad(layer.control_values, (0, k * k - n)).reshape(1, 1, k, k)
        want = torch.nn.functional.grid_sample(
            grid, layer._grid_positions.reshape(1, out, inp, 2),
            mode="bicubic", padding_mode="border", align_corners=True,
        )[0, 0]
        torch.testing.assert_close(layer._materialize(), want, atol=1e-5, rtol=1e-4)
        x = torch.randn(2, 3, inp)
        torch.testing.assert_close(
            layer(x), torch.nn.functional.linear(x, want, layer.bias), atol=1e-4, rtol=1e-4
        )

    @pytest.mark.parametrize("inp, out, n", SHAPES)
    @pytest.mark.parametrize("log_bandwidth", [-1.5, 0.0, 1.0])
    def test_gaussian_is_the_radial_formula(self, inp, out, n, log_bandwidth):
        layer = SplineLinear(inp, out, n, basis="gaussian")
        with torch.no_grad():
            layer.log_bandwidth.fill_(log_bandwidth)
        kernel = torch.exp(
            -torch.cdist(*self._points(layer)) ** 2 / (2 * math.exp(log_bandwidth) ** 2)
        )
        want = (kernel / (kernel.sum(1, keepdim=True) + 1e-8)) @ layer.control_values
        torch.testing.assert_close(
            layer._materialize(), want.reshape(out, inp), atol=1e-4, rtol=1e-3
        )

    @pytest.mark.parametrize("inp, out, n", SHAPES)
    def test_eisenstein_is_inverse_square_distance(self, inp, out, n):
        layer = SplineLinear(inp, out, n)
        kernel = 1 / (torch.cdist(*self._points(layer)) ** 2 + 1e-6)
        want = (kernel / kernel.sum(1, keepdim=True)) @ layer.control_values
        torch.testing.assert_close(
            layer._materialize(), want.reshape(out, inp), atol=1e-4, rtol=1e-3
        )

    @pytest.mark.parametrize("basis", ["eisenstein", "gaussian", "bspline"])
    def test_saved_weights_have_the_same_names(self, basis):
        names = set(SplineLinear(8, 6, 4, basis=basis).state_dict())
        extra = {
            "eisenstein": {"_lattice_pos"},
            "gaussian": {"_lattice_pos", "log_bandwidth"},
            "bspline": set(),
        }
        assert names == {"control_values", "bias", "_grid_positions"} | extra[basis]
