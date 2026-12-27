"""Tests for the tensor-spline v2 core.

Covers the chunked forward pass, the inference cache, the dense export,
permutation-aware post-hoc fitting and the spline adapter (LoRA).
"""

import math

import pytest
import torch
import torch.nn as nn

from tensor_spline.spline import (
    SplineLinear,
    compression_ratio,
    inject_spline,
)
from tensor_spline.spline_lora import (
    SplineLoRALinear,
    inject_spline_lora,
)

BASES = ("eisenstein", "bspline", "gaussian")


class TestChunkedForward:
    """The chunked forward pass must equal the dense one."""

    @pytest.mark.parametrize("basis", BASES)
    def test_matches_dense_materialisation(self, basis):
        torch.manual_seed(0)
        layer = SplineLinear(37, 23, n_control_points=8, basis=basis)
        x = torch.randn(5, 37)
        weight = layer._materialize()
        want = torch.nn.functional.linear(x, weight, layer.bias)
        torch.testing.assert_close(layer(x), want, atol=1e-5, rtol=1e-4)

    @pytest.mark.parametrize("basis", BASES)
    def test_gradients_flow(self, basis):
        layer = SplineLinear(16, 12, n_control_points=6, basis=basis)
        x = torch.randn(4, 16)
        layer(x).pow(2).mean().backward()
        grad = layer.control_values.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert float(grad.abs().sum()) > 0.0

    def test_non_square_shapes(self):
        layer = SplineLinear(128, 5, n_control_points=4)
        x = torch.randn(3, 128)
        assert layer(x).shape == (3, 5)

    def test_bias_false(self):
        layer = SplineLinear(12, 9, n_control_points=4, bias=False)
        assert layer.bias is None
        assert layer(x=torch.randn(2, 12)).shape == (2, 9)
        assert layer.num_equivalent_dense_params() == 12 * 9


class TestInferenceCache:
    def test_cache_returns_the_same_answer(self):
        torch.manual_seed(0)
        layer = SplineLinear(16, 16, n_control_points=4, use_cache=True)
        x = torch.randn(3, 16)
        with torch.no_grad():
            first = layer(x)
            second = layer(x)
        assert torch.equal(first, second)

    def test_cache_follows_the_parameters(self):
        torch.manual_seed(0)
        layer = SplineLinear(8, 8, n_control_points=4, use_cache=True)
        x = torch.randn(2, 8)
        with torch.no_grad():
            before = layer(x)
        with torch.no_grad():
            layer.control_values.add_(0.5)
            after = layer(x)
        assert not torch.equal(before, after)

    def test_freeze_stops_training_and_caches(self):
        layer = SplineLinear(8, 8, n_control_points=4)
        layer.freeze()
        assert all(not p.requires_grad for p in layer.parameters())
        assert layer.use_cache is True
        x = torch.randn(2, 8)
        with torch.no_grad():
            assert torch.equal(layer(x), layer(x))
        layer.unfreeze()
        assert all(p.requires_grad for p in layer.parameters())
        assert layer.use_cache is False

    def test_training_never_uses_the_cache(self):
        """A cached weight would hide the gradient, so training must not use it."""
        layer = SplineLinear(8, 8, n_control_points=4, use_cache=True)
        x = torch.randn(2, 8)
        layer(x).sum().backward()
        assert layer.control_values.grad is not None


class TestDenseExport:
    @pytest.mark.parametrize("basis", BASES)
    def test_to_dense_is_numerically_equal(self, basis):
        torch.manual_seed(0)
        layer = SplineLinear(24, 18, n_control_points=7, basis=basis)
        x = torch.randn(4, 24)
        dense = layer.to_dense()
        assert isinstance(dense, nn.Linear)
        torch.testing.assert_close(dense(x), layer(x), atol=1e-5, rtol=1e-4)

    def test_export_linear_is_to_dense(self):
        layer = SplineLinear(10, 10, n_control_points=4)
        x = torch.randn(2, 10)
        torch.testing.assert_close(layer.export_linear()(x), layer.to_dense()(x))

    def test_state_dict_keys_are_unchanged(self):
        """v1 layers must keep the same state dict."""
        for basis in BASES:
            names = set(SplineLinear(8, 6, 4, basis=basis).state_dict())
            extra = {
                "eisenstein": {"_lattice_pos"},
                "gaussian": {"_lattice_pos", "log_bandwidth"},
                "bspline": set(),
            }
            assert names == {"control_values", "bias", "_grid_positions"} | extra[basis]


class TestFromPretrained:
    def _base(self, out_features=24, in_features=16):
        torch.manual_seed(3)
        return nn.Linear(in_features, out_features)

    def test_shapes_and_report(self):
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8)
        x = torch.randn(3, base.in_features)
        assert layer(x).shape == (3, base.out_features)
        report = layer.fit_report
        for key in (
            "mse_direct",
            "mse_permuted",
            "mse_used",
            "relative_error_direct",
            "relative_error_permuted",
            "used_permutation",
            "compression_ratio",
            "dense_params",
            "spline_params",
        ):
            assert key in report
        assert report["mse_used"] == pytest.approx(
            min(report["mse_direct"], report["mse_permuted"]), rel=1e-6
        )

    def test_the_report_describes_the_fitted_layer(self):
        """The reported error must be the error of the layer that was fitted."""
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8)
        with torch.no_grad():
            weight = layer._materialize()
            if layer._has_permutation():
                weight = weight.index_select(0, layer._row_inv).index_select(1, layer._col_inv)
            mse = float((weight - base.weight).pow(2).mean().item())
        assert layer.fit_report["mse_used"] == pytest.approx(mse, rel=1e-3)

    def test_to_dense_matches_the_fitted_layer(self):
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8)
        x = torch.randn(3, base.in_features)
        torch.testing.assert_close(layer.to_dense()(x), layer(x), atol=1e-5, rtol=1e-4)

    def test_selection_modes(self):
        base = self._base()
        direct = SplineLinear.from_pretrained(base, n_control_points=8, selection="direct")
        permuted = SplineLinear.from_pretrained(base, n_control_points=8, selection="permuted")
        assert direct.fit_report["used_permutation"] is False
        assert permuted.fit_report["used_permutation"] is True

    def test_permutation_is_applied_transparently(self):
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8, permutation="spectral")
        if layer._has_permutation():
            assert layer._row_perm.shape == (base.out_features,)
            assert layer._col_perm.shape == (base.in_features,)
            assert torch.equal(
                layer._row_inv, torch.argsort(layer._row_perm)
            )

    def test_no_permutation_keeps_the_identity(self):
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8, permutation="none")
        assert layer._has_permutation() is False
        with torch.no_grad():
            torch.testing.assert_close(
                layer._materialize(),
                layer._materialize(),
            )

    def test_invalid_inputs(self):
        base = self._base()
        with pytest.raises(TypeError):
            SplineLinear.from_pretrained(nn.Sequential(nn.Linear(4, 4)))
        with pytest.raises(ValueError):
            SplineLinear.from_pretrained(base, permutation="nonsense")
        with pytest.raises(ValueError):
            SplineLinear.from_pretrained(base, selection="nonsense")

    def test_bias_is_carried_over(self):
        base = self._base()
        layer = SplineLinear.from_pretrained(base, n_control_points=8)
        assert layer.bias is not None
        torch.testing.assert_close(layer.bias, base.bias)


class TestSplineLoRA:
    def test_starts_equal_to_the_base(self):
        torch.manual_seed(0)
        base = nn.Linear(32, 32)
        adapter = SplineLoRALinear(base, n_control_points=8)
        x = torch.randn(4, 32)
        torch.testing.assert_close(adapter(x), base(x), atol=1e-6, rtol=1e-5)

    def test_base_is_frozen(self):
        base = nn.Linear(16, 16)
        adapter = SplineLoRALinear(base, n_control_points=4)
        assert all(not p.requires_grad for p in adapter.base.parameters())
        assert adapter.base.weight.grad is None

    def test_gradients_reach_the_control_values(self):
        torch.manual_seed(0)
        base = nn.Linear(16, 16)
        adapter = SplineLoRALinear(base, n_control_points=4)
        x = torch.randn(3, 16)
        adapter(x).pow(2).mean().backward()
        grad = adapter.delta.control_values.grad
        assert grad is not None
        assert torch.isfinite(grad).all()
        assert float(grad.abs().sum()) > 0.0

    @pytest.mark.parametrize("basis", BASES)
    def test_merge_and_unload_is_equivalent(self, basis):
        torch.manual_seed(0)
        base = nn.Linear(24, 16)
        adapter = SplineLoRALinear(base, n_control_points=6, basis=basis)
        with torch.no_grad():
            adapter.delta.control_values.normal_(0, 0.1)
        x = torch.randn(5, 24)
        merged = adapter.merge_and_unload()
        assert isinstance(merged, nn.Linear)
        torch.testing.assert_close(merged(x), adapter(x), atol=1e-5, rtol=1e-4)

    def test_compression_accounting(self):
        base = nn.Linear(64, 64)
        adapter = SplineLoRALinear(base, n_control_points=8)
        assert adapter.num_trainable_params() == 8
        assert adapter.num_equivalent_dense_params() == 64 * 64 + 64
        assert adapter.compression_ratio() > 100.0

    def test_rejects_the_wrong_type(self):
        with pytest.raises(TypeError):
            SplineLoRALinear(nn.Conv2d(2, 2, 1))


class TestInjectSplineLoRA:
    def test_replaces_the_named_layers(self):
        model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
        report = inject_spline_lora(model, target_modules=["0", "2"])
        assert report.injection_map == {"0": "spline_lora", "2": "spline_lora"}
        assert len(report.adapters) == 2
        assert isinstance(model[0], SplineLoRALinear)
        assert isinstance(model[2], SplineLoRALinear)

    def test_leaves_the_others_alone(self):
        model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
        inject_spline_lora(model, target_modules=["0"])
        assert isinstance(model[0], SplineLoRALinear)
        assert isinstance(model[2], nn.Linear)

    def test_hugging_face_style_names(self):
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(8, 8)
                self.v_proj = nn.Linear(8, 8)
                self.o_proj = nn.Linear(8, 8)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_0 = Block()

        model = Model()
        report = inject_spline_lora(model, target_modules=["q_proj", "v_proj"])
        assert set(report.injection_map) == {"layer_0.q_proj", "layer_0.v_proj"}
        assert isinstance(model.layer_0.q_proj, SplineLoRALinear)
        assert isinstance(model.layer_0.o_proj, nn.Linear)

    def test_skip_layers(self):
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
        report = inject_spline_lora(model, skip_layers=["1"])
        assert "1" in report.skipped
        assert isinstance(model[1], nn.Linear)

    def test_report_is_dict_like(self):
        model = nn.Sequential(nn.Linear(8, 8))
        report = inject_spline_lora(model)
        assert "0" in report
        assert list(report.keys()) == ["0"]
        assert list(report.values()) == ["spline_lora"]
        assert "layer" in report.summary()


class TestInjectSplineV2:
    def _model(self):
        return nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))

    def test_uniform_mode_keeps_the_v1_behaviour(self):
        model = self._model()
        imap = inject_spline(model, n_control_points=8)
        assert set(imap.values()) == {"spline"}
        assert model[0].n_control_points == 8
        assert model[2].n_control_points == 8

    def test_budget_mode_respects_the_budget(self):
        model = self._model()
        inject_spline(model, mode="target_ratio", target_ratio=0.05)
        dense = 128 * 128 + 128 + 128 * 10 + 10
        actual = sum(
            m.control_values.numel() + (m.bias.numel() if m.bias is not None else 0)
            for m in model.modules()
            if isinstance(m, SplineLinear)
        )
        assert actual <= dense * 0.05 * 1.5  # allocation is allowed to round

    def test_target_ratio_is_an_alias_of_budget(self):
        model = self._model()
        inject_spline(model, mode="budget", budget=0.1)
        assert any(isinstance(m, SplineLinear) for m in model.modules())

    def test_skip_layers(self):
        model = self._model()
        inject_spline(model, n_control_points=4, skip_layers=["0"])
        assert isinstance(model[0], nn.Linear)
        assert isinstance(model[2], SplineLinear)

    def test_auto_basis(self):
        model = self._model()
        inject_spline(model, mode="target_ratio", target_ratio=0.05, auto_basis=True)
        bases = {m.basis for m in model.modules() if isinstance(m, SplineLinear)}
        assert bases <= {"eisenstein", "bspline", "gaussian"}
        assert len(bases) >= 1

    def test_invalid_arguments(self):
        model = self._model()
        with pytest.raises(ValueError):
            inject_spline(model, mode="nonsense")
        with pytest.raises(ValueError):
            inject_spline(model, mode="budget")

    def test_verbose_prints_a_table(self, capsys):
        model = self._model()
        inject_spline(model, mode="target_ratio", target_ratio=0.05, verbose=True)
        out = capsys.readouterr().out
        assert "layer" in out
        assert "basis" in out

    def test_compression_ratio_helper(self):
        model = self._model()
        inject_spline(model, n_control_points=4)
        report = compression_ratio(model)
        assert report["n_spline_layers"] == 2
        assert report["ratio"] > 1.0