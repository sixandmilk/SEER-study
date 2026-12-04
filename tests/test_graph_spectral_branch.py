"""Integration tests for SEER's fixed-basis Graph Spectral Branch."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from ts_benchmark.baselines.seer.graph_spectral.spectral_cache import CacheInvalidError
from ts_benchmark.baselines.seer.layers.Embed import AugmentedEmbedding
from ts_benchmark.baselines.seer.layers.graph_spectral_branch import (
    GatedResidualFusion,
    GraphSpectralBranch,
)
from ts_benchmark.baselines.seer.models.seer_model import SEERModel
from ts_benchmark.baselines.seer.seer import SEER


ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "checkpoints/graph_spectral/WF151"
DATA_PATH = ROOT / "dataset/forecasting/WF151.csv"
METADATA = json.loads((CACHE_DIR / "metadata.json").read_text(encoding="utf-8"))
CHANNEL_ORDER = METADATA["graph_config"]["training"]["model_channel_order"]


def _config(**overrides):
    values = {
        "enc_in": 151,
        "seq_len": 96,
        "pred_len": 2,
        "patch_len": 16,
        "stride": 8,
        "d_model": 16,
        "d_score": 4,
        "d_ff": 32,
        "n_heads": 4,
        "factor": 3,
        "dropout": 0.0,
        "head_dropout": 0.0,
        "activation": "gelu",
        "output_attention": False,
        "e_layers": 1,
        "num_experts": 2,
        "noisy_gating": False,
        "k": 1,
        "CI": True,
        "scaling": 1,
        "score_threshold": 0,
        "graph_spectral_enabled": True,
        "graph_hidden_dim": 4,
        "graph_spectral_cache_dir": str(CACHE_DIR),
        "graph_spectral_data_path": str(DATA_PATH),
        "graph_spectral_target_channel": [-1],
        "model_channel_order": CHANNEL_ORDER,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class GraphSpectralBranchTest(unittest.TestCase):
    def _branch(self, **overrides):
        values = {
            "d_model": 16,
            "graph_hidden_dim": 4,
            "channel_count": 151,
            "patch_count": 12,
            "seq_len": 96,
            "patch_len": 16,
            "stride": 8,
            "graph_k": 10,
            "cache_dir": CACHE_DIR,
            "data_path": DATA_PATH,
            "channel_order": CHANNEL_ORDER,
            "target_channel": [-1],
        }
        values.update(overrides)
        return GraphSpectralBranch(**values)

    def _embedding(self, config):
        return AugmentedEmbedding(
            config,
            config.d_model,
            config.patch_len,
            config.stride,
            config.stride,
            config.dropout,
        )

    def test_branch_shape_gradient_and_fixed_basis(self):
        branch = self._branch()
        h0 = torch.randn(1, 1812, 16, requires_grad=True)
        output = branch(h0)
        self.assertEqual(output.shape, h0.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(h0.grad).all())
        self.assertFalse(branch.eigenvectors.requires_grad)
        self.assertIsNone(branch.eigenvectors.grad)
        self.assertNotIn("eigenvectors", dict(branch.named_parameters()))
        self.assertTrue(
            torch.equal(branch.band_masks.sum(dim=0), torch.ones(1812))
        )

    def test_node_dimension_matches_channel_patch_layout(self):
        branch = self._branch()
        self.assertEqual(branch.channel_count, 151)
        self.assertEqual(branch.patch_count, 12)
        self.assertEqual(branch.node_count, 1812)
        self.assertEqual(branch.eigenvectors.shape, (1812, 1812))
        self.assertEqual(branch.eigenvalues.shape, (1812,))
        self.assertEqual(branch.band_masks.shape, (3, 1812))
        self.assertEqual(branch.graph_hidden_dim, 4)
        with self.assertRaises(ValueError):
            branch(torch.randn(1, 1811, 16))
        with self.assertRaises(ValueError):
            branch(torch.randn(1, 1812, 17))

    def test_bands_cover_all_modes_and_reconstruct_input(self):
        branch = self._branch()
        masks = branch.band_masks
        for mode in range(1812):
            self.assertEqual(int(masks[:, mode].sum().item()), 1)
        torch.manual_seed(0)
        h0 = torch.randn(2, 1812, 16)
        with torch.no_grad():
            z = branch.input_projection(h0)
            z_spec = torch.einsum("vm,bvh->bmh", branch.eigenvectors, z)
            band_spec = z_spec.unsqueeze(1) * masks.unsqueeze(0).unsqueeze(-1)
            band_nodes = torch.einsum("vm,bkmh->bvkh", branch.eigenvectors, band_spec)
            identity = torch.einsum("mv,nv->mn", branch.eigenvectors, branch.eigenvectors)
        self.assertTrue(
            torch.allclose(identity, torch.eye(1812), atol=1e-4),
            msg="Cached eigenvectors must be orthonormal",
        )
        self.assertTrue(torch.allclose(band_nodes.sum(dim=2), z, atol=1e-4))
        self.assertTrue(torch.isfinite(band_nodes).all())

    def test_branch_parameter_gradients(self):
        branch = self._branch()
        branch.train()
        h0 = torch.randn(2, 1812, 16)
        branch(h0).square().mean().backward()
        for name in (
            "input_projection.weight",
            "input_projection.bias",
            "router.weight",
            "router.bias",
            "output_projection.weight",
            "output_projection.bias",
        ):
            parameter = dict(branch.named_parameters())[name]
            self.assertIsNotNone(parameter.grad, msg=name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), msg=name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, msg=name)

    def test_channel_order_mismatch_is_rejected(self):
        wrong_order = list(CHANNEL_ORDER)
        wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
        with self.assertRaises(CacheInvalidError):
            self._branch(channel_order=wrong_order)

    def test_channel_or_patch_count_mismatch_is_rejected(self):
        with self.assertRaises(CacheInvalidError):
            self._branch(channel_count=150)
        with self.assertRaises(CacheInvalidError):
            self._branch(patch_count=13)

    def test_missing_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(CacheInvalidError):
                self._branch(cache_dir=Path(temp_dir))

    def test_corrupted_cache_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_cache = Path(temp_dir)
            shutil.copy2(CACHE_DIR / "metadata.json", temp_cache / "metadata.json")
            with np.load(CACHE_DIR / "arrays.npz", allow_pickle=False) as loaded:
                arrays = {name: loaded[name] for name in loaded.files}
            arrays["eigenvectors"] = arrays["eigenvectors"][:-1, :-1]
            np.savez_compressed(temp_cache / "arrays.npz", **arrays)
            with self.assertRaises(CacheInvalidError):
                self._branch(cache_dir=temp_cache)

    def test_gated_residual_fusion_shape_and_gradients(self):
        fusion = GatedResidualFusion(16)
        self.assertTrue(
            torch.allclose(fusion.gate[-1].bias, torch.full((16,), -2.0))
        )
        h_seer = torch.randn(2, 10, 16, requires_grad=True)
        h_graph = torch.randn(2, 10, 16, requires_grad=True)
        output = fusion(h_seer, h_graph)
        self.assertEqual(output.shape, h_seer.shape)
        output.mean().backward()
        self.assertIsNotNone(h_seer.grad)
        self.assertIsNotNone(h_graph.grad)
        for name, parameter in fusion.named_parameters():
            self.assertIsNotNone(parameter.grad, msg=name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), msg=name)
        with self.assertRaises(ValueError):
            fusion(torch.randn(2, 10, 16), torch.randn(2, 11, 16))

    def test_augmented_embedding_preserves_public_shape(self):
        config = _config()
        embedding = self._embedding(config).eval()
        x_enc = torch.randn(1, 151, 96)
        x_mark = torch.randn(1, 96, 4)
        with torch.no_grad():
            output, importance = embedding(x_enc, x_mark)
        self.assertEqual(output.shape, (151, 13, 16))
        self.assertEqual(importance.ndim, 0)
        self.assertTrue(torch.isfinite(output).all())

    def test_augmented_embedding_backward_gradients(self):
        config = _config()
        embedding = self._embedding(config)
        embedding.train()
        output, importance = embedding(torch.randn(2, 151, 96), torch.randn(2, 96, 4))
        loss = output.square().mean() + importance
        loss.backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(importance).all())
        groups = {
            "original_seer": embedding.cluster,
            "graph_branch": embedding.graph_spectral_branch,
            "fusion": embedding.gated_residual_fusion,
            "value_embedding": embedding.value_embedding,
        }
        # ``W_h`` is declared by the upstream SEER MoE but never used in its
        # forward path, and the ``noise`` encoder is only reached when
        # ``noisy_gating`` is enabled (it is disabled in this test config).
        # Both are pre-existing upstream behaviors, not regressions.
        known_unused = {"original_seer.W_h"}
        known_unused_prefixes = ("original_seer.noise.",)
        for group_name, module in groups.items():
            for name, parameter in module.named_parameters():
                qualified = f"{group_name}.{name}"
                if qualified in known_unused or qualified.startswith(
                    known_unused_prefixes
                ):
                    self.assertIsNone(parameter.grad, msg=qualified)
                    continue
                self.assertIsNotNone(parameter.grad, msg=qualified)
                self.assertTrue(
                    torch.isfinite(parameter.grad).all(), msg=qualified
                )

    def test_graph_branch_is_opt_in_for_existing_seer_configs(self):
        config = _config(
            graph_spectral_enabled=False,
            graph_spectral_cache_dir=None,
            graph_spectral_data_path=None,
            model_channel_order=None,
        )
        embedding = self._embedding(config).eval()
        self.assertFalse(embedding.graph_spectral_enabled)
        self.assertFalse(hasattr(embedding, "graph_spectral_branch"))
        self.assertFalse(hasattr(embedding, "gated_residual_fusion"))
        with torch.no_grad():
            output, importance = embedding(
                torch.randn(1, 151, 96), torch.randn(1, 96, 4)
            )
        self.assertEqual(output.shape, (151, 13, 16))
        self.assertEqual(importance.ndim, 0)

    def test_disabled_branch_reproduces_original_seer_output(self):
        torch.manual_seed(0)
        config_off = _config(
            graph_spectral_enabled=False,
            graph_spectral_cache_dir=None,
            graph_spectral_data_path=None,
            model_channel_order=None,
        )
        config_on = _config()
        disabled = self._embedding(config_off).eval()
        enabled = self._embedding(config_on).eval()
        enabled.load_state_dict(disabled.state_dict(), strict=False)
        with torch.no_grad():
            for parameter in enabled.graph_spectral_branch.parameters():
                parameter.zero_()
            for parameter in enabled.gated_residual_fusion.parameters():
                parameter.zero_()
        x_enc = torch.randn(1, 151, 96)
        x_mark = torch.randn(1, 96, 4)
        with torch.no_grad():
            output_off, importance_off = disabled(x_enc, x_mark)
            output_on, importance_on = enabled(x_enc, x_mark)
        self.assertTrue(
            torch.allclose(output_on, output_off, atol=1e-6, rtol=1e-6),
            msg="Zeroed graph branch must reduce to the original SEER embedding",
        )
        self.assertTrue(
            torch.allclose(importance_on, importance_off, atol=1e-6, rtol=1e-6)
        )
        self.assertTrue(
            set(dict(disabled.named_parameters()))
            <= set(dict(enabled.named_parameters()))
        )

    def test_prediction_plugin_with_frozen_backbone(self):
        backbone = SEERModel(_config(graph_spectral_enabled=False)).eval()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "backbone.pt"
            torch.save(backbone.state_dict(), checkpoint)
            model = SEERModel(_config(
                graph_spectral_placement="prediction",
                graph_spectral_backbone_checkpoint=str(checkpoint),
            )).train()

        plugin = model.graph_prediction_plugin
        self.assertFalse(model.augmented_embedding.graph_spectral_enabled)
        self.assertFalse(model.augmented_embedding.training)
        self.assertTrue(plugin.training)
        history = torch.randn(1, 96, 151)
        marks = torch.randn(1, 96, 4)
        with torch.no_grad():
            expected, _ = backbone(history, marks)
        self.assertEqual(plugin.patch_count, 1)
        self.assertEqual(plugin.pad_steps, 2)
        identity = plugin.graph_spectral_branch.eigenvectors.clone()
        plugin.fit_basis([expected])
        self.assertFalse(torch.equal(plugin.graph_spectral_branch.eigenvectors, identity))
        self.assertIn("graph_spectral_branch.eigenvectors", plugin.state_dict())
        with patch.object(plugin, "embed_prediction", wraps=plugin.embed_prediction) as embed:
            predicted, _ = model(history, marks)
        torch.testing.assert_close(embed.call_args.args[0], expected.transpose(1, 2))
        self.assertEqual(predicted.shape, expected.shape)
        self.assertTrue(torch.isfinite(predicted).all())
        self.assertFalse(torch.allclose(predicted, expected))
        predicted.square().mean().backward()
        self.assertIsNotNone(plugin.graph_gate.grad)
        self.assertIsNotNone(plugin.linear_gate.grad)
        self.assertIsNone(model.head.linear.weight.grad)

        with torch.no_grad():
            plugin.graph_gate.fill_(-100)
            plugin.linear_gate.fill_(-100)
            predicted, _ = model.eval()(history, marks)
        torch.testing.assert_close(predicted, expected)

    def test_seer_model_forward_interface_is_unchanged(self):
        model = SEERModel(_config()).eval()
        input_tensor = torch.randn(1, 96, 151)
        input_mark = torch.randn(1, 96, 4)
        with torch.no_grad():
            output, importance = model(input_tensor, input_mark)
        self.assertEqual(output.shape, (1, 2, 151))
        self.assertEqual(importance.ndim, 0)
        self.assertTrue(torch.isfinite(output).all())

    def test_graph_branch_works_for_all_short_horizons(self):
        for pred_len in (1, 2, 4, 8, 16, 20):
            with self.subTest(pred_len=pred_len):
                config = _config(pred_len=pred_len)
                embedding = self._embedding(config).eval()
                with torch.no_grad():
                    output, _ = embedding(
                        torch.randn(1, 151, 96), torch.randn(1, 96, 4)
                    )
                self.assertEqual(output.shape, (151, 13, 16))
                self.assertTrue(torch.isfinite(output).all())



class EnergyRouterTest(unittest.TestCase):
    def _model(self, enabled, *, band_mode="fixed_index", eigenvalues=None):
        # Two channels and three patches per channel, with a known orthogonal basis.
        config = _config(
            enc_in=2, seq_len=8, patch_len=4, stride=4,
            model_channel_order=["a", "b"], graph_spectral_energy_router=enabled,
            graph_spectral_band_mode=band_mode,
        )
        cache = {
            "arrays": {
                "eigenvectors": np.eye(6, dtype=np.float32),
                "eigenvalues": np.arange(6, dtype=np.float32) if eigenvalues is None
                else np.asarray(eigenvalues, dtype=np.float32),
                "band_masks": np.repeat(np.eye(3, dtype=np.float32), 2, axis=1),
            },
            "metadata": {"node_mapping": [
                {"node_index": i, "channel_index": i // 3, "patch_position": i % 3,
                 "channel_name": config.model_channel_order[i // 3]}
                for i in range(6)
            ]},
        }
        with patch(
            "ts_benchmark.baselines.seer.layers.graph_spectral_branch.load_spectral_cache",
            return_value=cache,
        ):
            return SEERModel(config).eval()

    def test_energy_axis_and_stability(self):
        bands = torch.tensor([0, 200, 400], dtype=torch.float16)
        bands = bands.view(1, 1, 3, 1).expand(2, 6, 3, 32)
        normalize = GraphSpectralBranch.normalized_band_energy
        energy = normalize(bands)
        self.assertEqual(energy.shape, (2, 6, 3))
        self.assertEqual(energy.dtype, torch.float32)
        self.assertTrue(torch.isfinite(energy).all())
        self.assertTrue((energy.diff(dim=-1) > 0).all())
        for value in (0, 2):
            features = normalize(torch.full_like(bands, value))
            torch.testing.assert_close(features, torch.zeros_like(features), atol=2e-4, rtol=0)

    def _check_model(self, device, amp):
        torch.manual_seed(2021)
        f0, model = (self._model(enabled).to(device) for enabled in (False, True))
        state = f0.state_dict()
        f0.load_state_dict(state, strict=True)
        key = "augmented_embedding.graph_spectral_branch.energy_projection.weight"
        with self.assertRaises(RuntimeError):
            model.load_state_dict(state, strict=True)
        model.load_state_dict({**state, key: torch.zeros_like(model.state_dict()[key])}, strict=True)
        self.assertEqual(set(model.state_dict()) - set(state), {key})
        self.assertEqual(sum(p.numel() for p in model.parameters())
                         - sum(p.numel() for p in f0.parameters()), 9)
        x, marks = torch.randn(2, 8, 2, device=device), torch.randn(2, 8, 4, device=device)
        embedding = model.augmented_embedding
        branch = embedding.graph_spectral_branch
        received = []
        hook = branch.energy_projection.register_forward_pre_hook(
            lambda module, args: received.append(args[0])
        )
        softmax = torch.softmax
        routed = []

        def record_softmax(*args, **kwargs):
            weights = softmax(*args, **kwargs)
            routed.append(weights)
            return weights

        with torch.autocast(device_type=device, enabled=amp):
            with patch.object(torch, "softmax", side_effect=record_softmax):
                branch(torch.randn(2, 6, 16, device=device))
            weights, = routed
            self.assertEqual(weights.shape, (2, 6, 3))
            self.assertTrue((weights >= 0).all())
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
            result = model(x, marks)[0]
            torch.testing.assert_close(result, f0(x, marks)[0])
        hook.remove()
        self.assertEqual(received[-1].shape, (2, 6, 3))
        received[-1].retain_grad()
        adapter = SEER(seq_len=8, pred_len=2, loss="MAE")
        adapter.model = model
        _, optimizer = adapter._init_criterion_and_optimizer()
        result.float().square().mean().backward()
        for module in (branch.energy_projection, branch.router, branch.input_projection,
                       branch.output_projection, embedding.gated_residual_fusion):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in module.parameters()))
        self.assertGreater(branch.energy_projection.weight.grad.abs().sum().item(), 0)
        self.assertEqual(received[-1].grad.count_nonzero().item(), 0)
        for fixed in (branch.eigenvectors, branch.eigenvalues, branch.band_masks):
            self.assertFalse(fixed.requires_grad)
            self.assertIsNone(fixed.grad)
        optimizer.step()
        self.assertGreater(branch.energy_projection.weight.abs().sum().item(), 0)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "energy.pt"
            adapter.config.energy_router_checkpoint = str(path)
            batch = (x, torch.randn(2, 2, 2, device=device), marks, marks[:, :2])
            with patch.object(torch.cuda, "is_available", return_value=device == "cuda"):
                loss = adapter.validate([batch, batch], 1, torch.nn.L1Loss())
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(np.isfinite(adapter._energy_validation["validation_mse"]))
            self.assertEqual(len(adapter._energy_validation["router_mean"]), 3)
            adapter.save_checkpoint(model)
            model.eval()
            restored = self._model(True).to(device)
            restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
            with torch.no_grad():
                torch.testing.assert_close(restored(x, marks)[0], model(x, marks)[0])

    def test_model_update_and_checkpoint(self):
        self._check_model("cpu", amp=False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_amp(self):
        self._check_model("cuda", amp=True)

    def _check_soft_bands(self, device):
        torch.manual_seed(11)
        eigenvalues = [0, 0.3, 0.3, 0.7, 0.8, 1]
        fixed, learned = (
            self._model(False, band_mode=mode, eigenvalues=eigenvalues).to(device)
            for mode in ("fixed_soft", "learnable_soft")
        )
        embedding = learned.augmented_embedding
        branch = embedding.graph_spectral_branch
        with torch.no_grad():
            fixed.augmented_embedding.graph_spectral_branch.router.bias.copy_(
                torch.tensor([2., 0., -2.], device=device)
            )
        key = "augmented_embedding.graph_spectral_branch.band_logits"
        self.assertEqual(set(learned.state_dict()) - set(fixed.state_dict()), {key})
        self.assertEqual(learned.state_dict()[key].numel(), 2)
        learned.load_state_dict({**fixed.state_dict(), key: learned.state_dict()[key]}, strict=True)
        torch.testing.assert_close(branch.band_boundaries(), branch.band_logits.new_tensor([.3, .75]))
        masks = branch.frequency_masks()
        self.assertEqual(masks.shape, (3, 6))
        self.assertTrue((masks >= 0).all())
        torch.testing.assert_close(masks.sum(0), torch.ones_like(masks[0]))
        torch.testing.assert_close(masks[:, 1], masks[:, 2])
        self.assertGreater(masks[0, 0], masks[2, 0])
        self.assertGreater(masks[2, -1], masks[0, -1])
        z = torch.randn(2, 6, 4, device=device)
        spec = torch.einsum("vm,bvh->bmh", branch.eigenvectors, z)
        bands = torch.einsum("vm,km,bmh->bvkh", branch.eigenvectors, masks, spec)
        torch.testing.assert_close(bands.sum(2), z)
        x, marks = torch.randn(2, 8, 2, device=device), torch.randn(2, 8, 4, device=device)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            self.assertEqual(branch.frequency_masks().dtype, torch.float32)
            output = learned(x, marks)[0]
            torch.testing.assert_close(output, fixed(x, marks)[0])
        adapter = SEER(seq_len=8, pred_len=2)
        adapter.model = learned
        _, optimizer = adapter._init_criterion_and_optimizer()
        output.float().square().mean().backward()
        self.assertTrue(torch.isfinite(branch.band_logits.grad).all())
        self.assertTrue((branch.band_logits.grad != 0).all())
        for module in (branch.router, branch.input_projection, branch.output_projection,
                       embedding.gated_residual_fusion):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in module.parameters()))
        for fixed_tensor in (branch.frequency_coordinate, branch.eigenvectors, branch.eigenvalues):
            self.assertFalse(fixed_tensor.requires_grad)
            self.assertIsNone(fixed_tensor.grad)
        before = branch.band_boundaries().detach()
        optimizer.step()
        self.assertFalse(torch.equal(before, branch.band_boundaries()))
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "bands.pt"
            adapter.config.spectral_band_checkpoint = str(path)
            adapter.save_checkpoint(learned)
            restored = self._model(False, band_mode="learnable_soft", eigenvalues=eigenvalues).to(device)
            restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
            torch.testing.assert_close(restored(x, marks)[0], learned(x, marks)[0])
            torch.testing.assert_close(restored.augmented_embedding.graph_spectral_branch.band_boundaries(),
                                       branch.band_boundaries())
        with torch.no_grad():
            for logits in (None, [-1e10, 1e10], [1e10, -1e10], [-1e10, -1e10]):
                if logits is not None:
                    branch.band_logits.copy_(branch.band_logits.new_tensor(logits))
                t1, t2 = branch.band_boundaries()
                self.assertTrue(0 < t1 < t2 < 1)
                self.assertTrue(torch.isfinite(branch.frequency_masks()).all())

    def test_soft_bands_cpu(self):
        self._check_soft_bands("cpu")

    def test_fixed_index_matches_legacy_forward(self):
        branch = self._model(False).augmented_embedding.graph_spectral_branch
        h0 = torch.randn(2, 6, 16)
        z = branch.input_projection(h0)
        spec = torch.einsum("vm,bvh->bmh", branch.eigenvectors, z)
        band_spec = spec.unsqueeze(1) * branch.band_masks[None, :, :, None]
        bands = torch.einsum("vm,bkmh->bvkh", branch.eigenvectors, band_spec)
        weights = torch.softmax(branch.router(h0), dim=-1)
        torch.testing.assert_close(
            branch(h0), branch.output_projection((bands * weights.unsqueeze(-1)).sum(2)),
            rtol=0, atol=0,
        )
        self.assertNotIn("band_logits", branch.state_dict())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_soft_bands_amp(self):
        self._check_soft_bands("cuda")

    def test_soft_bands_degenerate_and_fallback(self):
        with self.assertRaisesRegex(ValueError, "non-degenerate"):
            self._model(False, band_mode="fixed_soft", eigenvalues=[0] * 6)
        for mode in ("fixed_soft", "learnable_soft"):
            module = self._model(False, band_mode=mode, eigenvalues=[0, 0, 0, 0, 0, 1])
            branch = module.augmented_embedding.graph_spectral_branch
            torch.testing.assert_close(branch.band_boundaries(), torch.tensor([1/3, 2/3]))


if __name__ == "__main__":
    unittest.main()
