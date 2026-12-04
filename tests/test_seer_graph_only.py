import io
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from ts_benchmark.baselines.seer import SEERGraphOnly
from ts_benchmark.baselines.seer.layers.graph_spectral_branch import GraphSpectralBranch
from ts_benchmark.baselines.seer.models.graph_only import SEERGraphOnlyModel
from ts_benchmark.utils.data_processing import split_channel


class GraphOnlyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2021)
        self.order = ["target", "weather", "load"]
        basis = torch.linalg.qr(torch.randn(12, 12)).Q
        self.cache = {
            "arrays": {
                "eigenvectors": basis.numpy(),
                "eigenvalues": np.arange(12, dtype=np.float32),
                "band_masks": np.repeat(np.eye(3, dtype=np.float32), 4, axis=1),
            },
            "metadata": {"node_mapping": [
                dict(node_index=c * 4 + n, channel_index=c,
                     patch_position=n, channel_name=name)
                for c, name in enumerate(self.order) for n in range(4)
            ]},
        }
        loader_patch = patch(
            GraphSpectralBranch.__module__ + ".load_spectral_cache", return_value=self.cache
        )
        self.loader = loader_patch.start()
        self.addCleanup(loader_patch.stop)
        self.history = torch.randn(3, 8, 3) * torch.tensor([2., 3., 5.])
        self.history += torch.tensor([10., -20., 50.])

    def adapter(self, horizon=3):
        adapter = SEERGraphOnly(
            pred_len=horizon, seq_len=8, patch_len=4, stride=2, d_model=8,
            graph_hidden_dim=32, graph_spectral_cache_dir="synthetic",
            graph_spectral_target_channel=[-1], norm=True, revin_affine=True,
            num_epochs=0, loss="MAE",
        )
        return adapter

    def test_node_order_cross_channel_dependency_and_revin(self):
        config = self.adapter().config
        config.enc_in = 3
        config.model_channel_order = self.order
        model = SEERGraphOnlyModel(config, target_index=1).eval()
        with torch.no_grad():
            model.revin.affine_weight.copy_(torch.tensor([0.5, 2., 3.]))
            model.revin.affine_bias.copy_(torch.tensor([2., -4., 6.]))
        with patch.object(model.graph, "forward", wraps=model.graph.forward) as graph:
            prediction = model(self.history)
        mean = self.history.mean(1, keepdim=True)
        scale = (self.history.var(1, unbiased=False, keepdim=True) + model.revin.eps).sqrt()
        normalized = (self.history - mean) / scale * model.revin.affine_weight + model.revin.affine_bias
        patches = torch.stack([
            normalized[:, [min(start + p, 7) for p in range(4)], channel]
            for channel in range(3) for start in (0, 2, 4, 6)
        ], dim=1)
        nodes = model.value_embedding(patches)
        torch.testing.assert_close(graph.call_args.args[0], nodes)
        expected = model.head(model.graph(nodes)[:, 4:8]).unsqueeze(-1)
        expected = (expected + 4) / (2 + model.revin.eps**2)
        torch.testing.assert_close(prediction, expected * scale[..., 1:2] + mean[..., 1:2])
        for channel in (0, 2):
            changed = self.history.clone()
            changed[:, 2, channel] += 9
            self.assertGreater((model(changed) - prediction).abs().max().item(), 1e-4)
        self.assertEqual(set(dict(model.named_children())), {
            "revin", "padding", "value_embedding", "graph", "head",
        })
        self.assertEqual(model.graph.band_mode, "fixed_index")
        self.assertFalse(hasattr(model.graph, "energy_projection"))
        self.assertEqual(self.loader.call_args.kwargs["expected_config"]["training"]["pred_len"], 3)
        config.model_channel_order = self.order[::-1]
        with self.assertRaisesRegex(ValueError, "node_mapping.*input order"):
            SEERGraphOnlyModel(config, target_index=1)

    def test_benchmark_wrapper_update_and_checkpoint(self):
        adapter = self.adapter()
        history = self.history[0].numpy()
        original = pd.DataFrame(
            np.tile(history[:, [1, 2, 0]], (3, 1)),
            columns=["weather", "load", "target"],
            index=pd.date_range("2026-01-01", periods=24, freq="h", name="date"),
        )
        target, exog = split_channel(original, [-1])
        adapter.forecast_fit(target, covariates={"exog": exog})
        model = adapter.model.cpu()
        self.assertEqual(model.target_index, 0)
        criterion, optimizer = adapter._init_criterion_and_optimizer()
        self.assertEqual({id(p) for p in model.parameters()},
                         {id(p) for g in optimizer.param_groups for p in g["params"]})
        output = adapter._process(self.history, None, None, None)["output"]
        self.assertEqual(output.shape, (3, 3, 1))
        loss = criterion(output, torch.zeros_like(output))
        loss.backward()
        for layer in (model.head[1], model.value_embedding, model.graph.input_projection,
                      model.graph.output_projection, model.graph.router):
            gradient = layer.weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertIsNone(model.graph.eigenvectors.grad)
        self.assertFalse(model.graph.eigenvectors.requires_grad)
        optimizer.step()
        self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
        stream = io.BytesIO()
        torch.save(adapter.save_checkpoint(model), stream)
        stream.seek(0)
        restored = adapter._init_model().eval()
        restored.load_state_dict(torch.load(stream, weights_only=True))
        torch.testing.assert_close(restored(self.history), model.eval()(self.history))

        history_ordered = original[self.order].values[-8:]
        expected = model(torch.tensor(adapter.scaler.transform(history_ordered),
                                      dtype=torch.float32).unsqueeze(0)).detach().numpy()
        expected = expected * adapter.scaler.scale_[0] + adapter.scaler.mean_[0]
        batch = unittest.mock.Mock()
        batch.make_batch.return_value = {
            "input": target.values[None, -8:], "covariates": {"exog": exog.values[None, -8:]},
            "time_stamps": target.index.to_numpy()[None, -8:],
        }
        np.testing.assert_allclose(adapter.batch_forecast(3, batch), expected, rtol=1e-5)
        np.testing.assert_allclose(adapter.forecast(3, target, covariates={"exog": exog}),
                                   expected[0], rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA AMP unavailable")
    def test_cuda_amp(self):
        adapter = self.adapter(horizon=1)
        adapter.config.enc_in = 3
        adapter.config.model_channel_order = self.order
        adapter._target_name = "target"
        model = adapter._init_model().cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(self.history[:1].cuda())
            loss = output.square().mean()
        loss.backward()
        self.assertEqual(output.shape, (1, 1, 1))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
