"""CPU-only E4 checks using synthetic patches and a tiny forecasting series."""
import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

from ts_benchmark.baselines.seer.layers.linear_extractor_cluster import xcpd_balance_loss
from ts_benchmark.baselines.seer.seer import SEER


def make_model(**options):
    adapter = SEER(
        seq_len=8, pred_len=2, enc_in=2, d_model=8, d_ff=16, d_score=4,
        n_heads=2, patch_len=4, stride=2, num_experts=8, k=2,
        batch_size=4, num_epochs=2, norm=True, **options,
    )
    adapter.model = adapter._init_model()
    return adapter


class TestE4(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2021)

    def test_balance_values_shapes_and_gradients(self):
        uniform = torch.full((1, 8), 0.125)
        one_hot = torch.eye(8)
        self.assertEqual(xcpd_balance_loss(uniform).item(), 0)
        self.assertAlmostEqual(xcpd_balance_loss(one_hot).item(), math.sqrt(7), places=5)
        probs = torch.cat([uniform, one_hot]).reshape(3, 3, 8).half()
        loss = xcpd_balance_loss(probs)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(loss.item(), 8 * math.sqrt(7) / 9, places=5)
        torch.testing.assert_close(loss, xcpd_balance_loss(probs.reshape(-1, 8)))

        cluster = make_model(moe_balance_type="xcpd")._routing_cluster()
        logits = cluster.gate(torch.randn(11, 4))
        logits.retain_grad()
        xcpd_balance_loss(logits.softmax(-1)).backward()
        for grad in (logits.grad, cluster.gate.distribution_fit.weight.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

    def test_original_and_e4_same_routing_and_prediction(self):
        base = make_model()
        e4 = make_model(moe_balance_type="xcpd", xcpd_balance_weight=0.7,
                        xcpd_balance_eps=1e-4)
        e4.model.load_state_dict(base.model.state_dict())
        features, marks = torch.randn(3, 8, 2), torch.randn(3, 8, 4)
        for training in (True, False):
            predictions, routes, states, losses = [], [], [], []
            state = torch.get_rng_state()
            for adapter in (base, e4):
                adapter.model.train(training)
                adapter._start_epoch_phase()
                cluster = adapter._routing_cluster()
                # Capture exactly the tensors used by this forward, without resampling.
                route = cluster._route_with_probs

                def capture(*args):
                    result = route(*args)
                    routes.append(result)
                    return result

                torch.set_rng_state(state)
                with patch.object(cluster, "_route_with_probs", side_effect=capture):
                    output, aux = adapter.model(features, marks)
                states.append(torch.get_rng_state())
                predictions.append(output)
                losses.append(aux)
                self.assertEqual(output.shape, (3, 2, 2))
                gates, load, selected, probs = routes[-1]
                self.assertEqual(probs.shape, (24, 8))
                self.assertTrue((selected.sum(-1) == 2).all())
                values, ids = probs.topk(2, dim=-1)
                expected = torch.zeros_like(gates).scatter(
                    1, ids, values / (values.sum(1, keepdim=True) + 1e-6)
                )
                torch.testing.assert_close(gates, expected)
                importance = cluster.cv_squared(gates.sum(0))
                if adapter is base:
                    expected_aux = importance + cluster.cv_squared(load)
                else:
                    expected_aux = importance + 0.7 * xcpd_balance_loss(probs, 1e-4)
                torch.testing.assert_close(aux, expected_aux, rtol=0, atol=0)
            self.assertTrue(torch.equal(predictions[0], predictions[1]))
            self.assertTrue(torch.equal(states[0], states[1]))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(*routes)))
            self.assertFalse(torch.equal(losses[0], losses[1]))

    def test_noise_reuse_coefficient_and_top_p(self):
        cluster = make_model(moe_balance_type="xcpd")._routing_cluster()
        x = torch.randn(13, 4)
        noise = torch.randn(13, 8)
        with patch("torch.randn_like", return_value=noise) as sample:
            _, aux = cluster(x, loss_coef=0.25)
            sample.assert_called_once()
        logits = cluster.gate(x) + noise * (cluster.softplus(cluster.noise(x)) + 1e-2)
        probs = logits.softmax(-1)
        values, ids = probs.topk(2, dim=-1)
        gates = torch.zeros_like(probs).scatter(
            1, ids, values / (values.sum(-1, keepdim=True) + 1e-6)
        )
        expected = 0.25 * (cluster.cv_squared(gates.sum(0)) + xcpd_balance_loss(probs))
        torch.testing.assert_close(aux, expected)
        reference_grads = torch.autograd.grad(
            expected, (cluster.gate.distribution_fit.weight, cluster.noise.distribution_fit.weight)
        )
        aux.backward()
        for router, reference in zip((cluster.gate, cluster.noise), reference_grads):
            grad = router.distribution_fit.weight.grad
            torch.testing.assert_close(grad, reference)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)

        cluster = make_model(routing_mode="topp", top_p=0.7)._routing_cluster()
        cluster.eval()
        for p, count in ((0.125, 1), (0.7, 6), (1.0, 8)):
            cluster.top_p = p
            gates, load, selected = cluster._route(torch.zeros_like(x), False)
            self.assertTrue((selected.sum(1) == count).all())
            self.assertTrue(torch.equal(load, selected.sum(0)))
            torch.testing.assert_close(gates.sum(1), torch.ones(len(x)))
        output, aux = cluster(x)
        (output.square().mean() + aux).backward()
        self.assertTrue(torch.isfinite(cluster.gate.distribution_fit.weight.grad).all())

    def test_patch_weighted_statistics(self):
        adapter = make_model(moe_balance_type="xcpd")
        adapter._start_epoch_phase()
        cluster = adapter._routing_cluster()
        cluster.eval()
        batches = [torch.zeros(3, 4), torch.randn(1, 4)]
        losses, probabilities, selections = [], [], []
        for x in batches:
            _, aux = cluster(x)
            losses.append(aux.item())
            _, _, mask, probs = cluster._route_with_probs(x, False)
            probabilities.append(probs)
            selections.append(mask)
        stats = cluster.routing_stats
        self.assertFalse(stats.losses[torch.device("cpu")].requires_grad)
        row = stats.summary()
        probs = torch.cat(probabilities)
        hits = torch.cat(selections).sum(0)
        entropy = -(probs * (probs + 1e-8).log()).sum(-1).mean().item()
        self.assertAlmostEqual(row["entropy"], entropy, places=6)
        self.assertAlmostEqual(row["normalized_entropy"], entropy / math.log(8), places=6)
        self.assertAlmostEqual(row["aux_loss"], (3 * losses[0] + losses[1]) / 4)
        for i in range(8):
            self.assertEqual(row[f"expert_{i}_count"], hits[i].item())
            self.assertEqual(row[f"expert_{i}_frequency"], hits[i].item() / 4)
            self.assertEqual(row[f"expert_{i}_activation_share"], hits[i].item() / 8)
            self.assertAlmostEqual(row[f"expert_{i}_mean_probability"], probs[:, i].mean().item())

    def test_original_with_monitoring_and_zero_balance_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original.csv"
            adapter = make_model(routing_stats_path=path)
            cluster = adapter._routing_cluster()
            adapter._start_epoch_phase()
            x = torch.randn(12, 4)
            state = torch.get_rng_state()
            _, loss = cluster(x)
            adapter._finish_epoch_phase(1, "train")
            with path.open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["moe_balance_type"], "original")
            self.assertAlmostEqual(loss.item(), float(row["importance_loss"]) + float(row["load_loss"]))
            self.assertGreater(float(row["xcpd_balance_loss"]), 0)
            cluster.moe_balance_type = "xcpd"
            cluster.xcpd_balance_weight = 0
            torch.set_rng_state(state)
            _, importance_only = cluster(x)
            self.assertEqual(importance_only.item(), float(row["importance_loss"]))

    def test_training_objective_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routing.csv"
            checkpoint = Path(directory) / "best.pt"
            adapter = make_model(moe_balance_type="xcpd", routing_stats_path=str(path),
                                 checkpoint_path=str(checkpoint))
            dates = pd.date_range("2024-01-01", periods=40, freq="h", name="date")
            series = pd.DataFrame(torch.randn(40, 2).numpy(), index=dates)
            process = adapter._process
            backward = torch.Tensor.backward
            objectives, observed = [], []

            def trace_process(x, target, x_mark, y_mark):
                result = process(x, target, x_mark, y_mark)
                if adapter.model.training:
                    mae = (result["output"] - target[:, -2:]).abs().mean()
                    objectives.append((mae + result["additional_loss"]).item())
                else:
                    self.assertNotIn("additional_loss", result)
                return result

            def trace_backward(value, *args, **kwargs):
                observed.append(value.item())
                return backward(value, *args, **kwargs)

            with patch.object(adapter, "_process", side_effect=trace_process), \
                    patch.object(torch.Tensor, "backward", trace_backward), \
                    patch("torch.cuda.is_available", return_value=False), \
                    patch("torch.cuda.device_count", return_value=0):
                adapter.forecast_fit(series, train_ratio_in_tv=0.75)
            self.assertTrue(objectives)
            self.assertEqual(observed, objectives)
            self.assertTrue(checkpoint.is_file())
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(r["epoch"], r["phase"]) for r in rows], [
                ("1", "train"), ("1", "validation"), ("2", "train"), ("2", "validation")
            ])
            for row in rows:
                train = row["phase"] == "train"
                self.assertEqual(int(row["tokens"]), (20 if train else 9) * 2 * 4)
                self.assertEqual(float(row["active_2_ratio"]), 1.0)
                self.assertEqual(float(row["applied_aux_loss"]), float(row["aux_loss"]) if train else 0)
                self.assertAlmostEqual(float(row["aux_loss"]),
                                       float(row["importance_loss"]) + float(row["xcpd_balance_loss"]),
                                       places=6)
            self.assertIsNone(adapter._routing_cluster().routing_stats)


if __name__ == "__main__":
    unittest.main()
