"""Micro-benchmark the SEER Graph Spectral Branch (no training is started).

Usage:
    python scripts/bench_graph_spectral_branch.py --batch-size 2
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ts_benchmark.baselines.seer.layers.Embed import AugmentedEmbedding


CACHE_DIR = ROOT / "checkpoints/graph_spectral/WF151"
DATA_PATH = ROOT / "dataset/forecasting/WF151.csv"


def build_config(enabled: bool, batch_size: int) -> SimpleNamespace:
    metadata = json.loads((CACHE_DIR / "metadata.json").read_text(encoding="utf-8"))
    return SimpleNamespace(
        enc_in=151,
        seq_len=96,
        pred_len=8,
        patch_len=16,
        stride=8,
        d_model=256,
        d_score=256,
        d_ff=1024,
        n_heads=8,
        factor=3,
        dropout=0.0,
        head_dropout=0.0,
        activation="gelu",
        output_attention=False,
        e_layers=1,
        num_experts=4,
        noisy_gating=False,
        k=1,
        CI=True,
        scaling=0.5,
        score_threshold=0,
        graph_spectral_enabled=enabled,
        graph_hidden_dim=32,
        graph_spectral_cache_dir=str(CACHE_DIR),
        graph_spectral_data_path=str(DATA_PATH),
        graph_spectral_target_channel=[-1],
        model_channel_order=metadata["graph_config"]["training"]["model_channel_order"],
        batch_size=batch_size,
    )


def build_embedding(config: SimpleNamespace) -> AugmentedEmbedding:
    return AugmentedEmbedding(
        config,
        config.d_model,
        config.patch_len,
        config.stride,
        config.stride,
        config.dropout,
    )


def count_parameters(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def time_step(module, x_enc, x_mark, backward: bool, device: str, warmup: int, repeats: int):
    for _ in range(warmup):
        module.zero_grad(set_to_none=True)
        output, importance = module(x_enc, x_mark)
        if backward:
            (output.square().mean() + importance).backward()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        module.zero_grad(set_to_none=True)
        output, importance = module(x_enc, x_mark)
        if backward:
            (output.square().mean() + importance).backward()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000.0)
    return statistics.mean(timings), statistics.median(timings)


def run(device: str, batch_size: int, repeats: int, amp: bool = False) -> dict:
    report = {"device": device, "batch_size": batch_size, "amp": amp}
    for label, enabled in (("seer_only", False), ("seer_plus_graph", True)):
        torch.manual_seed(0)
        config = build_config(enabled, batch_size)
        embedding = build_embedding(config).to(device)
        embedding.train()
        x_enc = torch.randn(batch_size, 151, 96, device=device)
        x_mark = torch.randn(batch_size, 96, 4, device=device)

        if amp and device.startswith("cuda"):
            with torch.autocast("cuda", dtype=torch.float16):
                output, importance = embedding(x_enc, x_mark)
            entry_amp = {
                "amp_output_dtype": str(output.dtype),
                "amp_output_finite": bool(torch.isfinite(output.float()).all()),
            }
        else:
            entry_amp = {}

        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        forward_mean, forward_median = time_step(
            embedding, x_enc, x_mark, backward=False, device=device, warmup=3, repeats=repeats
        )
        backward_mean, backward_median = time_step(
            embedding, x_enc, x_mark, backward=True, device=device, warmup=3, repeats=repeats
        )

        with torch.no_grad():
            output, importance = embedding(x_enc, x_mark)

        entry = {
            "trainable_params_total": count_parameters(embedding),
            "forward_ms_mean": round(forward_mean, 3),
            "forward_ms_median": round(forward_median, 3),
            "backward_ms_mean": round(backward_mean, 3),
            "backward_ms_median": round(backward_median, 3),
            "output_shape": list(output.shape),
            "output_finite": bool(torch.isfinite(output).all()),
            "importance_finite": bool(torch.isfinite(importance).all()),
        }
        entry.update(entry_amp)
        if enabled:
            entry["graph_branch_params"] = count_parameters(embedding.graph_spectral_branch)
            entry["fusion_params"] = count_parameters(embedding.gated_residual_fusion)
            entry["seer_branch_params"] = count_parameters(embedding.cluster)
            entry["graph_hidden_dim"] = embedding.graph_spectral_branch.graph_hidden_dim
            entry["basis_params"] = sum(
                b.numel() for b in embedding.graph_spectral_branch.buffers()
            )
            entry["basis_requires_grad"] = bool(
                embedding.graph_spectral_branch.eigenvectors.requires_grad
            )
        if device.startswith("cuda"):
            entry["cuda_allocated_mb"] = round(
                torch.cuda.max_memory_allocated() / 1024**2, 2
            )
            entry["cuda_reserved_mb"] = round(
                torch.cuda.max_memory_reserved() / 1024**2, 2
            )
        report[label] = entry
        del embedding, x_enc, x_mark
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA is unavailable; falling back to CPU.")
        device = "cpu"
    report = run(device, args.batch_size, args.repeats, amp=args.amp)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()