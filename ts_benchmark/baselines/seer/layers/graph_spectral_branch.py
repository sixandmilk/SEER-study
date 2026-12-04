"""Trainable graph-spectral branch for SEER patch embeddings.

The graph basis is an offline artifact.  It is loaded once during model
construction, kept as non-parameter buffers, and moved with the module when
``.to(device)`` is called.  The branch itself only learns the input/output
projections, frequency router, and the fusion gate.

This module borrows xCPD's Channel-Patch graph/spectral perspective, but it is
not an implementation of xCPD's full method.  In particular, the first SEER
version uses a fixed cached basis and fixed Low/Mid/High masks, a dense soft
frequency router, and no ego-graph construction, DyMoE edge filtering, or GNN
message passing.
"""

from __future__ import annotations
import math

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

from ts_benchmark.baselines.seer.graph_spectral.spectral_cache import (
    cache_arrays_to_torch,
    load_spectral_cache,
)


class GraphSpectralBranch(nn.Module):
    """Apply fixed Channel-Patch spectral filters to embedded patch tokens.

    Input and output use node-major layout ``[B, V, D]`` where
    ``V = channel_count * patch_count`` and node index is
    ``channel_index * patch_count + patch_position``.
    """

    def __init__(
        self,
        d_model: int,
        graph_hidden_dim: int,
        *,
        channel_count: int,
        patch_count: int,
        seq_len: int,
        patch_len: int,
        stride: int,
        graph_k: int,
        cache_dir: str | Path | None,
        data_path: Optional[str | Path] = None,
        channel_order: Optional[list[str]] = None,
        target_channel: Optional[list[int]] = None,
        energy_router: bool = False,
        band_mode: str = "fixed_index",
        band_sharpness: float = 20.0,
        pred_len: Optional[int] = None,
    ) -> None:
        super().__init__()
        if graph_hidden_dim <= 0:
            raise ValueError("graph_hidden_dim must be positive")
        self.d_model = int(d_model)
        self.graph_hidden_dim = int(graph_hidden_dim)
        self.channel_count = int(channel_count)
        self.patch_count = int(patch_count)
        self.node_count = self.channel_count * self.patch_count

        if cache_dir is None:
            eigenvectors = torch.eye(self.node_count)
            eigenvalues = torch.linspace(0, 2, self.node_count)
            band_masks = torch.zeros(3, self.node_count)
            for index, modes in enumerate(torch.arange(self.node_count).tensor_split(3)):
                band_masks[index, modes] = 1
        else:
            expected_config = {
                "training": {
                    "seq_len": int(seq_len),
                    "patch_len": int(patch_len),
                    "stride": int(stride),
                },
                "graph": {
                    "k": int(graph_k),
                    "C": self.channel_count,
                    "N": self.patch_count,
                    "V": self.node_count,
                    "similarity": "cosine_similarity",
                    "edge_weight": "max(cosine_similarity, 0)",
                    "knn": "union_kNN_symmetric_max",
                    "self_loops": False,
                    "node_definition": "(channel_index, patch_position)",
                    "node_index": "channel_index * N + patch_position",
                },
                "laplacian": "I - D^(-1/2) A D^(-1/2)",
                "frequency_bands": {"mode": "sorted_eigenvalue_count"},
                "descriptor": {
                    "descriptor_names": [
                        "mean",
                        "std",
                        "rms",
                        "linear_slope",
                        "quantile_25",
                        "quantile_50",
                        "quantile_75",
                    ],
                    "patch_count": self.patch_count,
                },
                "validation": {"validation_pass": True},
            }
            if channel_order is not None:
                expected_config["training"]["model_channel_order"] = list(channel_order)
                expected_config["training"]["channel_names"] = list(channel_order)
                expected_config["channel_names"] = list(channel_order)
            if target_channel is not None:
                expected_config["training"]["target_channel"] = list(target_channel)
            if pred_len is not None:
                expected_config["training"]["pred_len"] = int(pred_len)
            cache = load_spectral_cache(
                cache_dir,
                expected_config=expected_config,
                data_path=data_path,
            )
            cache_tensors = cache_arrays_to_torch(cache, device="cpu")
            if channel_order is not None:
                self._validate_node_mapping(
                    cache["metadata"].get("node_mapping", []), list(channel_order)
                )
            eigenvectors = (
                cache_tensors["eigenvectors"].detach().to(dtype=torch.float32).clone()
            )
            eigenvalues = (
                cache_tensors["eigenvalues"].detach().to(dtype=torch.float32).clone()
            )
            band_masks = (
                cache_tensors["band_masks"].detach().to(dtype=torch.float32).clone()
            )
        if eigenvectors.shape != (self.node_count, self.node_count):
            raise ValueError(
                "Spectral eigenvectors shape mismatch: "
                f"expected {(self.node_count, self.node_count)}, got {tuple(eigenvectors.shape)}"
            )
        if eigenvalues.shape != (self.node_count,):
            raise ValueError(
                f"Spectral eigenvalues shape mismatch: expected {(self.node_count,)}, "
                f"got {tuple(eigenvalues.shape)}"
            )
        if band_masks.shape != (3, self.node_count):
            raise ValueError(
                f"Frequency band mask shape mismatch: expected {(3, self.node_count)}, "
                f"got {tuple(band_masks.shape)}"
            )
        if not torch.isfinite(eigenvectors).all() or not torch.isfinite(eigenvalues).all():
            raise ValueError("Spectral basis contains NaN or Inf")
        if not torch.allclose(
            band_masks.sum(dim=0),
            torch.ones(self.node_count, dtype=band_masks.dtype),
        ):
            raise ValueError("Frequency bands must cover every spectral mode exactly once")

        # Embed the calibrated prediction basis in the checkpoint. Legacy
        # embedding and GraphOnly checkpoints still use their external cache.
        self.register_buffer("eigenvectors", eigenvectors, persistent=cache_dir is None)
        self.register_buffer("eigenvalues", eigenvalues, persistent=cache_dir is None)
        self.register_buffer("band_masks", band_masks, persistent=cache_dir is None)
        self.band_mode = band_mode
        if band_mode not in ("fixed_index", "fixed_soft", "learnable_soft"):
            raise ValueError(f"Unknown band mode: {band_mode}")
        if band_mode != "fixed_index":
            if energy_router:
                raise ValueError("Soft band experiments require the original Router")
            if not math.isfinite(band_sharpness) or not 0 < band_sharpness <= torch.finfo(torch.float32).max:
                raise ValueError("Band sharpness must be positive and representable in float32")
            self.band_sharpness = band_sharpness
            if cache_dir is None:
                # Prediction plugins learn cutoffs over sorted mode indices.
                q = torch.linspace(0, 1, self.node_count)
                logits = torch.zeros(2)
            else:
                span = eigenvalues[-1] - eigenvalues[0]
                if not torch.isfinite(span) or span <= 1e-6 or (eigenvalues.diff() < 0).any():
                    raise ValueError("Soft bands require a sorted, non-degenerate spectrum")
                q = (eigenvalues - eigenvalues[0]) / span
                cuts = band_masks.sum(dim=1).cumsum(0)[:2].long()
                expected = torch.nn.functional.one_hot(
                    torch.bucketize(torch.arange(q.numel()), cuts, right=True), 3
                ).T
                if not torch.equal(expected, band_masks) or (band_masks.sum(1) == 0).any():
                    raise ValueError("Soft band initialization requires three contiguous hard bands")
                boundaries = (q[cuts - 1] + q[cuts]) * 0.5
                gaps = torch.cat((boundaries[:1], boundaries.diff(), 1 - boundaries[1:]))
                if (gaps <= 1e-6).any():
                    gaps = torch.full_like(gaps, 1 / 3)
                logits = (gaps - 1e-6).log()
                logits = logits[:2] - logits[2]
            self.register_buffer("frequency_coordinate", q, persistent=False)
            if band_mode == "learnable_soft":
                self.band_logits = nn.Parameter(logits)
            else:
                self.register_buffer("band_logits", logits, persistent=False)

        self.input_projection = nn.Linear(self.d_model, self.graph_hidden_dim)
        self.router = nn.Linear(self.d_model, 3)
        self.output_projection = nn.Linear(self.graph_hidden_dim, self.d_model)
        if energy_router:
            # Preserve the initialization RNG stream of downstream F0 layers.
            with torch.random.fork_rng(devices=[]):
                self.energy_projection = nn.Linear(3, 3, bias=False)
            nn.init.zeros_(self.energy_projection.weight)

    def band_boundaries(self) -> torch.Tensor:
        logits = self.band_logits.float()
        gaps = torch.cat((logits, logits.new_zeros(1))).softmax(0)
        # A positive floor preserves strict ordering even when softmax saturates.
        gaps = gaps * (1 - 3e-6) + 1e-6
        return gaps[:2].cumsum(0)

    def frequency_masks(self) -> torch.Tensor:
        if self.band_mode == "fixed_index":
            return self.band_masks
        coordinate = self.frequency_coordinate.float()
        low, upper = torch.sigmoid(
            self.band_sharpness * (self.band_boundaries()[:, None] - coordinate)
        )
        return torch.stack((low, upper - low, 1 - upper))

    @staticmethod
    def normalized_band_energy(band_nodes: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        energy = (band_nodes.float().square().mean(dim=-1) + eps).log()
        centered = energy - energy.mean(dim=-1, keepdim=True)
        return centered / (centered.square().mean(dim=-1, keepdim=True) + eps).sqrt()

    def _validate_node_mapping(self, mapping, channel_order: list[str]) -> None:
        if len(channel_order) != self.channel_count:
            raise ValueError(
                f"channel_order has {len(channel_order)} entries, expected {self.channel_count}"
            )
        if len(mapping) != self.node_count:
            raise ValueError(
                f"Cache node_mapping has {len(mapping)} entries, expected {self.node_count}"
            )
        for expected_node, item in enumerate(mapping):
            channel_index, patch_position = divmod(expected_node, self.patch_count)
            expected_name = channel_order[channel_index]
            actual = (
                int(item.get("node_index", -1)),
                int(item.get("channel_index", -1)),
                int(item.get("patch_position", -1)),
                str(item.get("channel_name", "")),
            )
            expected = (expected_node, channel_index, patch_position, expected_name)
            if actual != expected:
                raise ValueError(
                    "Cache node_mapping does not match model input order at "
                    f"node {expected_node}: expected {expected}, got {actual}"
                )

    def forward(self, h0: torch.Tensor) -> torch.Tensor:
        if h0.ndim != 3:
            raise ValueError(f"GraphSpectralBranch expects [B,V,D], got {tuple(h0.shape)}")
        _, node_count, dim = h0.shape
        if node_count != self.node_count or dim != self.d_model:
            raise ValueError(
                "GraphSpectralBranch input shape mismatch: "
                f"expected [B,{self.node_count},{self.d_model}], got {tuple(h0.shape)}"
            )

        z = self.input_projection(h0)  # [B,V,Hg]
        # ``.to`` is a no-op for fp32 training and only casts under AMP, where
        # the fixed basis must follow the autocast dtype to avoid mixed-dtype
        # matmul errors.  The cast never creates gradients for the basis.
        basis = self.eigenvectors.to(dtype=z.dtype)
        masks = self.frequency_masks().to(dtype=z.dtype)
        # U is stored node-by-mode, so U^T Z projects nodes to graph modes.
        z_spec = torch.einsum("vm,bvh->bmh", basis, z)
        band_spec = z_spec.unsqueeze(1) * masks.unsqueeze(0).unsqueeze(-1)
        # Return each filtered band to node space: [B,V,3,Hg].
        band_nodes = torch.einsum("vm,bkmh->bvkh", basis, band_spec)
        logits = self.router(h0)
        if hasattr(self, "energy_projection"):
            energy = self.normalized_band_energy(band_nodes)
            logits = logits + self.energy_projection(
                energy.to(dtype=self.energy_projection.weight.dtype)
            ).to(dtype=logits.dtype)
        router_weights = torch.softmax(logits, dim=-1)  # [B,V,3]
        if hasattr(self, "energy_projection") and getattr(self, "collect_diagnostics", False):
            weights = router_weights.float()
            self.diagnostics = {
                "router_mean": weights.mean(dim=(0, 1)),
                "router_entropy": -(weights * weights.clamp_min(1e-30).log()).sum(-1).mean(),
                "energy_mean": energy.mean(dim=(0, 1)),
                "energy_std": energy.std(dim=(0, 1), unbiased=False),
                "energy_projection_norm": self.energy_projection.weight.norm(),
            }
        z_graph = (band_nodes * router_weights.unsqueeze(-1)).sum(dim=2)
        return self.output_projection(z_graph)


class GatedResidualFusion(nn.Module):
    """Fuse the original SEER representation with the graph representation."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Negative bias keeps sigmoid(gate) small at initialization so the
        # fused representation starts close to the original SEER branch.
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def forward(self, h_seer: torch.Tensor, h_graph: torch.Tensor) -> torch.Tensor:
        if h_seer.shape != h_graph.shape:
            raise ValueError(
                f"Fusion inputs must have identical shapes, got {tuple(h_seer.shape)} "
                f"and {tuple(h_graph.shape)}"
            )
        gate = torch.sigmoid(self.gate(torch.cat([h_seer, h_graph], dim=-1)))
        if getattr(self, "collect_diagnostics", False):
            self.gate_mean = gate.float().mean()
        return h_seer + gate * h_graph


def build_graph_spectral_branch(config, d_model, patch_len, stride):
    cache_dir = getattr(config, "graph_spectral_cache_dir", None)
    channel_order = getattr(config, "model_channel_order", None)
    if cache_dir is None:
        raise ValueError(
            "graph_spectral_cache_dir is required when "
            "graph_spectral_enabled=True"
        )
    if channel_order is None:
        raise ValueError(
            "model_channel_order is required to validate graph node order "
            "when graph_spectral_enabled=True"
        )
    return GraphSpectralBranch(
        d_model=d_model,
        graph_hidden_dim=int(getattr(config, "graph_hidden_dim", 32)),
        channel_count=int(config.enc_in),
        patch_count=int((config.seq_len - patch_len) / stride + 2),
        seq_len=config.seq_len,
        patch_len=patch_len,
        stride=stride,
        graph_k=int(getattr(config, "graph_spectral_knn_k", 10)),
        cache_dir=cache_dir,
        data_path=getattr(config, "graph_spectral_data_path", None),
        channel_order=list(channel_order),
        target_channel=getattr(config, "graph_spectral_target_channel", None),
        energy_router=getattr(config, "graph_spectral_energy_router", False),
        band_mode=getattr(config, "graph_spectral_band_mode", "fixed_index"),
        band_sharpness=getattr(config, "graph_spectral_band_sharpness", 20.0),
    )
