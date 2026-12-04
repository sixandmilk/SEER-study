import math

import torch
from torch import nn
from torch.nn import functional as F

from .graph_spectral_branch import GraphSpectralBranch


class GraphPredictionPlugin(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_len = getattr(config, "graph_prediction_patch_len", 4)
        if self.patch_len < 1:
            raise ValueError("graph_prediction_patch_len must be positive")
        self.channel_count = config.enc_in
        self.patch_count = math.ceil(config.pred_len / self.patch_len)
        self.pad_steps = self.patch_count * self.patch_len - config.pred_len
        self.patch_embedding = nn.Linear(self.patch_len, config.d_model, bias=False)
        self.graph_spectral_branch = GraphSpectralBranch(
            d_model=config.d_model,
            graph_hidden_dim=getattr(config, "graph_hidden_dim", 32),
            channel_count=self.channel_count,
            patch_count=self.patch_count,
            seq_len=config.pred_len,
            patch_len=self.patch_len,
            stride=self.patch_len,
            graph_k=getattr(config, "graph_spectral_knn_k", 10),
            cache_dir=None,
            energy_router=getattr(config, "graph_spectral_energy_router", False),
            band_mode=getattr(config, "graph_spectral_band_mode", "fixed_index"),
            band_sharpness=getattr(config, "graph_spectral_band_sharpness", 20.0),
        )
        self.graph_head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(self.patch_count * config.d_model, config.pred_len),
        )
        self.linear_head = nn.Linear(config.pred_len, config.pred_len)
        self.graph_gate = nn.Parameter(torch.full((self.channel_count,), -2.0))
        self.linear_gate = nn.Parameter(torch.full((self.channel_count,), -2.0))

    def embed_prediction(self, channels):
        if self.pad_steps:
            channels = F.pad(channels, (0, self.pad_steps), mode="replicate")
        patches = channels.unfold(-1, self.patch_len, self.patch_len)
        return self.patch_embedding(patches).flatten(1, 2)

    @torch.no_grad()
    def fit_basis(self, forecasts):
        branch = self.graph_spectral_branch
        total = branch.eigenvectors.new_zeros(branch.node_count, branch.node_count)
        count = 0
        for forecast in forecasts:
            nodes = F.normalize(self.embed_prediction(forecast.transpose(1, 2)), dim=-1)
            adjacency = (nodes @ nodes.transpose(-1, -2)).clamp_min_(0)
            adjacency.diagonal(dim1=-2, dim2=-1).fill_(1)
            degree = adjacency.sum(-1).rsqrt()
            total += (degree.unsqueeze(-1) * adjacency * degree.unsqueeze(-2)).sum(0)
            count += forecast.shape[0]
        if count == 0:
            raise ValueError("Prediction graph calibration requires training forecasts")
        average_laplacian = torch.eye(
            branch.node_count, dtype=torch.float64, device="cpu"
        ) - total.to(device="cpu", dtype=torch.float64) / count
        average_laplacian = (average_laplacian + average_laplacian.T) * 0.5
        eigenvalues, eigenvectors = torch.linalg.eigh(average_laplacian)
        branch.eigenvectors.copy_(eigenvectors)
        branch.eigenvalues.copy_(eigenvalues)

    def forward(self, forecast):
        channels = forecast.transpose(1, 2)
        nodes = self.embed_prediction(channels)
        graph_nodes = self.graph_spectral_branch(nodes).unflatten(
            1, (self.channel_count, self.patch_count)
        )
        graph_delta = self.graph_head(graph_nodes).transpose(1, 2)
        linear_delta = self.linear_head(channels).transpose(1, 2)
        return (
            forecast
            + self.graph_gate.sigmoid().to(graph_delta.dtype) * graph_delta
            + self.linear_gate.sigmoid().to(linear_delta.dtype) * linear_delta
        )
