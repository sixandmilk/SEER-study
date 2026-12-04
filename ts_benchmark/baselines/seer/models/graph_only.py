from torch import nn

from ts_benchmark.baselines.seer.layers.RevIN import RevIN
from ts_benchmark.baselines.seer.layers.graph_spectral_branch import GraphSpectralBranch


class SEERGraphOnlyModel(nn.Module):
    def __init__(self, config, target_index):
        super().__init__()
        self.target_index = target_index
        self.channel_count = config.enc_in
        self.seq_len = config.seq_len
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.patch_count = (self.seq_len + self.stride - self.patch_len) // self.stride + 1
        if not 0 <= target_index < self.channel_count:
            raise ValueError("Graph-only target index is outside the model channel order")
        if config.graph_spectral_cache_dir is None:
            raise ValueError("Graph-only requires an existing horizon spectral cache")

        self.revin = RevIN(self.channel_count, affine=getattr(config, "revin_affine", False))
        self.padding = nn.ReplicationPad1d((0, self.stride))
        self.value_embedding = nn.Linear(self.patch_len, config.d_model, bias=False)
        self.graph = GraphSpectralBranch(
            d_model=config.d_model,
            graph_hidden_dim=config.graph_hidden_dim,
            channel_count=self.channel_count,
            patch_count=self.patch_count,
            seq_len=self.seq_len,
            patch_len=self.patch_len,
            stride=self.stride,
            graph_k=config.graph_spectral_knn_k,
            cache_dir=config.graph_spectral_cache_dir,
            data_path=config.graph_spectral_data_path,
            channel_order=config.model_channel_order,
            target_channel=config.graph_spectral_target_channel,
            pred_len=config.pred_len,
        )
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(self.patch_count * config.d_model, config.pred_len),
        )

    def forward(self, history):
        if history.ndim != 3 or history.shape[1:] != (self.seq_len, self.channel_count):
            raise ValueError(
                f"Graph-only expects [B,{self.seq_len},{self.channel_count}] history"
            )
        channels = self.revin(history, "norm").transpose(1, 2)
        patches = self.padding(channels).unfold(-1, self.patch_len, self.stride)
        nodes = self.value_embedding(patches).flatten(1, 2)
        graph_patches = self.graph(nodes).unflatten(1, (self.channel_count, self.patch_count))
        prediction = self.head(graph_patches[:, self.target_index]).unsqueeze(-1)
        return self.revin.denormalize_channel(prediction, self.target_index)
