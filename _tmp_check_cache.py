import json
from pathlib import Path

import pandas as pd

from ts_benchmark.baselines.seer.layers.graph_spectral_branch import GraphSpectralBranch


data = pd.read_csv("dataset/forecasting/WF151.csv", nrows=5)
target_df = data.iloc[:, [-1]]
exog = data.iloc[:, list(range(data.shape[1] - 1))]
model_data = pd.concat([target_df, exog], axis=1)
channel_order = [str(name) for name in model_data.columns]

print("csv_cols", data.shape[1])
print("model_order_first3", channel_order[:3])
print("model_order_last2", channel_order[-2:])

branch = GraphSpectralBranch(
    d_model=256,
    graph_hidden_dim=32,
    channel_count=len(channel_order),
    patch_count=int((96 - 16) / 8 + 2),
    seq_len=96,
    patch_len=16,
    stride=8,
    graph_k=10,
    cache_dir="checkpoints/graph_spectral/WF151",
    data_path="dataset/forecasting/WF151.csv",
    channel_order=channel_order,
    target_channel=[-1],
)
print("LOAD_OK", branch.node_count, branch.patch_count, branch.channel_count)

meta = json.loads(Path("checkpoints/graph_spectral/WF151/metadata.json").read_text())
print("cache_C_N_V", meta["graph_config"]["graph"]["C"], meta["graph_config"]["graph"]["N"], meta["graph_config"]["graph"]["V"])
print("cache_seq_patch_stride", meta["graph_config"]["training"]["seq_len"], meta["graph_config"]["training"]["patch_len"], meta["graph_config"]["training"]["stride"])
print("cache_pred_len", meta["graph_config"]["training"]["pred_len"])
print("bands", meta["graph_config"]["frequency_bands"])