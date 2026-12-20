# E4 · WF151 上的 Top-k=2、原始 Importance 与 xCPD Balance

## 研究问题

在同一套 SEER 路由和预测结构下，用逐 Patch 的完整路由概率离散程度替换原负载项，观察验证集 MAE、专家使用频率、完整概率和路由熵的变化。仅在验证集上选择配置，测试集用于报告最终指标。

参考 [Li 等，Routing Channel-Patch Dependencies in Time Series Forecasting with Graph Spectral Decomposition，第 6 页公式（13）](https://arxiv.org/pdf/2603.13702#page=6)。原文的节点对应到本实验的通道–Patch token，专家维度取 8。论文给出了 Std 与 Mean 的比值，E4 按实验约定使用总体标准差。这是对公式（13）中 Balance 项的迁移。SEER 继续用 MAE 监督，熵仅作监控。

## 基线与数据

当前仓库中匹配 E2 一年、8 专家的配置来自 [WF151 路由脚本](scripts/SEER_script/WF151/SEER_routing_sweep.sh)。该文件当前启用 Top-p，保留了 Top-k 的 `k=2` 候选。E4 单独启用 Top-k=2。另一个 `WF151/SEER.sh` 配置了 4 个路由专家和全量历史。

| 项目 | E4 设置 |
|---|---|
| 数据集、目标 | `WF151.csv`，预测最后一列，其他列按现有流程作为协变量 |
| 数据窗口 | `recent_years=1`，保留 (最大时间戳 − 1 年, 最大时间戳]，先裁剪再划分 |
| 划分 | `num_test=1440`，末尾 1440 条测试，之前 1440 条验证，其余训练。验证额外使用 96 步历史上下文 |
| 预测长度 | 1、2、4、8、16、20、24。模型 `pred_len` 与策略 `horizon` 取同一个值 |
| 输入与 Patch | `seq_len=96`，`patch_len=16`，`stride=8`，右侧复制填充 8，每个通道 12 个 Patch |
| 表示与编码器 | `d_model=256`，`d_ff=512`，`d_score=32`，`n_heads=8`，`e_layers=2` |
| 其他结构参数 | `dropout=0.1`，`head_dropout=0`，`norm=true`，`scaling=1`，`score_threshold=0.5` |
| 训练 | 种子 2021，Adam，MAE，`lr=0.0001`，`lradj=type3`，`batch_size=16`，最多 30 个 epoch，`patience=5` |
| 路由 | `routing_mode=topk`，`k=2`，8 个路由专家，1 个共享线性投影，训练噪声开启 |

## 结构和梯度

1. SEERModel 对输入做 RevIN。AugmentedEmbedding 填充和切分后将所有通道的 Patch 展开为 $T=B C N_{\mathrm{patch}}$ 行。
2. Router 的线性投影产生干净分数。训练时使用 $z=W_g x+\xi\odot(\mathrm{softplus}(W_n x)+0.01)$，其中 $\xi$ 为本次前向唯一一次路由高斯噪声采样。验证时 $z=W_g x$。完整概率和专家选择共用这个 $z$。
3. Top-k 取完整概率中的前两名，选中概率除以其和加 $10^{-6}$，其余置零，得到稀疏门控 $G$。专家输出按 $G$ 汇总，再加共享投影与位置编码。共享投影没有路由概率。
4. Series Embedding、Patch Replacement、Transformer Encoder、预测头及 RevIN 反归一化沿用 SEER 流程。辅助损失经 `Linear_extractor_cluster.forward → AugmentedEmbedding.augmented_patch_embedding → AugmentedEmbedding.forward → SEERModel.forward → SEER._process` 传递。中间变量 `l_importance` 实际承载完整辅助损失。
5. `DeepForecastingModelBase.forecast_fit` 将 `additional_loss` 加入预测 MAE 一次后反传。Balance 梯度经总体标准差、均值、完整 softmax 和带噪 logits 回到打分层与噪声层。Importance 仍经稀疏 gates 回传。验证期只按原预测损失早停和保存最佳权重。

## 辅助损失

设 $E=8$，$R=\mathrm{softmax}(\mathrm{float32}(z),-1)$。对每个路由专家 $j$，$I_j=\sum_t G_{tj}$。原始函数为

$$
C(v)=\frac{\mathrm{Var}_{\mathrm{sample}}(v)}{\mathrm{Mean}(v)^2+10^{-10}},
\qquad L_I=C(I),\quad L_{\mathrm{load}}=C(\mathrm{load}).
$$

原代码对单专家特判为零。带噪 Top-k 训练且 $k<E$ 时，`_prob_in_top_k` 使用高斯 CDF 估计每个 Patch 选中各专家的概率，再沿 Patch 求和。原实现用 softmax 后的第 $k$ 和 $k+1$ 大概率作阈值，与原始分数配合计算，E4 沿用该口径进行监控。验证或关闭噪声时按正门控计数。原 Top-p 路径用选择掩码计数。

$$
L_B=\frac{1}{T}\sum_{t=1}^{T}
\frac{\sqrt{E^{-1}\sum_{j=1}^{E}(R_{tj}-\bar R_t)^2}}
{\bar R_t+\epsilon},\qquad
\bar R_t=E^{-1}\sum_{j=1}^{E}R_{tj}.
$$

逐行计算，最后跨所有 Patch 平均。均匀概率的 $L_B=0$，单点概率在默认 $\epsilon$ 下约为 $\sqrt{7}$。该项约束每个 Patch 的分布集中程度，Top-k 选中次数是否均衡还应结合实际频率判断。

$$
L_{\mathrm{aux}}^{\mathrm{original}}=c(L_I+L_{\mathrm{load}}),\qquad
L_{\mathrm{aux}}^{\mathrm{E4}}=c(L_I+wL_B),\qquad
L_{\mathrm{train}}=L_{\mathrm{MAE}}+L_{\mathrm{aux}}.
$$

外层 `loss_coef` 即 $c$，当前调用默认 1。E4 的 $w$ 默认为 1。设 $w=0$ 可单独保留 Importance 项。恢复原目标需设置 `moe_balance_type=original`。

## 配置与代码入口

以下字段通过 `--model-hyper-params` 传入，由模型工厂合并到 SEER 的 Config，模型和嵌入层将同一份配置传给 MoE。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `moe_balance_type` | `original` | 支持 `original`、`xcpd`，E4 传 `xcpd` |
| `xcpd_balance_weight` | `1.0` | Balance 的非负权重 |
| `xcpd_balance_eps` | `1e-8` | Balance 分母的正稳定常量 |
| `routing_stats_path` | `None` | 指定独立 CSV。E4 脚本自动传入。原模式指定路径也可输出完整对照指标 |

- [linear_extractor_cluster.py](ts_benchmark/baselines/seer/layers/linear_extractor_cluster.py) 中的 `xcpd_balance_loss`、`Linear_extractor_cluster._route_with_probs` 和 `forward` 负责同一次前向的完整概率与损失切换。
- [routing_stats.py](ts_benchmark/baselines/seer/routing_stats.py) 中的 `RoutingStats` 在无梯度上下文中累计各设备的固定长度向量。只在阶段末汇总到 CPU。
- [seer.py](ts_benchmark/baselines/seer/seer.py) 中的 `_start_epoch_phase`、`_finish_epoch_phase` 和 `_log_routing_metrics` 分别处理重置、汇总和输出。
- [E4 脚本](scripts/SEER_script/WF151/SEER_E4_xcpd_balance.sh) 负责隔离运行和结果汇总。

## 在 A40 上运行

在项目根目录、已安装项目依赖和 CUDA 版 PyTorch 的环境中执行。`GPU` 取当前作业可用的 GPU 编号。下例使用 0。

```bash
GPU=0 PYTHON_BIN=python XCPD_BALANCE_WEIGHT=1.0 bash scripts/SEER_script/WF151/SEER_E4_xcpd_balance.sh
```

脚本默认使用 `ROUTING_MODES=(topk)`、`TOP_K_VALUES=(2)`、`TOP_P_VALUES=(0.9)`。不传参数时只跑 E4 的 Top-k=2。命令行可以覆盖本次运行的模式列表，以下两条命令按需选一条。

```bash
# 只跑 Top-p=0.9，保留原始 Importance 和 xCPD Balance
GPU=0 PYTHON_BIN=python bash scripts/SEER_script/WF151/SEER_E4_xcpd_balance.sh topp

# 依次跑 Top-k=2 和 Top-p=0.9
GPU=0 PYTHON_BIN=python bash scripts/SEER_script/WF151/SEER_E4_xcpd_balance.sh topk topp
```

每种模式只遍历对应的候选列表，再遍历 `SEEDS` 和 `HORIZONS`。默认 1 个种子、7 个预测长度，单模式运行 7 组，两种模式共 14 组。Top-p 根据累计概率动态选择专家，xCPD 仍使用筛选前的完整概率。若需对照原始辅助损失，可在命令前设置 `MOE_BALANCE_TYPE=original`，输出目录中的 `SEER_E4_xcpd_balance` 会改为 `SEER_original_balance`。

单组失败后继续，批次结束汇总失败项并返回非零状态。日志批次目录的 `validation.tsv` 按预测长度、模式、候选值、种子、最佳验证 MAE 的顺序记录成功组。`summary.log` 对每个预测长度只比较完成全部种子的候选，报告跨种子平均最佳验证 MAE 最低的配置。

## 日志与统计口径

路径中的 `<批次>` 如 `batch.2026-12-20_15-00-00`，同秒重启会递增后缀。`<实验>` 如 `topk_k2_seed2021_h8` 或 `topp_top_p0.9_seed2021_h8`。

- `logs/WF151/SEER_E4_xcpd_balance/<批次>/<实验>/train.log` 记录配置和逐阶段统计，同目录的 `routing_stats.csv` 每轮训练和验证各一行。
- `checkpoints/WF151/SEER_E4_xcpd_balance/<批次>/<实验>/best.pt` 保存最佳验证权重。
- `result/WF151/SEER_E4_xcpd_balance/<批次>/<实验>/` 保存基准框架报告，批次目录存放 `metrics.xlsx` 或缺少 openpyxl 时的 `metrics.csv`。日志批次目录存放 `summary.log`。

按真实 Patch 数统计。批次损失以 $\sum_b T_b L_b / \sum_b T_b$ 汇总，保留每批计算 Importance 和 Load 的口径。统计在各阶段开始时重置，不保留跨批次的概率矩阵或计算图。

| CSV 字段 | 含义 |
|---|---|
| `epoch, phase, horizon, routing_type, num_experts, k, top_p, moe_balance_type, xcpd_balance_weight, xcpd_balance_eps` | 轮次、阶段和实际配置 |
| `tokens, mean_active_experts, min_active_experts, max_active_experts, active_1_ratio … active_8_ratio` | Patch 数、激活专家数及分布 |
| `importance_loss, load_loss, xcpd_balance_loss, aux_loss, applied_aux_loss` | 三项原始数值、组合后的模型返回值、实际加入目标的值。验证阶段最后一项为 0 |
| `expert_j_count, expert_j_frequency, expert_j_activation_share, expert_j_mean_probability` | 专家编号 $j=0,\ldots,7$。依次为命中次数、命中次数除以 Patch 数、命中次数除以全部命中次数、筛选前概率的 Patch 均值 |
| `entropy, normalized_entropy` | $H=-T^{-1}\sum_{t,j}R_{tj}\log(R_{tj}+10^{-8})$ 与 $H/\log E$，自然对数，仅用于监控 |

Top-k=2 正常运行时，每轮 `active_2_ratio` 为 1，各专家频率之和为 2，激活占比之和为 1，平均完整概率之和约为 1。

## 轻量验证

```bash
python -m unittest discover -s tests -p test_seer_e4.py -v
bash -n scripts/SEER_script/WF151/SEER_E4_xcpd_balance.sh
```

[测试](tests/test_seer_e4.py) 使用合成张量和 40 条人工时间序列，覆盖数值边界、维度、梯度、噪声复用、辅助系数、Top-k 与 Top-p、不同批次大小的统计、CSV 和两轮微型 CPU 训练的反向传播目标。测试文件写入临时目录。
