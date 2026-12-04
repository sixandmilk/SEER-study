# WF151 G1 Graph-only

本次仅完成G1 Graph-only代码实现与小规模验证，未启动正式实验，未实现G2。

## 分支和改动

从 `experiment/frequency-graph` 当前 HEAD 创建并切换到 `exp/graph-only`。切换前工作树干净，原分支本地领先远端一个提交，该提交随分支保留。仓库及其父目录未找到 `AGENTS.md`。本次未提交，原有实验入口、谱缓存和结果文件均保留。

- `ts_benchmark/baselines/seer/models/graph_only.py:7` 实现 G1。
- `ts_benchmark/baselines/seer/seer.py:209` 接入 benchmark 训练、预测和 checkpoint，`ts_benchmark/baselines/seer/__init__.py` 导出模型标识。
- `ts_benchmark/baselines/seer/layers/RevIN.py:54` 增加单通道反归一化。
- `ts_benchmark/baselines/seer/layers/graph_spectral_branch.py:56` 为 G1 增加可选的缓存预测长度校验，复用通道顺序和节点映射校验。
- `ts_benchmark/baselines/deep_forecasting_model_base.py:502` 提取预测反标准化接口，供 G1 按目标列调用。
- `scripts/SEER_script/WF151/SEER_graph_only.sh` 提供独立启动入口。`tests/test_seer_graph_only.py` 覆盖小规模验证。
- `.gitignore` 为本记录添加单文件例外。

## 前向结构和参数

WF151 输入 `[B,96,151]`。RevIN 后转置为 `[B,151,96]`，右侧复制填充 8，再以窗口 16、步长 8 切为 `[B,151,12,16]`。独立训练的无偏置 Value Embedding 将每个 Patch 投影到 256 维，再按 `node_index=channel_index*12+patch_position` 展开为 `[B,1812,256]`。现有图模块投影到 32 维，通过固定谱基和固定 Low/Mid/High 索引掩码完成变换与逆变换，以原节点 Router 的 Softmax 权重聚合三频段，再投影回 256 维。

图输出恢复为 `[B,151,12,256]` 后选取目标，得到 `[B,12,256]`。预测头展平为 `[B,3072]`，通过带偏置的线性层输出 H 个时间点。头部 dropout 为 0。图输出直接进入预测头，计算路径仅包含 RevIN、Patch 投影、图模块和线性头。

原始数据末列 `OT` 的位置为 150，经过 benchmark 的 target/exog 拆分及目标优先拼接后，模型输入位置为 0。包装器从目标数据帧保留列名，并在实际模型通道顺序中查找索引。RevIN 反归一化只取目标通道的统计量和仿射参数，输出 `[B,H,1]`。正式配置与原 SEER 一样使用无仿射 RevIN。训练与验证使用既有目标优先的切片和 MAE，预测端使用目标列的 StandardScaler 统计量恢复原尺度。G1 适配器只接受模型直接预测范围内的请求。

| WF151，H=8 | 参数量 |
| --- | ---: |
| 总参数 | 46,123 |
| 可训练参数 | 46,123 |
| 预测头参数 | 24,584 |

固定谱基与频段掩码为 buffer。已使用现有 horizon 8 缓存只读构造模型，核对 12 个 Patch、1,812 个节点和参数量，未读取完整数据集。

## 验证

在已有 Conda `ts` 环境执行。

```powershell
$env:OMP_NUM_THREADS = '2'
python -m unittest discover -s tests -p test_seer_graph_only.py
python -m unittest discover -s tests -p test_graph_spectral_branch.py
git diff --check
```

- G1 的 3 项测试通过，覆盖不同 batch 与预测长度、Patch 复制填充、通道优先展开、非目标通道参与、非末列目标、非平凡 RevIN 仿射、单样本与批量预测反标准化、优化器覆盖、各关键层有限且非零的梯度、固定谱基无梯度、一步更新、checkpoint 恢复和 CUDA FP16 autocast 前向与反向。
- 原 SEER 与融合图分支的 22 项回归测试通过，覆盖缓存通道顺序和维度拒绝检查。G1 合成谱基测试验证了节点映射不匹配时的报错。
- 用 Git Bash 的 `bash -n` 校验启动脚本。正式训练、完整验证和测试指标未验证。

## 正式启动命令（仅展示）

```bash
bash scripts/SEER_script/WF151/SEER_graph_only.sh 8
```

沿用 rolling benchmark 的切分与评估配置、`num_test=1440`、seed 2021、MAE、batch size 16、学习率 0.0001、30 epoch 预算和 patience 5。入口使用对应预测长度的现有缓存。每次启动以独立的 `WF151/WF151_G1_GraphOnly/horizon_8/<run_id>` 路径保存日志、最佳 checkpoint 和结果。
