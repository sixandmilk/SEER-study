"""Audit existing artifacts without training or constructing a random model."""
from pathlib import Path
import csv
import io
import json
import tarfile
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/experiments'
REPORT=OUT/'WF151_graph_branch_diagnostics.md'
FIG=OUT/'figures/WF151_branch_prediction_changes.png'
AUDIT=OUT/'WF151_graph_branch_artifact_audit.json'

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

def main():
    for path in [REPORT,FIG,AUDIT]:
        if path.exists(): raise FileExistsError(f'Refusing to overwrite {path}')
    records=[]; archives=[]
    for dirname in ['SEER-graph','SEER-graph-horizon']:
        for path in sorted((ROOT/'result/WF151'/dirname).glob('*.tar.gz')):
            with tarfile.open(path,'r:gz') as tar:
                members=tar.getmembers()
                archives.append({'path':str(path.relative_to(ROOT)),'members':[m.name for m in members]})
                for member in members:
                    if member.isfile() and member.name.endswith('.csv'):
                        rows=csv.DictReader(io.TextIOWrapper(tar.extractfile(member),encoding='utf-8-sig'))
                        for row in rows:
                            params=json.loads(row['model_params']); strategy=json.loads(row['strategy_args'])
                            records.append({'group':dirname,'path':str(path.relative_to(ROOT)),
                              'horizon':strategy['horizon'],'pred_len':params.get('pred_len'),
                              'cache':params.get('graph_spectral_cache_dir'),
                              'mse':float(row['mse_norm']),'mae':float(row['mae_norm']),
                              'columns':list(row),'actual_present':bool(row.get('actual_data')),
                              'prediction_present':bool(row.get('inference_data')),
                              'log_info':row.get('log_info',''),'params':params})
    weights=[str(p.relative_to(ROOT)) for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and p.suffix.lower() in ['.pt','.pth','.ckpt','.safetensors']]
    logs=[]
    for path in sorted((ROOT/'logs/WF151_SEER_graph').glob('horizon*.log')):
        text=path.read_text(encoding='utf-8',errors='replace')
        hits=[line for line in text.splitlines() if re.search(r'router|gate|residual',line,re.I)]
        logs.append({'path':str(path.relative_to(ROOT)),'diagnostic_lines':hits})
    own=sorted([r for r in records if r['group']=='SEER-graph-horizon'],key=lambda r:r['horizon'])
    shared={r['horizon']:r for r in records if r['group']=='SEER-graph'}
    comparisons=[]
    for r in own:
        s=shared.get(r['horizon'])
        if s: comparisons.append([r['horizon'],r['mse'],r['mae'],100*(r['mse']/s['mse']-1),100*(r['mae']/s['mae']-1)])
    FIG.parent.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4))
    x=list(range(len(comparisons)))
    ax.bar([i-.18 for i in x],[r[3] for r in comparisons],width=.36,label='MSE')
    ax.bar([i+.18 for i in x],[r[4] for r in comparisons],width=.36,label='MAE')
    ax.set_xticks(x,[str(r[0]) for r in comparisons]); ax.axhline(0,color='black',linewidth=.7)
    ax.set(xlabel='Horizon',ylabel='Independent / shared error change (%)',title='Observed metrics; internal activations unavailable')
    ax.legend(); fig.tight_layout(); fig.savefig(FIG,dpi=170); plt.close(fig)
    AUDIT.write_text(json.dumps({'weight_files':weights,'archives':archives,'records':records,'logs':logs},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# WF151 Graph Spectral Branch 只读诊断','',
      '## 结论与证据边界',
      '**现有本地实验产物不足以判断训练后 Router 是否偏置、Gate 是否抑制分支，或图残差实际贡献多大。** 未找到可恢复的训练后权重，也没有相应激活日志。不能用随机初始化模型的前向统计替代已完成实验。本次未训练、未重新构图、未改模型或配置。',
      '## 实际检查的文件',
      '- `ts_benchmark/baselines/seer/layers/graph_spectral_branch.py`：Router、Gate、谱滤波。\n- `ts_benchmark/baselines/seer/layers/Embed.py`：融合位置。\n- `ts_benchmark/baselines/seer/models/seer_model.py`：后续 Token Filter 与 Attention。\n- `ts_benchmark/baselines/deep_forecasting_model_base.py`：训练、最佳权重保存与恢复。',
      f'扫描项目内 `.pt/.pth/.ckpt/.safetensors` 文件：{len(weights)} 个。该检查不涵盖项目外路径或仍运行进程的内存，也不能排除其他文件名格式。',
      f'实际检查 {len(archives)} 个结果压缩包、{len(logs)} 份 horizon 日志。压缩包成员清单、逐条记录、日志诊断命中见 `WF151_graph_branch_artifact_audit.json`。',
      table(['h','独立图实验记录','模型pred_len','图谱目录','真实/预测序列存在'],[[r['horizon'],r['path'],r['pred_len'],r['cache'],f"{r['actual_present']}/{r['prediction_present']}"] for r in own]),
      '公共基类 `save_checkpoint()` 仅返回 `copy.deepcopy(model.state_dict())`，赋给 `self.check_point`；forecast 时从这个内存对象恢复。它并未调用 torch.save 写入磁盘。图谱 arrays.npz 只有固定结构和谱数据，不包含 Router、投影层、Gate、MoE 或预测头参数。配置和 seed 也无法重建训练后参数。',
      '## 当前真实计算路径',
      '设 S=Shared Value Embedding，H=MoE(raw patches)+S。图分支为 Z=Linear_in(S)，Z_b=U M_b UᵀZ，α=softmax(Linear_router(S))，G=Linear_out(Σ_b α_b⊙Z_b)。随后 g=sigmoid(MLP([H;G]))，R=g⊙G，融合 F=H+R。',
      'Router α 是 [B,1812,3] 的逐节点权重；Gate 是 [B,1812,256] 的逐特征门控。融合发生在位置编码之前，不直接作用于最终功率输出。原始 MoE 输入为 raw patches，而非共享嵌入。后续 Token Filter 可能替换融合后的 Patch；因此激活非零也不等价于对 OT 预测有用。',
      'Gate 最后一层 bias 初始化为 -2，但 sigmoid(-2)≈0.119 只是偏置对应值，**不是已训练 Gate 均值，也不是完整随机网络的实际 Gate 均值**。Gate 小不自动表示贡献小，必须联合 G 和 H 的尺度判断。训练损失沿融合路径可反传，说明代码允许学习，不能证明已训练模型实际有效利用分支。',
      '## Router、Gate 与残差统计表',
      table(['h','Router Low/Mid/High均值、集中度','Gate均值/标准差/min/max/分位数','原始图/SEER范数比','门控残差/SEER范数比','样本/batch覆盖'],[[h,'N/A','N/A','N/A','N/A','0（无可恢复权重）'] for h in [1,2,4,8,16,20]]),
      'N/A 表示无法从现有产物可靠提取，不表示0。无法绘制真实 Router/Gate/残差分布对比图；不绘制伪造柱状图或用初始化值填空。单个最终 checkpoint 即使存在也只能给出最终模型分布，不能证明训练过程“长期”偏置，后者需要历史激活日志或多个训练阶段权重。',
      '## 可确认的 horizon 结果差异',
      '以下为实际读取实验记录的归一化指标，独立图相对共享图的百分比变化，负值表示改善。不是对“原实验”的对照。',
      table(['h','独立MSE_norm','独立MAE_norm','相对共享MSE变化%','相对共享MAE变化%'],[[r[0],*[f'{v:.9f}' for v in r[1:3]],*[f'{v:+.4f}' for v in r[3:]]] for r in comparisons]),
      '![Observed outcome comparison](figures/WF151_branch_prediction_changes.png)',
      '- **h4**：相对共享图两项改善，但幅度小；只能确认最终指标改善，不能据此推断 Router 选择更合理或 Gate 更大。\n- **h8**：前一轮缓存分析确认共享与独立邻接/拉普拉斯相同且频段子空间一致；两次指标仍不同。这说明结果存在不能用图变化解释的变动，不能把这部分当作独立构图收益。\n- **h16**：相对共享 MSE略降、MAE略升，不构成稳定一致改善。较大图结构差异没有形成明确收益；具体是否是门控抑制、频段噪声或下游抵消，现有证据无法区分。',
      '因此目前不能断言“图分支未被使用”，也不能断言“Gate压制了图分支”。结构差异并不保证预测相关信息增加；Router接近均匀时完整三频段可近似恢复输入投影的缩放，这是一种待测机制，不是已观察事实。',
      '## 无训练诊断的最小设计（需要真实训练后权重）',
      '如果能找到项目外保存的同一实验权重，可用独立脚本严格加载完整模型，使用该实验的缓存、通道顺序、训练集 scaler 和原验证切分，设 eval()、no_grad()，按时间覆盖整个验证集，多 batch 采集。禁止用 strict=False 忽略图分支权重缺失。当前未运行这种前向，因为缺少必要权重；只写前向代码也无法恢复历史实验。',
      '通过 router 层 forward hook 对 logits 做 softmax；Gate Sequential hook 对输出做 sigmoid；融合层 pre/post hook 捕获 H、G、F。不修改核心模型即可采集。',
      '推荐统计：\n1. Router：每个频段均值、标准差、分位数、argmax比例、归一化熵；分别统计全节点和 OT 的12个节点，再保留逐样本及逐batch汇总。\n2. Gate：均值、标准差、min/max、p01/p05/p25/p50/p75/p95/p99、g<0.05比例；按OT/其他通道分开。\n3. Residual：逐样本 ||G||F/||H||F、||g⊙G||F/||H||F、||F-H||F/||H||F、||g⊙G||F/||G||F 及余弦方向；后两者分清原始分支与实际注入。分母接近0单独标记，不用任意大比值主导结论。\n4. 采集OT Token保留率，并测试输出敏感性，避免只凭全通道范数判断OT预测依赖。逐样本统计再汇总，末batch按实际样本数计权，不等权平均batch均值。',
      '## 最值得优先做的一个消融',
      '**冻结同一训练后模型，将融合残差系数从1切换为0，比较正常前向与 F=H 的配对验证预测。** 优先 h4/h8/h16；保持所有其他权重、scaler、输入与模型eval状态相同，统计每个时间窗OT的MAE/MSE变化并做考虑重叠窗口的时间块bootstrap。此消融无需训练，但当前同样受权重缺失限制。',
      '若关闭后几乎无变化，说明该模型对这条路径的最终预测敏感性低；若关闭后变差，说明已训练模型依赖该路径；若变好，说明正常残差在此验证集可能有害。该推理期干预存在表征分布变化，测的是已训练模型的路径依赖，不等同于从头训练“无图分支”的收益。不要直接把 GRAPH_MODE 改为 shared/horizon 当成关闭分支消融。',
      '## 下一步限制',
      '在禁止重新训练且现有权重未落盘的条件下，本次诊断已到证据边界。未来新实验可另行授权保存完整权重、scaler与统计日志；本次未为此更改任何训练代码。']
    REPORT.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'report':str(REPORT),'weight_count':len(weights),'archive_count':len(archives),'log_count':len(logs),'comparisons':comparisons},indent=2))

if __name__=='__main__': main()
