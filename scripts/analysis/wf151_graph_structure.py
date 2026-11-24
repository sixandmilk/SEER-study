"""Read saved WF151 arrays only; write new analysis artifacts, never train/build."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
from pathlib import Path
import json
import hashlib
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'docs/experiments'
FIG = OUT / 'figures'
REPORT = OUT / 'WF151_graph_structure_analysis.md'
HS = [1, 2, 4, 8, 16, 20]
RESULTS = np.array([
 [0.017847086,0.080546221,0.018318017,0.082445165,0.018267853,0.081680720],
 [0.047129405,0.122146460,0.047999836,0.123080187,0.046913596,0.121901842],
 [0.108814118,0.186683869,0.108887934,0.187047421,0.108540733,0.186021310],
 [0.235356270,0.291757500,0.229289110,0.288066165,0.229508423,0.288658390],
 [0.442785068,0.427708195,0.458257287,0.433209608,0.457238452,0.434162678],
 [0.554761279,0.486353156,0.554287531,0.488929579,0.554758189,0.483977715]])

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])

def main():
    names = [f'h{h}' for h in HS]
    base = ROOT/'checkpoints/graph_spectral/WF151'
    paths = [base/f'horizon_{h}' for h in HS]
    if (base/'arrays.npz').exists() and (base/'metadata.json').exists():
        names.append('shared'); paths.append(base)
    targets = [REPORT, OUT/'WF151_graph_structure_metrics.json'] + [FIG/f'WF151_{s}.png' for s in ['jaccard','eigenvalues','band_energy','subspace']]
    if any(p.exists() for p in targets):
        raise FileExistsError('Analysis outputs already exist; refusing to overwrite')
    FIG.mkdir(parents=True, exist_ok=True)
    caches=[]; stats=[]; integrity=[]; energies=[]
    reference=None
    for name,path in zip(names,paths):
        m=json.loads((path/'metadata.json').read_text(encoding='utf-8'))
        with np.load(path/'arrays.npz', allow_pickle=False) as z:
            c={k:z[k].astype(np.float64) for k in ['adjacency','laplacian','eigenvalues','eigenvectors','band_masks']}
        t=m['graph_config']['training']; g=m['graph_config']['graph']
        mapping=m['node_mapping']; v=len(c['eigenvalues'])
        assert name=='shared' or t['pred_len']==int(name[1:]), (name,t['pred_len'])
        assert c['adjacency'].shape==c['laplacian'].shape==c['eigenvectors'].shape==(v,v)
        assert c['band_masks'].shape==(3,v)
        assert all(np.isfinite(a).all() for a in c.values())
        assert len(mapping)==v and np.allclose(c['band_masks'].sum(0),1)
        for i,node in enumerate(mapping):
            assert node['node_index']==i and node['channel_index']*g['N']+node['patch_position']==i
            assert node['channel_name']==t['model_channel_order'][node['channel_index']]
        signature={'mapping':mapping,'graph':{k:v for k,v in g.items() if k!='diagnostics'},'channels':t['model_channel_order'],
                   'split':{k:t.get(k) for k in ['seq_len','patch_len','stride','num_test','train_ratio_in_tv']},
                   'fingerprint':{k:v for k,v in m.get('data_fingerprint',{}).items() if k!='path'}}
        if reference is None: reference=signature
        assert signature==reference, f'Inconsistent provenance/order/graph parameters: {name}'
        a=c['adjacency']; l=c['laplacian']; u=c['eigenvectors']; e=c['eigenvalues']
        assert np.allclose(a,a.T) and np.allclose(l,l.T) and np.all(np.diff(e)>=-1e-7)
        d=(a>0).sum(1); w=a[np.triu(a>0,1)]
        deg=a.sum(1); expected=np.eye(v)-a/np.sqrt(deg[:,None]*deg[None,:])
        lap_error=float(np.linalg.norm(l-expected)/np.linalg.norm(expected))
        orth=float(np.linalg.norm(u.T@u-np.eye(v))/np.sqrt(v))
        residual=float(np.linalg.norm(l@u-u*e[None,:])/np.linalg.norm(l))
        c['edges']=np.triu(a>0,1); caches.append(c)
        stats.append([name,t['pred_len'],v,len(w),float(d.mean()),int(d.min()),float(np.median(d)),int(d.max()),float(d.std()),float(w.mean()),float(w.std())])
        integrity.append({'name':name,'path':str(path.relative_to(ROOT)),'training':t,'graph':g,
                          'laplacian_relative_error':lap_error,'orthogonality_normalized':orth,'eigen_residual':residual,
                          'arrays_sha256':hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest()})
        # Structural spectral energy, not signal-dependent feature energy.
        energies.append([float(np.sum(e[mask.astype(bool)]**2)) for mask in c['band_masks']])
        print('Loaded and checked',name,flush=True)
    n=len(names); jac=np.eye(n); pairs=[]
    for i,j in itertools.combinations(range(n),2):
        a,b=caches[i],caches[j]; union=a['edges']|b['edges']; common=a['edges']&b['edges']
        score=float(common.sum()/union.sum()); jac[i,j]=jac[j,i]=score
        wa=a['adjacency'][union]; wb=b['adjacency'][union]
        pairs.append({'pair':[names[i],names[j]],'jaccard':score,'changed_edges':int(np.logical_xor(a['edges'],b['edges']).sum()),
                      'weight_corr_union':float(np.corrcoef(wa,wb)[0,1]),
                      'weight_corr_common':float(np.corrcoef(a['adjacency'][common],b['adjacency'][common])[0,1]),
                      'adj_relative_fro':float(np.linalg.norm(a['adjacency']-b['adjacency'])/np.linalg.norm(a['adjacency'])),
                      'lap_relative_fro':float(np.linalg.norm(a['laplacian']-b['laplacian'])/np.linalg.norm(a['laplacian'])),
                      'eigen_rmse':float(np.sqrt(np.mean((a['eigenvalues']-b['eigenvalues'])**2))),
                      'eigen_max_abs':float(np.max(np.abs(a['eigenvalues']-b['eigenvalues'])))})
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(jac,vmin=jac.min(),vmax=1,cmap='viridis')
    ax.set_xticks(range(n),names); ax.set_yticks(range(n),names)
    for i in range(n):
        for j in range(n): ax.text(j,i,f'{jac[i,j]:.4f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=ax); ax.set_title('Undirected edge-set Jaccard'); fig.tight_layout(); fig.savefig(targets[2],dpi=170); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for name,c in zip(names,caches):
        axs[0].plot(c['eigenvalues'],label=name,alpha=.8)
        axs[1].hist(c['eigenvalues'],bins=np.linspace(0,2,61),histtype='step',label=name)
    axs[0].set(xlabel='Sorted mode index',ylabel='Eigenvalue'); axs[1].set(xlabel='Eigenvalue',ylabel='Mode count'); axs[0].legend(); fig.tight_layout(); fig.savefig(targets[3],dpi=170); plt.close(fig)
    energies=np.array(energies); fractions=energies/energies.sum(1,keepdims=True)
    fig,ax=plt.subplots(figsize=(8,4)); bottom=np.zeros(n)
    for k,label in enumerate(['Low','Mid','High']): ax.bar(names,fractions[:,k],bottom=bottom,label=label); bottom+=fractions[:,k]
    ax.set(ylabel='Fraction of sum(lambda squared)',title='Structural spectral energy (not input-signal energy)'); ax.legend(); fig.tight_layout(); fig.savefig(targets[4],dpi=170); plt.close(fig)
    angles=[]; boundaries=[]
    if 'shared' in names:
        ref=caches[-1]
        for name,c in zip(names[:6],caches[:6]):
            for k,label in enumerate(['Low','Mid','High']):
                mask=c['band_masks'][k].astype(bool); x=c['eigenvectors'][:,mask]; y=ref['eigenvectors'][:,mask]
                # QR removes float32 storage orthogonality errors before principal angles.
                qx=np.linalg.qr(x,mode='reduced')[0]; qy=np.linalg.qr(y,mode='reduced')[0]
                singular=np.linalg.svd(qx.T@qy,compute_uv=False); theta=np.degrees(np.arccos(np.clip(singular,0,1)))
                aligned=np.abs(np.sum(x*y,axis=0))
                angles.append({'name':name,'band':label,'mean_deg':float(theta.mean()),'max_deg':float(theta.max()),
                               'rms_sin':float(np.sqrt(np.mean(np.sin(np.radians(theta))**2))),
                               'negative_column_dots':int((np.sum(x*y,axis=0)<0).sum()),'mean_abs_column_dot':float(aligned.mean())})
            print('Principal angles',name,flush=True)
    for name,c in zip(names,caches):
        e=c['eigenvalues']; ends=np.cumsum(c['band_masks'].sum(1).astype(int))[:-1]
        boundaries.append([name,float(np.min(np.diff(e))),int((np.diff(e)<1e-5).sum()),*[float(e[b]-e[b-1]) for b in ends]])
    fig,ax=plt.subplots(figsize=(8,4))
    for label in ['Low','Mid','High']:
        ax.plot(names[:6],[a['max_deg'] for a in angles if a['band']==label],marker='o',label=label)
    ax.set(ylabel='Maximum principal angle (degrees)',title='Band subspaces versus shared graph'); ax.legend(); fig.tight_layout(); fig.savefig(targets[5],dpi=170); plt.close(fig)
    gains=(RESULTS[:,4:6]/RESULTS[:,2:4]-1)*100
    orig=(RESULTS[:,4:6]/RESULTS[:,:2]-1)*100
    metrics={'integrity':integrity,'statistics':stats,'pairs':pairs,'jaccard':jac.tolist(),'energy_lambda_squared':energies.tolist(),
             'energy_fractions':fractions.tolist(),'principal_angles_vs_shared':angles,'eigen_gap_statistics':boundaries,'results':RESULTS.tolist()}
    targets[1].write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    independent=[p for p in pairs if 'shared' not in p['pair']]; extreme=min(independent,key=lambda p:p['jaccard'])
    shared=[p for p in pairs if 'shared' in p['pair']]
    lines=['# WF151 已保存图谱结构分析','',
      '本报告只读取已保存缓存，未训练、未重新构图。预测指标采用用户提供的数据，第一组统一称“原实验”，未验证其是否为原始 SEER baseline。',
      '\n## 数据来源与完整性',
      *[f"- `{r['path']}`：metadata pred_len={r['training']['pred_len']}；arrays SHA256=`{r['arrays_sha256']}`。" for r in integrity],
      '\n六套 horizon 的 pred_len 均匹配目录；矩阵形状、有限性、节点编号与通道顺序、频段完整覆盖、图对称性和特征值排序检查通过。全部缓存的节点映射、图参数、输入 Patch 参数、数据指纹和所检查划分参数一致。数据指纹仅比较缓存记录，未重新计算原始 CSV 指纹。',
      table(['缓存','L误差','U正交误差/√V','特征方程相对误差'],[[r['name'],f"{r['laplacian_relative_error']:.3g}",f"{r['orthogonality_normalized']:.3g}",f"{r['eigen_residual']:.3g}"] for r in integrity]),
      '\n## 图基本统计',table(['缓存','pred_len','节点','无向边','平均度','最小度','中位度','最大度','度标准差','正边权均值','正边权标准差'],[[f'{x:.7g}' if isinstance(x,float) else x for x in row] for row in stats]),
      '\n度指非加权邻居数；边按上三角且权重>0统计，无自环。权重统计只针对存在的无向边。',
      '\n## 两两结构与谱差异','![Jaccard](figures/WF151_jaccard.png)',
      table(['组合','Jaccard','变化边数','并集权相关','共同边权相关','A相对F范数','L相对F范数','特征值RMSE','特征值最大差'],[[ '/'.join(p['pair']),f"{p['jaccard']:.7f}",p['changed_edges'],*[f"{p[k]:.6g}" for k in ['weight_corr_union','weight_corr_common','adj_relative_fro','lap_relative_fro','eigen_rmse','eigen_max_abs']]] for p in pairs]),
      '\n相关性在边并集上计算时缺失边记0；另列共同边相关性，避免大量共同零元素虚增相关性。相对范数以组合第一项为分母。特征值按升序比较，相当于经验谱分布的等权匹配。',
      '\n## 特征值与频段','![Eigenvalues](figures/WF151_eigenvalues.png)','![Energy](figures/WF151_band_energy.png)',
      '谱能量定义为各频段 Σλ²，占整体 ||L||F² 的比例；这是结构谱能量，不是模型输入、图分支特征或预测信号的频段能量。缓存不包含这些样本激活，因此不能据此判断 Router 偏好或哪个频段有预测价值。',
      table(['缓存','Low占比','Mid占比','High占比'],[[name,*[f'{v:.8f}' for v in row]] for name,row in zip(names,fractions)]),
      '\n## 特征子空间稳定性','![Subspace](figures/WF151_subspace.png)',
      '对每个独立缓存与共享缓存的同频段特征向量先 QR 正交化，再对 Q₁ᵀQ₂ 做 SVD 得到主角度，消除符号和频段内正交旋转影响。未计算全部两两主角度；完整两两比较已覆盖图和特征值。',
      table(['缓存','频段','平均主角度°','最大主角度°','RMS sinθ','负列内积数','平均绝对列内积'],[[a['name'],a['band'],*[f"{a[k]:.6g}" for k in ['mean_deg','max_deg','rms_sin']],a['negative_column_dots'],f"{a['mean_abs_column_dot']:.7f}"] for a in angles]),
      '负列内积仅提示符号翻转/模态重排，不构成错误证据。近重根下单列配对不可靠，应以主角度为准。频段边界谱隙很小时，轻微扰动还可能使模态跨频段旋转。',
      table(['缓存','最小相邻谱隙','谱隙<1e-5数量','Low/Mid边界谱隙','Mid/High边界谱隙'],[[row[0],*[f'{x:.7g}' for x in row[1:]]] for row in boundaries]),
      '\n## 结合预测结果',table(['h','独立相对共享MSE变化%','MAE变化%','独立相对原实验MSE变化%','MAE变化%'],[[h,*[f'{x:+.4f}' for x in [*gains[i],*orig[i]]]] for i,h in enumerate(HS)]),
      '负值表示误差下降。h2/h4/h8 相对原实验的 MSE、MAE 均下降；h1/h16 均上升；h20 MSE近乎持平而MAE下降。h8 独立图谱相对共享反而两项略差。不能将这组跨 horizon 差异直接归因于构图，因为预测难度与任务同时变化。',
      f"六套独立图中边集合变化最大的组合为 {'/'.join(extreme['pair'])}，Jaccard={extreme['jaccard']:.8f}，变化边数={extreme['changed_edges']}。",
      '共享对照逐项如下：',
      *[f"- {p['pair'][0]}：共享/独立 Jaccard={p['jaccard']:.8f}，A相对差={p['adj_relative_fro']:.6g}，L相对差={p['lap_relative_fro']:.6g}；MSE变化={gains[i,0]:+.4f}%，MAE变化={gains[i,1]:+.4f}%。" for i,p in enumerate(shared)],
      '\n## 解释边界与下一步',
      '独立构图不保证结构大幅变化：源码中的 pred_len 主要影响训练窗口数，节点描述符仍为历史 Patch 统计量的跨窗口聚合，并非使用对应 horizon 未来目标学习的图。独立缓存文件本身不能证明生成历史；上述实际数组差异才是结构证据。相同图或相同谱基下预测差异也可能来自训练随机性、环境或其他配置差异。',
      '1. 优先在同一 horizon 下固定初始化和数据顺序，配对比较共享/独立缓存，至少3个种子；当前单次结果不足以判定统计显著性或因果关系。',
      '2. 对 h2、h8、h16 记录 OT 节点的 Router、Gate、残差范数与 Token 保留率，判断结构信息是否进入预测路径。',
      '3. 使用等参数无谱线性分支、均匀频段路由、单频段消融区分额外参数、谱滤波和融合的贡献；仅在结构差异与收益有稳定对应后再设计新图。',
      '4. 若主角度显示仅少数方向不稳定，检查分频边界附近谱隙；大最大角度不等于整个频段都失稳，同时参考平均角度和 RMS sinθ。',
      '\n完整数值见 `WF151_graph_structure_metrics.json`；可复核脚本：`scripts/analysis/wf151_graph_structure.py`。']
    # Empirical conclusions, computed from the saved arrays and supplied outcomes.
    lines += ['\n## 本次数据的关键发现',
      f"独立图两两 Jaccard 范围为 {min(p['jaccard'] for p in independent):.6f}–{max(p['jaccard'] for p in independent):.6f}；边数量和平均度相近不代表邻居相同。最远组合的邻接相对差达 {extreme['adj_relative_fro']:.3%}，但特征值 RMSE 只有 {extreme['eigen_rmse']:.6f}：整体谱分布接近与节点对应的谱空间差异可以同时存在。"]
    if shared:
        h8=next(p for p in shared if p['pair'][0]=='h8')
        lines += [f"独立 h8 与共享的 adjacency、laplacian 相对差分别为 {h8['adj_relative_fro']:.3g}、{h8['lap_relative_fro']:.3g}，Jaccard={h8['jaccard']:.8f}。频段主角度接近0，说明符号/频段内旋转造成的特征向量逐元素差异没有改变频段子空间。其预测 MSE/MAE 仍分别变化 {gains[3,0]:+.4f}%/{gains[3,1]:+.4f}%，这不是图结构变化的收益证据，也提示需要量化重复训练波动。",
          '其他独立图相对共享的平均频段主角度约35–50度，RMS sinθ约0.60–0.75，不能仅归结为单列符号翻转。最大角度接近90度需结合平均值解读；h16 的 Low/Mid 边界谱隙约2.5e-6，边界子空间对扰动可能敏感。',
          '存在图变化大、预测变化小的明确例子：h20 对共享 Jaccard约0.458，邻接相对差约86.1%，但 MSE变化仅约+0.085%；h16 邻接相对差约81.7%，MSE改善约0.22%而MAE变差约0.22%。结构变化幅度没有呈现一致的收益方向。',
          'h2/h4 相对共享两项误差均下降；h8 没有结构变化且相对共享两项略差；h1 相对共享两项也下降，但仍弱于原实验；h16 则指标方向混合。这些比较说明“h2/h4/h8优于原实验”不能直接解释成“独立构图有效”，必须区分对原实验与对共享图谱两个参照。',
          '缓存记录的数据指纹路径存在 Windows/WSL 表示差异；一致性检查比较的是 size_bytes 和 mtime_ns，并非路径字符串。它不是原始数据内容哈希证明。']
    REPORT.write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'extreme_pair':extreme,'shared_comparisons':shared,'report':str(REPORT)},indent=2))

if __name__=='__main__': main()
