# 独立对照实验

最新外部对照见 [DACE-C 与 RNR、OX-Search 的等强化学习预算实验](外部安全利用对照.md)。

最新的己方扩张、风险对手扩张和双方联合实验见 [三阶段并行实验](三阶段并行实验.md)。入口为 `python -m experiments.three_stage`。

## 固定目标概率的长期消融

本实验检验 LP 对偶权重能否指出哪些风险对手最值得训练。在已有的两套 100 轮热启动上，各使用 5 个新的扩张随机种子。每个配对重复共享热启动、目标顺序、网络初始化、PPO 随机种子和收益估计随机数。三个分支各自更新己方种群，始终使用相同的 101 个风险约束。目标库有 17 个对手，每轮打乱一次，各出现一次，共 6 轮。每块训练 100,000 个己方决策步，追加一行收益表，每列采样 16,384 手。

每手以 50% 概率抽目标，剩余 50% 按下表分配。实际抽样比例会在 50% 附近波动。目标为均匀随机时，风险库中的同打法不参与该块的抽样，仍保留在 LP 中。

| 分支 | 风险侧内部的概率 | 要回答的问题 |
|---|---|---|
| fixed | 非负对偶变量除以可抽取部分的总和 | 按对偶权重训练的效果如何 |
| fixed_uniform | 在可抽取风险对手中均匀分配 | 有针对性的分配是否优于平均分配 |
| fixed_shuffle | 把本分支归一化后的风险权重逐块随机置换，包含零权重 | 保留权重的集中程度，破坏权重与对手的对应关系会怎样 |

若可抽取的对偶权重和为零，三组都均匀抽风险对手，记录次数。三组各自根据所处种群求 LP，后续对偶向量可能不同。此处测量连续采用一种扩张规则的总体效果。固定各半改变了原始对偶目标的风险系数。

### 预先指定的评价口径

主比较在第 102 块、内部预算 0.025，先对 17 个目标分别求解元策略并用独立样本计分，再取相对冻结基准的平均增量。分别计算 fixed 减 fixed_shuffle 和 fixed 减 fixed_uniform 的配对差值。前一项直接检验风险权重与对手的对应关系。报告同批策略在 44 个既有审核对手上的最大退化、各目标最大退化的均值和超过 0.025 的目标比例。收益上升伴随风险恶化时须明确报告代价。审核集复用旧实验，每列采样 65,536 手，不参与训练或挑选检查点。

每 17 块记录一次，起点和终点另扫八档 LP 预算。以配对扩张重复为统计单位，分别在两套热启动内部有放回抽样 10,000 次，给出差值的 95% 分位区间。区间只描述固定热启动和计分表下的扩张随机性。十组配对共享两套热启动，不等于十次独立的全流程训练。小样本区间只作描述，需结合分热启动结果。区间报告参考 [Agarwal 等，NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/file/f514cec81cb148559cf475e7426eed5e-Paper.pdf)。

### 运行和恢复

使用下节列出的同一套输入资产。在根目录运行以下命令，重复执行时检查输入和已完成的块并续跑。短跑使用 `--smoke`，另存到独立目录。运行中仅查询进度可使用 `--status`。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& .\.venv-dace\Scripts\python.exe -u -m experiments.fixed_share --workers 3
```

正式数据位于 `outputs_fixed_share/long`。每个分支保存每块训练记录和策略，每 17 个策略一批缓存独立计分。每组配对全部完成后更新 `report/primary.csv` 和 `report/paired_differences.csv`。只有 `report/progress.json` 的 `complete` 为真才是最终结果。

## 其他入口

从项目根目录用 `python -m experiments.<模块名> --help` 查看各自入口。主线训练、在线决策和正式报告均不导入这个目录。

- `candidates` 合并了原来的 `scripts.train_candidates` 与 `dace.offline_candidates` 中的独立候选实验。这个对照利用扑克完整博弈信息构造候选，须单独解释结果。
- `evaluate_normal`、`report_normal`、`diagnose_candidate_choice`、`diagnose_risk_pool` 用于固定候选与风险覆盖分析。
- `safe_actor_probe`、`report_safe_actor_probe`、`warmstart_reference` 用于单策略和热启动基准分析。

需要复现旧主线的冻结选项筛选流程时，使用 Git 检查点 `c23c031`。当前主线的 [在线 LP 说明](../docs/DACE_逐对手LP.md) 单独说明了两版部署方式的差异。

## Leduc 三组配对实验

从根目录运行。沿用 `outputs_online_lp_warm100_expand102/leduc` 下种子 11、22 的热启动、冻结策略和历史模型及测试对手缓存。还需 `outputs_sampling_coverage` 和 `outputs_risk_scale` 的覆盖列、独立审核对手、目标及测试收益表。批量 LP 使用 SciPy 1.17.1 内置的 HiGHS 接口。历史评估默认使用 CUDA，绘图使用微软雅黑。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$py = (Resolve-Path '.\.venv-dace\Scripts\python.exe').Path
& $py -m experiments.ablation --workers 5
& $py -m experiments.paired --workers 3
foreach ($seed in @(11, 22)) {
    & $py -m experiments.history --seed $seed --workers 5
}
& $py -m experiments.report_paired
```

- `ablation` 从第 100 轮冻结 101 个风险对手，五组各扩张一轮目标库。每块训练前求一次目标 LP，之后保持采样分布固定。`leduc` 仅为这些实验提供批量对局和 PPO 采样。
- `paired` 独立计分，按八档预算重解目标 LP。审核对手不参与扩张或筛选。
- `history` 使用第 406 个检查点、累计 408 次风险搜索后保留的列和原历史模型。两个种子的 13 种配置共生成 26 份轨迹。每手保存实际收益、条件收益估计、审核最大退化、双方策略编号。汇总时按定义将明确使用基准的手次退化置零。
- `report_paired` 只读取已完成的表格。在 `outputs_paired_dace/report` 写入 PDF、PNG 和 CSV。在线比较同预算配对，空历史只有 0.025，基准与贪心不使用预算。所有 `over` 均以 0.025 为固定参照。

完整实验会复用已写入的检查点和轨迹。若更换输入、采样算法或预算，先在 `ablation.py` 中为 `ROOT` 选择新目录。快速检查可运行 `experiments.ablation --smoke` 和 `experiments.history --smoke --seed 11`，各自独立保存，不进入报告。
