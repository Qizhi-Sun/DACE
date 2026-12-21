# 独立对照实验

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
