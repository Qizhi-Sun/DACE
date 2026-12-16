# DACE 相对收益 PPO 训练

> 历史版本 · 本文记录动态乘子 PPO 和当时的实验，代码与命令对应 Git 快照 76d419e。新版训练入口、算法及复核方法见[逐对手 LP](DACE_逐对手LP.md)。

正式入口为 `scripts.train_relative`。当前实现面向 OpenSpiel 的双人 Leduc，也可用 Kuhn 做测试。仅使用采样收益训练，冻结种群并训练 GRU 后才调用精确最佳响应。不要用旧版 `scripts.run_all` 读取新格式。

## 运行与恢复

在项目根目录、安装了 PyTorch、OpenSpiel、SciPy、NumPy 和 PyYAML 的 Python 环境下运行。此工作机的 `.venv-dace` 继承已有 RL 环境的 CUDA 版 PyTorch。

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv-dace\Scripts\python.exe -u -m scripts.train_relative --config configs/leduc_relative.yaml
```

启动前确认没有同目录任务正在写入。中断后在相同配置下重跑上述命令即可继续。可加 `--seed 11` 只跑单个种子。使用 `configs/leduc_relative_smoke.yaml` 可跑两块 CPU 测试，输出目录独立。更改预算或门槛时换用新的输出目录。

本次后台任务的进度、错误和启动进程号分别在 `outputs_relative/training.log`、`training.err`、`training.pid`。查看最新进度可运行

```powershell
Get-Content outputs_relative\training.log -Tail 10
Get-Content outputs_relative\training.err -Tail 10
Get-Content outputs_relative\leduc\relative\11\population.json -Raw |
    ConvertFrom-Json | Select-Object warm_rounds,completed_blocks
```

先生成目标对手。热启动按完整轮提交，第二阶段按完整扩张块提交。中断时只保留已经提交的训练进度，未提交的块会重跑。冻结、GRU 和精确评估各自按完成文件恢复。

## 一轮训练做了什么

1. 双方从均匀策略开始，经过四轮 Nash-PSRO 得到 5×5 收益矩阵。每格采样 16,384 手。求解并冻结这一矩阵的己方 Nash 出场概率 $p_0$。这与旧版精确矩阵热启动是不同实验。
2. 每个种子用三个独立打乱的周期遍历 17 个目标。每个周期含一个均匀对手、8 个规则对手和 8 个 PPO 对手。51 个块指训练尝试次数。全部完成时风险库有 107 个位置，包含初始 5 个和每块 2 个，可能存在行为相近的策略。
3. 每个候选先训练 10 万个己方决策步。每约 1 万步，用 2,048 手配对样本估计各风险对手上的退化 $d_j=u(p_0,b_j)-u(a,b_j)$。更新 $\lambda_j\gets\max(0,\lambda_j+8(d_j-0.025))$，按 $1:\lambda_1:\cdots:\lambda_m$ 抽取目标与风险对手。更新时保留网络和优化器。
4. 冻结中途快照，用 10 万步训练一套相对反制并加入风险库，再继续训练候选约 5 万步。B 每手以相同概率遇到候选或基准。对阵候选时保留 B 的回报，对阵基准时取相反数，因此 B 的期望训练回报为 $d/2$。网络看不到对手身份。候选完成后，再用两个独立种子各训练 10 万步，从二者中选出采样退化较大的一个加入库。达到上限仍超限时不再追加训练。
5. 用独立的校准样本估计 $U=\max_j(\hat d_j+2\,\mathrm{SE}_j)$。若 $U\le 0.025$，候选按纯策略送审。否则只送审预先固定的组合，候选份额为 $0.9\times 0.025/U$，其余份额给基准。小于 5% 的份额直接淘汰。入池和最终冻结各使用新样本，每个对手 16,384 手。固定份额乘以审核时的 $U$ 必须过线，最终审核覆盖所有后续新增风险列。被淘汰的候选不会加入部署名单。
6. 冻结后，GRU 训练使用独立的训练和验证对手集合，按组件估计收益。部署类 `dace.relative_agent.RelativeAgent` 首手用基准，其后对审核通过的概率向量按预测收益排序，每手只抽一次底层 Actor。不要单独部署组合中的原始网络。
7. 用 OpenSpiel 在完整 Leduc 中计算基准与每个最终选项的真实最坏收益。结果仅用于评价，不修改名单。对手搜索和两倍标准误筛选均不能提供全局安全保证，也没有校正多重比较。若实际超限，应如实计入报告。

## 查看结果

各自位于 `outputs_relative/leduc/relative/<seed>/`。

| 文件 | 解释 |
|---|---|
| `environment.json`、`config_resolved.yaml` | 环境、设备与实际预算 |
| `population.json` | 热启动矩阵、基准、风险库、各块目标及入池结果 |
| `blocks/NNNN.json` | 动态权重、反制训练、校准与审核。每行四列依次为基准收益、候选收益、退化与配对标准误 |
| `frozen.json` | 最终复查、允许上场的概率向量、采样 M 和 R。M 与 R 的行对应可部署选项，列按 population.json 的 risks 与 targets 排列。报告矩阵采用独立采样，可能与审核值有采样差异 |
| `context.pt`、`context_metrics.json` | 训练完成的 GRU 与验证指标 |
| `exact_audit.json` | 每个冻结选项的 W、相对基准的可利用度增幅及真实超限数 |

统计时分别报告目标访问次数、入池数、最终保留数、纯策略及组合数量和真实超限数。三轮遍历只能证明训练任务覆盖情况，不能证明对手空间已覆盖。
