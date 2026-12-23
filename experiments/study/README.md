# Leduc 训练与对比实验

本轮执行[实验方案](../DACE_创新点验证与外部对比方案.md)中的 E1 到 E6。只比较训练决策步数。所有配置只包含 Leduc。正式数据在仓库根目录的 `outputs_study/long`，流程测试使用独立目录 `outputs_study/smoke`。

## 一次训练经过哪些步骤

1. 开发种子为 901、902。正式种子为 1101 至 1112。每个种子独立建立百轮热启动，做两次配对扩张。每次扩张把 17 个目标各打乱三轮，共 51 块。统计时先平均同一热启动下的两次重复，再比较 12 个独立种子。
2. 每个种子建立两个座位的热启动。正向实验使用默认座位，镜像实验由玩家 1 先行动，训练玩家 0 的后手 C。手内 PPO 每次响应训练 10 万个受训方决策步。每个完整双方方法按 2,000 万热启动加 1,020 万扩张合计 3,020 万步。镜像 C 单独计费。
3. 自博弈从零训练 3,020 万个受训方决策步，每手随机选择受训座位，另一方也用当前网络。每 20 万步保存一次网络，保留优化器。报告末次网络、末十次等权、快照加 LP 三种表现。快照加 LP 无可行解时记录该缺口，不借用基准策略。
4. 补充平均策略使用 OpenSpiel 的 NFSP 和结果采样 MCCFR。计数包括双方非机会决策，按完整手或一对采样轨迹结束，实际数不超过 3,020 万。这两种计数与受训方 PPO 步的训练含义不同，分开解读。
5. 两个开发种子的四组离线评估完成后，按平均审核退化上限 0.015、0.020、0.025、0.035 锁定验证收益最高的参数。不可行的组合保留为空。只有锁定后才能进行正式离线计分。训练使用采样表，完整博弈只用于冻结后计分以及明确标注的完整博弈外部参照。
6. 在线评估为独立模拟对局。各方法每场重新开始，前 32 手和 64 手共用同一条 64 手轨迹。决策不依赖剩余场长。无历史 LP 从第一手就使用固定解，GRU 首手用基准。另设同开局对照。每个测试模板重复 128 场。

## 结果和研究问题如何对应

|实验|训练与比较|主要输出|
|---|---|---|
|E1|固定初始风险库，比较对偶、打乱、均匀、正损失与只练目标。开发集增加原始对偶比例。第 1、18、35 块额外执行同起点比较|rows.csv，scores.csv|
|E2|固定 E1 对偶或 Nash 己方种群，每种反制各训 51 次，比较不扩张、普通反制、单目标相对反制、等权与交替反制。用独立重采样的初始库解、跨目标混合和历史加权混合测漏检|coverage.csv，scores.csv|
|E3|C、A、U1、U2 四格联合消融，Nash、Uniform、PSD、分段响应与乘法权重更新的 APSRO 变体、自博弈及补充平均策略|training_steps.csv，fixed.csv，frontiers.csv|
|E4|冻结双方种群，比较逐对手 LP、统一底线、两点混合、单策略、固定均衡和种群 RNR。交叉组合 C 与 Nash 的双方种群|scores.csv，matched.csv|
|E5|训练 C、Nash、PSD 的历史预测器。比较无历史、GRU、预求解选项、选单策略、按历史回报更新的 Exp3 和原生对照。另做双座位对打及跨手攻击|online.csv，head.csv，stress.csv|
|E6|完整博弈 RNR 与 OX 目标的直接 LP 求解。OX 分别从第 151 轮 Nash 和百轮基准开始，另测公共牌后反制与 5% 目标模型偏差|scores.csv 的 vs_start、post_board、misspecified 等列|

主方法每组冻结后针对 5 个相同目标和平均解各训练一个相对反制，另训一个针对平均解的普通反制。每个攻击者各 10 万步。攻击、单侧诊断和预测器训练单独记录，不计入参赛种群的步数。跨手攻击在候选风险对手之间选择，根据对局阶段和上一手输赢使用策略梯度训练，衡量此类对手能造成的整场损失。完整树 RNR 和 OX 没有额外 PPO 训练，不能作为种群扩张的消融证据。APSRO 变体使用每轮四段延续训练，单列为补充对照。

最终报告在 `long/report/报告.md`。主要读 `tests.csv` 的配对区间及 `differences.csv` 的逐种子差异。只有增益区间下界大于 0，且完整退化差区间上界不超过 0.0025，才能支持有限额外退化下的收益优势。审核退化、完整博弈退化和可利用度变化分别列为 risk、full、exploit。在线表中负的 h 表示切换后第几手，正值为前 h 手的平均收益。

## 查看与恢复

每个队列的进度文件为 `status_prepare.json`、`status_reference.json`、`status_study.json`。读取 pid、running、pending、failed 和更新时间，结合进程与最新检查点判断。正在等待前置任务的队列允许 running 为空。任务日志在 `logs`，成功凭据在 `receipts`。每个种子下有 `warm0`、`warm1` 和两次重复 `t0`、`t1`。训练步数从检查点和每个分支的 `expansion/summary.json` 读取。

从仓库根目录运行。只对已经退出的队列执行对应行。三个队列可各自在一个终端中运行。所有队列都已退出时也可单独运行 `--part all --workers 3` 恢复。

```powershell
$env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$py = (Resolve-Path '.\.venv-dace\Scripts\python.exe').Path
& $py -u -m experiments.study.run --part prepare --workers 2
& $py -u -m experiments.study.run --part reference --workers 1
& $py -u -m experiments.study.run --part study --workers 1
```

`prepare` 运行两种座位热启动和自博弈，`reference` 运行 MCCFR 与 NFSP，`study` 按依赖完成扩张、审核、选参、在线对局和报告。运行 `--smoke` 会缩小训练、对局与参数网格，只用于检查执行过程。
