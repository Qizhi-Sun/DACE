# DACE-Switch 六环境正式实验

本批使用新种子 1601 至 1605。每个环境独立训练，研究同一方法能否在不同博弈中起作用。每个任务完成后写入 receipts，训练中断可以从上次成功保存的块恢复。小规模验证使用独立目录和种子。

| 队列 | 环境 | 训练代码 | 并行进程 | 正式任务 | 小规模任务 |
|---|---|---|---:|---:|---:|
| leduc | Leduc Poker | 470f1db | 4 | 45 | 9 |
| cards | 单骰六面吹牛骰、五张暗牌竞价，分值降序 | 15b6754 | 7 | 260 | 52 |
| particles | Simple Push 1 对 1、Simple Tag 1 对 1、Simple Adversary 1 对 2 | 6e2161f | 8 | 390 | 78 |

任务数同时计入准备、训练和评价。5 个种子是独立统计单位。新增五个环境的队列键最后一位为己方实际角色 0 或 1，每种子分别训练两种角色。配置的 repeats=2 对应该索引，不能再乘两次。Leduc 沿用原图固定己方玩家 0，每种子一次。

## 研究问题和预算

对照包含完整 Switch、保留对偶引导但关闭己方切换的 dual、固定三类训练份额为 50% / 25% / 25% 并类内均分的 fixed_equal、Nash-PSRO、PSD-PSRO 和自博弈。dual 仍允许在风险求解时生成条件反制。另在冻结后比较整局反制和条件反制。对偶变量取自求解风险线性规划的结果。

- Leduc 使用原版流程，每侧每轮 10 万决策，100 轮热启动加 51 个扩张块，每方法每种子合计 3,020 万步。17 个目标。条件反制 6 轮。策略生成和风险估值各采样 400 万手。原生自博弈和快照加 LP 分开计分，在线仅评估原生自博弈。若快照池无可行混合，检查 infeasible.json。
- 新增五个环境每侧每轮 5 万决策，32 轮热启动加 27 个扩张块，每方法每种子每角色 590 万步。9 个目标由均匀随机、4 个规则和 4 个独立 PPO 对手组成，各访问三遍。新增长期风险对手接受独立复核。自博弈从头连续训练 59 轮，另报最后一个快照。快照接入共同求解器时可以使用一个整体热启动基准作为回退项。
- 预算按同环境、同角色的策略训练步数对齐。跨环境预算不同。对手库、矩阵估值与切换采样、独立审核、历史预测器训练均另计。GPU 用于 PSD 的策略距离计算和历史预测器，环境模拟和小批 PPO 用 CPU 并行。
- 新增环境的主要风险参数为 0.025，临时反制惩罚系数为 0.5。冻结后在相同追加风险列上另外求解 0.0125 和 0.05 两个门槛。不同游戏的效用尺度不同，逐游戏报告。固定目标的收益、逐对手最大退化、最坏收益变化与在线收益分开统计。
- 新增环境在线评估使用独立对手实例，每种场景每个对手 64 场，记录 8、32 和 64 局累积平均。场景包括固定、半程换人、四分之一处换人、先均匀随机后换测试对手。最后一项测试预定切换，不能据此断言可防御主动适应我方策略的攻击。GRU 组和 same-start 组都在首局使用冻结基准，static 从第一局使用固定混合。历史训练和测试的对手库分别生成，规则类型可能重合。

## 实现边界

Leduc 的原版策略在公共牌出现时可切换。初次启动的复现脚本把 dual 也加入了切换名单，已在 470f1db 修复。错误的 1601 号 dual 部分轨迹已移入 leduc_invalid_dual_a88c0b1，排除在正式目录之外。其余有效快照保留。修复后要求 switch 和 fixed_equal 的新增策略全部为 lookup，dual、nash 和 psd 全部为 mlp。

吹牛骰在两次有效叫价后切换。暗牌竞价在前两轮结算后、双方都未提交第三轮暗牌时切换。两者提前编译 OpenSpiel 的合法转移和终局规则以批量模拟，训练用轨迹抽样估值，冻结后才计算完整收益和最优反制。每块搜索和估值各 262,144 局，条件反制 4 轮。

MPE 使用与 MPE2 1.2.0 逐步核对的批量模拟器。环境状态连续，动作离散。Simple Adversary 的两名合作者共享队内观测，联合选择 25 种动作组合之一。每周期按一个阵营决策计步。各局 25 步，双方均在完成第 10 步后，用第 0、5、10 步的己方可见观测选择后续策略。候选最多 5 个，使用 1,536 个样本配对比较，训练一个隐藏层宽度为 48 的网络估计后续收益差。扩张时针对当前目标生成两轮临时反制，最终求解覆盖全部目标。MPE 的 hands 字段沿用公共配置，不用于运动轨迹采样。

MPE 采用下列零和训练变体，右侧阵营效用等于左侧相反数。下表的原始奖励为 25 步均值。原生奖励同轨迹独立记录，不能写成按原生非零和目标重新训练。

| 场景 | 阵营 0 的训练效用 |
|---|---|
| Push | 阻拦方原始平均奖励除以 2 |
| Tag | 逃逸方原始平均奖励取负再除以 10，包含边界罚分 |
| Adversary | 合作方共享的原始平均奖励取负再除以 2 |

每个新增环境用 3 个独立初始化分别训练针对基准、目标均值混合、相对退化的 3 类审核策略，共 9 个。MPE 的 full、exploit 留空，audit 为共同面对这组攻击时观测到的最大退化，empirical_worst_change 比较两者在该组攻击下的最坏收益。两者均为有限样本估计，攻击集合按本方法冻结结果单独生成。不得将其当作精确上界。raw_0 和 raw_1 固定对应物理阵营编号，native_delta_0 和 native_delta_1 是相对热启动的原始收益改变量。

## 结果与恢复

查看每个队列目录下的 status_all.json、receipts、logs、config_resolved.yaml。成功结束时生成 complete_all.json。读取正式结果时只使用下列目录，不递归混入检查目录和隔离目录。

- Leduc 在 new-work 的 ~/DACE/outputs_generalization/leduc。每个 s种子/t0 下有 scores.csv 和 online/方法/results.csv。
- 其余在 work 的 /data/sqz/dace_g6/cards 和 /data/sqz/dace_g6/particles。每个 游戏/s种子/seat角色/方法 下有 state.pkl、frozen.pkl、scores.csv、gru.pt 和 online.csv。
- 对照 GitHub 提交后从 GitHub 拉取并打包，服务器校验摘要、验证 Git bundle，再快进合并。work 为两个队列各自固定了独立 Git 工作目录。

如需恢复，确认同名队列已退出，保持配置与目录不变。以下命令用于各自的服务器。使用 tmux 保持进程运行。

```bash
# new-work
cd ~/DACE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DACE_GPUS=0
outputs_study/venv/bin/python -u -m experiments.generalization.leduc --workers 4
```

```bash
# work
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 DACE_GPUS=0,1
export DACE_G6=/data/sqz/dace_g6 PYTHONPATH=/data/sqz/dace_g6/deps
cd "$DACE_G6/src_cards"
DACE_FAMILY=cards ~/DACE/outputs_study/venv/bin/python -u -m experiments.generalization.run --workers 7
# 另一会话
cd "$DACE_G6/src_particles"
DACE_FAMILY=particles ~/DACE/outputs_study/venv/bin/python -u -m experiments.generalization.run --workers 8
```
