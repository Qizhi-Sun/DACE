# DACE 实验

DACE 在两处求解同一个逐对手约束的线性规划（LP）。**离线用最优对偶变量决定新策略练谁，在线用历史预测收益求出全种群的出场分布。** 首手使用热启动后冻结的 Nash 混合 $p_0$，以后每手重新优化，抽取一名 Actor 执行整手。先看 [训练流程、在线决策与复核](docs/DACE_逐对手LP.md)。

## 采样反制实验

[研究方案](docs/DACE_采样反制与离线风险覆盖提升计划.md)保留目标 LP 的对偶训练和在线全种群 LP。新配置单独存放结果，原始配置可继续作为基线。两组对照依赖本机 `outputs_online_lp_warm100_expand102/leduc/dace` 中种子 11 和 22 的历史检查点。

~~~powershell
$py = '.\.venv-dace\Scripts\python.exe'
& $py -u -m experiments.relative
& $py -u -m experiments.coverage
~~~

- [奖励对照](experiments/relative.py)在每种子六轮扩张中按目标编号分层抽取 17 个历史任务。每个任务两次训练共享初始种子、旧混合与步数。结果在 `outputs_sampling_relative/paired_summary.csv`，只计已经完成两次训练的配对。越线指确认样本的下界超过 0.025，检出越多说明反制能力越强。
- [固定种群对照](experiments/coverage.py)使用最终 203 个己方 Actor 和最初 101 列风险库。对每组重新训练 34 个反制，每个种子另训练 12 个独立攻击策略，四组共用同一批攻击者。种子结束后查看 `outputs_sampling_coverage/<种子>/summary.csv`。增益按 17 个训练目标重新采样，风险取独立攻击库对整个可行域的最大退化，越低越好。该指标不代表对所有对手的保证。

|组名|反制对象|入库规则|
|---|---|---|
|original|末轮对应 Actor、重解后的目标混合|全部加入|
|repeat|目标混合、重解后的目标混合|原任务确认超限|
|screen|同 repeat|原任务或覆盖 LP 选出的混合确认超限|
|coverage|目标混合、动态追查和额外覆盖搜索|同 screen|

四组都用条件奖励。original 仅复现原有挑战顺序与入库规则。四组每次都计算同样的采样列和独立检验，未启用的判据仅记录。repeat 与 original 同时改变了挑战对象和入库规则。比较 screen 与 repeat 可以单独检验覆盖 LP 的入库贡献。比较 coverage 与 screen 可以检验重新分配挑战预算的贡献。

每列每个策略对默认 16,384 局，每次确认 65,536 组新对局。筛查只用旧约束。每次确认的两个区间联合覆盖水平为 95%，不对全部训练调用同时保证。冻结后的独立评估另对同一种子的四组、攻击者和 Actor 做联合校正。中断后用相同参数重跑，已经完成的单次训练保存在 JSON 中。变更参数时指定新的 `--output`。

### 双方联合训练与部署

~~~powershell
& $py -u -m scripts.run_all --config configs/leduc_sampling.yaml --seeds 11
~~~

[新版配置](configs/leduc_sampling.yaml)按每轮 17 个目标分配 17 次首次挑战、9 次重解追查和 8 次覆盖搜索。非末块最多追加两次挑战，剩余预算在轮末补用。即使候选未入库也写检查点并计费。只有独立复测确认超限、采样列也能排除该混合时才加入风险库。未决样本保留在日志中。最终列数以实际入库为准。

联合训练的 `coverage.csv` 面向独立留出对手，逐手精确复核关闭。整场学习型反制另看 `audit.csv`。两组诊断中的固定策略不参与新配置联合训练。下文为原版入口。

## 原版 Leduc 入口

从项目根目录在 PowerShell 执行。第一条是 CPU 小预算验证。第二条只训练正式种群，第三条可接着训练历史模型并完成评估和出图。训练和续跑使用相同命令。

~~~powershell
$py = '.\.venv-dace\Scripts\python.exe'
& $py -m scripts.run_all --config configs/leduc_dace_smoke.yaml
& $py -m scripts.train_population --config configs/leduc_dace.yaml --method dace --seed 11
& $py -m scripts.run_all --config configs/leduc_dace.yaml
~~~

[正式配置](configs/leduc_dace.yaml) 使用 3 个种子、17 个目标、100 轮双方热启动和 102 个扩张块（17 个目标各训练六轮），每块增加 1 个我方策略和 2 个风险对手。热启动结束时双方各有 101 个策略，扩张后风险矩阵为 203 行、305 列。逐对手退化门槛取 0.025，正式结果保存到 `outputs_online_lp_warm100_expand102/`，旧的 50 轮实验保留在 `outputs_online_lp_warm50/`，旧的 4 轮实验保留在 `outputs_online_lp/`，小预算验证写入 `outputs_online_lp_smoke/`。冻结选项版保留在 Git 检查点 `c23c031`。动态乘子对照的历史代码保存在 Git 快照 `76d419e`，旧输出不能续接到新算法。下文为同一训练引擎的多方法基准接口，预算、扩张顺序和部署方式与上述配置分别设置。

## 代码导航

| 关注点 | 入口 |
|---|---|
| 一次实验如何串起来 | [pipeline.py](dace/pipeline.py) 的 `run_experiment` 依次组织种群、预测器与评估，命令行入口在 [scripts](scripts/) |
| 逐对手底线、最优权重和乘子 | [lp.py](dace/lp.py) 的 `relative_floor` 和 `solve_frontier`，训练与部署共用 |
| 训练时给谁增加权重 | [population.py](dace/population.py) 的 `expand_a`、`_oracle_mixture` 和 `challenge` |
| 历史如何变成收益预测 | [context.py](dace/context.py) 的样本采集、GRU 及监督训练 |
| 每手如何选择策略 | [deployment.py](dace/deployment.py) 的 `load_online_agent`、`begin_episode` 和 `end_episode`。标准评测、受控对战与交叉对战共用 `agent_factory` |
| 检查点、对局记录与完整博弈复核 | [checkpoints.py](dace/checkpoints.py)、[evaluation.py](dace/evaluation.py)、[poker.py](dace/poker.py) |
| 其他独立对照 | [experiments](experiments/README.md)，单独运行，不参与主线训练和决策 |

## 多方法基准的安装与运行

项目使用 Conda 环境 `rl`。当前 Windows 验证环境使用 Python 3.11、PyTorch 2.9.1+cu128 和 OpenSpiel 2.0.2。已有 CUDA 版 PyTorch 的环境只需补齐缺少的依赖。

```bash
conda run -n rl python -m pip install -r requirements.txt
conda run -n rl python -m pytest -q
conda run --no-capture-output -n rl python -m scripts.run_all --config configs/kuhn_smoke.yaml
```

小预算配置会执行七种种群方法和对应的全部部署方式、审计与绘图，写入 `outputs_smoke/kuhn`。其中每场只有四局。下列命令执行正式预算，按基准、种子和方法在单卡上顺序运行。

```bash
conda run --no-capture-output -n rl python -m scripts.run_all \
  --config configs/leduc.yaml configs/kuhn.yaml configs/markov_soccer.yaml
```

逐阶段复现实验使用以下入口。所有命令从项目根目录执行。

```bash
conda run -n rl python -m scripts.train_population --config configs/leduc.yaml --method dace --seed 11
conda run -n rl python -m scripts.train_context --run outputs/leduc/dace/11
conda run -n rl python -m scripts.evaluate --run outputs/leduc/dace/11 --suite all
conda run -n rl python -m scripts.plot --root outputs --game leduc
```

`run_all` 接受 `--methods dace nash` 和 `--seeds 11 22` 等子集。`evaluate --suite` 支持 `frontier`、`adaptation`、`audit` 和 `all`。恢复任务时重跑相同命令。种群按单次扩展原子提交，恢复时校验策略哈希和配置。上下文训练需要最终种群。对局评估按部署方式、风险预算和时域恢复，已发布的单个 Parquet 文件包含完整的逐局记录。变更预算时请为新配置设置单独的 `output_root`。

## 方法与计算口径

| 种群方法参数 | 默认部署与用途 |
|---|---|
| `dace` | 对偶 Oracle 与任务调度。比较 GRU＋LP、固定 Nash、无约束 argmax、零上下文和随机上下文 |
| `nash` | Nash-PSRO。比较固定 Nash、EXP3、受同一风险阈值约束的 Nash-BR 插值和 GRU＋LP |
| `uniform` | Uniform-PSRO，固定均匀部署 |
| `psd` | PSD-PSRO，部署 GRU＋LP |
| `random_task` / `target_only` | 分别消融任务调度和对偶加权，部署 GRU＋LP |
| `selfplay` | 单网络双座自博弈，按总受训方决策步对齐预算 |

- A 固定为玩家 0，回报为 OpenSpiel 整局效用除以该游戏最大绝对收益。Kuhn 的因子为 2，Leduc 为 13。两种扑克的参考值由序列形式 LP 求得，分别约为 −0.02777778 和 −0.00658511。Markov Soccer 使用官方默认球场和 40 步时域，参考值取共享热启动种群的安全价值。环境缺少该游戏时使用 Oshi-Zumo，参数见运行目录的 `environment.json`。
- PPO 和收益预测器在 CUDA 上优化，OpenSpiel 在 CPU 推进多个对局，当前学习策略批量做 GPU 推理。冻结策略和精确收益表在 CPU 求值。每个种子共享四轮热启动，多方法网格基准随后进行 16 个扩展块，共 37 个 A 策略和 21 个 B 策略。每次响应计 100,000 个受训方决策步，Kuhn 为 30,000 步。
- 正式风险预算取规范中的七点网格。新增 A 行时，固定风险集合、阈值与原有收益估计，得到真实边际增益。最终各方法共享评价目标、约束风险对手和第三组独立风险对手。不可行任务保留缺口和覆盖率。只有全部任务可行才报告完整网格平均。
- PSD 基线按论文的序列形式策略凸包采样，用己方到达概率计算混合策略在信息集的条件分布，同时使用轨迹奖励与直接 KL 梯度。工程默认包含纯策略顶点、16 个 Dirichlet 混合样本及权重 0.1；共享基础 PPO 网络和步数。[PSD-PSRO 原文，式 14–17、附录 C 和表 6](https://arxiv.org/html/2306.16884)
- 所有基础 Actor 每局固定。上下文输入仅含己方信息、动作、已见对手动作、已结算回报和边界标记。Poker 使用公共下注动作，同时行动游戏隐藏对方同时提交的动作。固定对手的反事实收益可精确枚举；有状态对手从相同前缀克隆，独立抽样。扑克可缓存给定双方策略时的精确终局收益分布，从中抽取同分布的单局回报，记录抽样次数。三个预测器按各自验证 MSE 选 checkpoint。
- 对手库分别按训练、验证、测试和风险审计用途生成。固定测试对手包括独立 PPO、DQN、未见规则，扑克另有 OpenSpiel outcome-sampling MCCFR 的平均策略。固定切换发生在第 17 局开局；随机切换每局以 0.1 概率首次切换；历史适应对手在自己上一局输掉后改变策略。生成种子、谱系和实际评估种子可追溯。
- Poker 每个检查点使用 OpenSpiel 实现等价聚合和精确最佳响应，并将聚合收益与按整局抽样 Actor 的枚举期望核对。同时行动基准独立训练双方 PPO 响应，报告带采样误差的估计值。在线审计对完整 match 训练响应策略，三个训练种子独立；在独立样本上选择最强响应后，用另一组对局报告其实际收益。这里的离线风险约束适用于给定矩阵的一局期望。[OpenSpiel policy aggregator](https://github.com/google-deepmind/open_spiel/blob/master/open_spiel/python/algorithms/policy_aggregator.py)

## 直接对战

这一组只比较完整 DACE 对标准 Nash-PSRO 和单模型 PPO 自博弈的收益。DACE 在每场首局用热启动纳什，之后根据实际对阵该对手时看到的历史更新自己的混合。标准 Nash-PSRO 双方每轮同时针对更新前的混合训练一个响应，最后冻结各自的纳什概率。自博弈在两个座位复用一套冻结网络。

Leduc 的先后手分别评估。DACE 的后手版本用镜像座位独立训练，标准 Nash-PSRO 使用其相应座位的最终混合，自博弈使用同一共享网络和相应座位输入。每个参赛配置的 PPO 决策步预算相同。DACE 两个座位模型各使用一份训练预算，评估时每个座位只使用对应模型。

```bash
conda run --no-capture-output -n rl python -m scripts.train_population --config configs/leduc.yaml --method dace --seed 11
conda run --no-capture-output -n rl python -m scripts.train_context --run outputs/leduc/dace/11
conda run --no-capture-output -n rl python -m scripts.train_population --config configs/leduc_second.yaml --method dace --seed 11
conda run --no-capture-output -n rl python -m scripts.train_context --run outputs/leduc_second/dace/11
conda run --no-capture-output -n rl python -m scripts.train_population --config configs/leduc.yaml --method nash_standard --seed 11
conda run --no-capture-output -n rl python -m scripts.train_population --config configs/leduc.yaml --method selfplay --seed 11
conda run --no-capture-output -n rl python -m scripts.evaluate_crossplay --config configs/leduc.yaml --seed 11
```

`outputs/leduc/crossplay/11/` 中的报告给出单局归一化净收益、同一训练种子内的对局抽样区间和场胜平负，并保存逐局数据与图表。

## 受控对手补充测试

Kuhn 和 Leduc 可用已训练的模型运行独立对手测试。对手包括完整博弈树求出的纳什策略，以及偏加注、偏跟注、偏弃牌和均匀随机四种固定打法。A、B 由独立校准选定。校准在同一安全预算下，用两种针对性应对交叉打分，要求两边用错打法的损失均至少为 0.03 归一化分。

测试从第 17 局开始分别切换 A→B 和 B→A，并设始终 A、始终 B 对照。配对对局使用相同的初始化和发牌种子。报告给出切换当局、第 17–20 局和第 21–24 局相对固定目标对手的差值。输出保存在各运行的 `controlled/`，含独立 Markdown 报告、PNG、CSV 和逐局 Parquet。重复同一命令可复用已完成的评估分片。

```bash
conda run --no-capture-output -n rl python -m scripts.evaluate_controlled \
  --run outputs/leduc/dace/11 --device cpu
```

默认沿用正式场长与每个对手的场数，并在首个正风险预算下比较 GRU＋LP、无历史 LP 和固定 Nash。可以用 `--horizon 32`、`--matches`、`--epsilon` 生成单独的评估预算结果。该补充测试目前由有精确纳什对手可校验的两个扑克基准覆盖。

## 自动生成实验报告

三基准的全部配置完成后，`run_all` 自动写入 `outputs/DACE_实验报告.md`。报告嵌入 PNG，并提供对应的 PDF 和完整统计 CSV。报告按训练种子聚合，对照同种群的历史消融和同部署的种群消融。单基准运行的报告放在该基准目录，指定种子或方法子集时生成独立的子集报告。

如需从已有数据重新生成，或给已启动的队列挂上报告生成任务，可以使用以下命令。`--wait` 会等待全部指定实验，去掉它则在结果缺失时立即退出。

```bash
conda run --no-capture-output -n rl python -m scripts.report --wait \
  --config configs/leduc.yaml configs/kuhn.yaml configs/markov_soccer.yaml
```

## 风险种群扩张规模实验

在仓库根目录用同一 Python 环境运行，意外中断后重复同一命令即可继续。可加 `--prepare` 只核对来源并重建独立评估样本。

```powershell
.\.venv-dace\Scripts\python.exe -u -m experiments.scale
```

本实验单独使用种子 11 和 22。每个种子固定 `outputs_online_lp_warm100_expand102` 中的 203 个己方策略、热启动基准、17 个目标及收益表，从热启动的 101 个风险对手出发。只增加风险约束，不训练己方策略或历史预测器。使用采样对局和有限矩阵线性规划（LP），不调用完整博弈精确解。

| 组别 | 每轮 34 次反制训练的分配 | 加入风险库的条件 |
|---|---|---|
| 原始顺序 | 依次攻击目标对应的单个策略，再攻击该目标当前的 LP 解 | 全部加入 |
| 动态覆盖 | 17 次目标 LP、9 次重复反制或回访、8 次边界或混合目标探索 | 独立确认超限，且新收益列能排除相应解 |

每次反制训练 10 万步，每列每个己方策略采样 16,384 手，确认使用独立的 65,536 手。两组沿用 `outputs_sampling_coverage` 的前 34 次结果，随后每轮使用相同的目标乱序和配对训练种子。预算为累计 0、34、68、102、204、408 次。两组的训练次数相等，实际入库数可以不同。组间差异同时包含调度和入库规则的影响。

每个种子先复用 12 个独立审核对手。自 68 次起，每个检查点分别对两组冻结后的 4 个目标解训练新对手，轮换目标。最终每个种子有 44 个审核对手。新对手加入后对所有历史阶段统一复评，审核结果不参与扩张、筛选或提前停止。

在 `outputs_risk_scale/` 查看结果。

- `summary.csv` 中的 `estimate` 是在当前全部审核对手和矩阵允许的所有混合策略中，相对基准的最大估计退化。固定审核对手和样本后，增加约束只会缩小可行域，所以重点看下降速度与剩余超限量。跨检查点比较请使用同一份最新表。另列 `fixed` 始终使用最初的 12 个审核对手。
- `lower` 和 `upper` 用配对样本的经验 Bernstein 界控制两个种子和全部预定审核对手、己方策略的联合误差。下界高于 0.025 可确认超限，上界不超过门槛只说明这批审核对手通过。该区间不覆盖所有未知对手。`gain` 是对 17 个目标分别求 LP 解后独立采样的平均收益增量，不代表线上历史适应收益。
- `cuts.csv` 逐次记录新列排除的当前目标解数量及超限幅度。每次按加入前的 17 个目标解计算，各目标独立计数，超额取正部再对全部目标平均，未入库记零。`scale_*.png` 和同名 PDF 的后两幅图按相邻检查点之间的训练次数取平均。

## 结果文件

| 位置 | 内容 |
|---|---|
| 每次运行的 `environment.json`、`config_resolved.yaml` | 实际游戏参数、收益尺度、软件版本、设备与训练预算 |
| `checkpoints/`、`matrices/`、`policy_registry.json` | 每阶段的策略身份、冻结策略哈希、M/R、收益方差、样本数、种子与调度器状态。精确枚举的计数单位是终局历史 |
| `oracle_log.jsonl`、`training_frontier.csv` | 实际响应训练成本、对偶变量、训练对手权重、约化收益、逐任务增益及全局边际贡献 |
| `context.pt`、`context_metrics.json` | 最终种群对应的预测器、验证误差、排序相关、预测决策遗憾及标签生成成本 |
| `frontier.csv`、`static.csv` | 独立对手集上的逐任务潜在前沿、可行覆盖、边际贡献与静态可利用度 |
| `match_returns.parquet`、`summary.csv` | 每个 match 的选用 Actor、混合权重、真实收益、独立风险、切换时间及分窗口统计 |
| `audit.csv`、`audit_checkpoints/` | 在线响应训练步数、选择集得分和所选响应的独立报告集收益 |
| `outputs/<game>/figures/` | CSV 汇总及 PDF、SVG、PNG 图。先在训练种子内聚合，再对种子均值计算双侧 95% t 区间；仅一个种子时区间留空 |

公共基准依赖 [OpenSpiel](https://github.com/google-deepmind/open_spiel)。完整运行的成本包括种群训练、反事实标签、对局评估及独立训练的审计响应；各阶段使用独立种子流。小预算结果用于软件验证，正式比较以五个独立训练种子的真实输出为准。
