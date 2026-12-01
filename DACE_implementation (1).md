# DACE：面向未知对手鲁棒适应的对偶驱动互补策略扩展框架

**研究与实现规范 v1.0 | 2026-11-29**

英文暂定题目：DACE: Dual-Guided Complementary Policy Expansion for Robust Adaptation to Unknown Opponents

本文面向没有前序聊天上下文的 Codex 实现智能体。目标是实现完整算法与公开基准实验，而非仅提供概念演示。DACE（Dual-guided Adaptive Complementary Expansion）为暂定名称，尚未确认名称唯一性。本文的创新属于待验证研究假设，不是已经发表或证明优于基线的结果。

## 1. 研究问题与贡献

在双人零和博弈中，标准 Nash-PSRO 以近似均衡为目标，其最终混合策略通常不会主动利用非均衡对手的弱点。种群中即便有高收益响应，固定均衡权重也未必调用它；而仅修改部署权重，仍受种群能力上限约束。

研究问题：在不访问真实对手网络、策略数量、训练算法、元策略和内部状态的前提下，如何训练具备互补响应能力的种群，并仅依据有限交互历史，在抗利用性约束下快速适应未知对手？

两个核心贡献：

1. **面向收益—风险前沿的对偶驱动互补种群扩展（Dual-guided Complementary Population Expansion）**：用风险约束下的适应收益定义种群能力；利用线性规划对偶信息构造强化学习训练对手分布，结合跨任务真实边际增益调度后续扩展；保留均衡响应分支。
2. **历史条件化风险约束在线元策略适应（History-conditioned Risk-constrained Meta-strategy Adaptation）**：由 GRU 编码交互历史，使用己方策略 ID embedding 与共享 MLP 预测各 Actor 的下一局收益，在线求解风险约束混合策略，不更新基础 Actor，不恢复对手元策略。

明确不引入：世界模型、Jacobian 正则、双 Actor 门控、复杂策略编码器、对真实对手策略类别或数量的分类。ID embedding 是工程组件，不是贡献，不宣称对未训练己方 ID 零样本泛化。

## 2. 问题设定与时间尺度

设基础博弈为双人零和、有限时域的部分可观测序贯博弈。A 为研究主体，B 为对手；回报 U 为归一化的整局累计收益，B 的收益为 -U。所有 LP 使用同一收益尺度，不对单个矩阵行列单独归一化。

- 基础时间步 t：Actor 根据合法局部观测选择动作。
- Episode e：一次完整基础博弈，例如一手 Leduc poker 或一局小型 Markov game。
- Match：与同一未知对手连续进行 H 局，允许对手随局变化。
- PSRO 外层迭代 l：生成、冻结、评价并添加新 Actor。

每局开始前根据之前已经结束的局更新元策略；每局仅采样一个 Actor，并执行至结束。不要逐动作混合 Actor，不要使用当前局尚未出现的奖励或私有信息。基础 Actor 默认每局重置隐状态；上下文 GRU 跨局保留、跨 match 重置。

离线己方种群 P={A_i}_{i=1}^n，风险对手集合 Q={B_j}_{j=1}^m，目标对手集合 T={D_k}_{k=1}^K。Q 与 T 允许重叠，但逻辑上分离：Q 用于安全约束，T 用于适应收益。T 固定为训练任务集；Q 随均衡响应和风险对手扩展而增长。真实部署对手不必属于两者，也不需要任何已知的策略分解。

经验矩阵 M[i,j]=U(A_i,B_j)，目标收益矩阵 R[i,k]=U(A_i,D_k)。M 形状 [n,m]，R 形状 [n,K]。采用双精度存储；保存均值、方差、样本数、策略 checkpoint hash 和评估种子。精确枚举可用时优先枚举，否则独立采样估计。

## 3. 基础 PSRO 与安全参考值

对于固定 M，A 方 Nash LP 为：

$$\max_{x,v}v\quad\mathrm{s.t.}\quad M^Tx\ge v\mathbf1,\ x\ge0,\ \mathbf1^Tx=1.$$

B 方对 -M^T 调用同一求解器，得到 y_NE。每一均衡轮双方分别针对对方当前混合策略训练一个新 Actor：A 对 y_NE，B 对 x_NE；使用添加前的同一份矩阵快照。对手参数冻结，按局采样，不把对手 ID 提供给基础 Actor。

安全参考值 v_ref：若基准存在精确博弈价值 v_game，使用该值；一般环境采用统一 warm-start PSRO 种群在固定参考风险集合上的安全价值。对当前 Q 若参考阈值不可行，则定义 v_eff=min(v_ref,v_NE(M))，并记录 shortfall=v_ref-v_eff。训练与部署用 v_eff-epsilon；最终评价固定在共同参考值与独立评估对手上，禁止把参考值下降误报为鲁棒性提升。所有方法共享参考值和风险预算网格。

## 4. 创新一：收益—风险前沿与对偶 Oracle

### 4.1 任务定义

任务 tau=(k,epsilon)，目标对手 D_k，风险预算 epsilon>=0。记 c=R[:,k]，L=v_eff-epsilon。

$$F_\tau(P)=\max_{x\in\Delta^n} c^Tx\quad\mathrm{s.t.}\quad M^Tx\ge L\mathbf1.$$

种群潜在适应能力为固定任务分布 p_tau 下的平均前沿：

$$\mathcal A(P)=\sum_\tau p_\tau F_\tau(P).$$

默认目标对手与风险预算均匀加权。风险预算网格为 [0,0.025,0.05,0.1,0.2,0.4,0.8]（回报归一化到 [-1,1]；若原始收益尺度不同统一换算）。报告完整曲线和网格加权平均值。

对新策略 pi 的真实边际互补贡献定义为：

$$C(pi|P)=\mathcal A(P\cup\{pi\})-\mathcal A(P).$$

比较时固定 Q、T、L 和任务权重。仅扩充 A 的可行域时 C>=0（精确数值条件）。如果 Q 同时扩充、阈值变化或采样重新估计，不保证单调；必须分别记录。

互补性不是动作差异、KL 或 DPP，而是新策略扩展可实现的约束收益前沿。冗余或被凸包支配的策略可能有零贡献；一个单独不最强的策略也可能具有高贡献。

### 4.2 对偶推导

对约束 M^Tx>=L 引入 mu>=0，得到最大化原问题的拉格朗日上界：

$$\mathcal L(x,\mu)=c^Tx+\mu^T(M^Tx-L\mathbf1).$$

对偶问题：

$$\min_{\mu\ge0,\eta}\eta-L\mathbf1^T\mu\quad\mathrm{s.t.}\quad\eta\ge c_i+M_{i,:}\mu,\ \forall i.$$

最优对偶 eta=max_i(c_i+M_i mu)。对新策略 pi 的约化收益为：

$$\delta_\tau(pi)=U(pi,D_k)+\sum_j\mu_j U(pi,B_j)-\eta.$$

于是强化学习 Oracle 训练目标为：

$$\max_\pi\frac{U(pi,D_k)+\sum_j\mu_jU(pi,B_j)}{1+\sum_j\mu_j}.$$

目标对手概率 1/Z，风险对手 j 概率 mu_j/Z，其中 Z=1+sum(mu)。若 D_k 与某个 B_j checkpoint 相同，合并其概率。若 mu 全零，退化为针对目标对手的普通 BR。对偶变量在本次 BR 训练期间冻结。

精确最优响应下，max_pi delta<=0 提供固定任务的完整己方策略空间最优性证书（固定 Q,T,L，且强对偶成立）；近似 RL Oracle 找到 delta>0 仅说明当前对偶解被违反，并不保证单次加入严格提升目标值（退化、多重最优对偶等）。近似 Oracle 找不到正 delta 也不能证明不存在更优策略。不要声称全局纳什收敛或全局在线抗利用保证。

### 4.3 LP 代码契约

使用 scipy.optimize.linprog(method='highs')，float64。

```python
import numpy as np
from scipy.optimize import linprog

def frontier_lp(M, c, floor):
    n, m = M.shape
    out = linprog(-c, A_ub=-M.T, b_ub=np.full(m, -floor),
                  A_eq=np.ones((1,n)), b_eq=[1.],
                  bounds=[(0,None)]*n, method='highs')
    if not out.success:
        raise RuntimeError(out.message)
    x = out.x
    mu = np.maximum(0., -out.ineqlin.marginals)
    eta = np.max(c + M @ mu)
    primal = c @ x
    dual = eta - floor * mu.sum()
    assert np.min(M.T @ x) >= floor - 1e-7
    assert abs(x.sum()-1.) < 1e-7
    assert abs(primal-dual) < 1e-6 * max(1.,abs(primal),abs(dual))
    return x, float(primal), mu, float(eta)
```

生产实现记录原始 solver 状态、残差、对偶范数；仅对小数误差裁剪。不要对 mu 随意截断后仍称其精确对偶。epsilon=0 易产生退化对偶；若需要稳定 tie-break，在最优对偶目标值容差内二次 LP 最小化 sum(mu)，并重新检查原始对偶目标。可行性处理采用第 3 节明确的 v_eff，不能静默放宽阈值。

### 4.4 互补任务调度：不需要预知全空间最优值

不能通过比较各任务 F 的绝对大小推断能力缺口，因为对手难度不同。也不能假设已知 F_ref。实现一个基于历史约化收益和真实前沿增益的 bandit 式任务调度器。

每个任务记录次数 N_tau、最近被访问轮次、历史正约化收益 EMA d_tau、历史真实任务增益 EMA g_tau。初始化 d=g=0，N=0。前 4 次自适应 Oracle 从不同目标对手和不同预算区间分层采样，之后使用下式（未访问任务同样参与评分；不要求先遍历全部任务，因为任务数通常超过 Oracle 预算）：

$$s_\tau=0.5d_\tau+0.5g_\tau+\beta\sqrt{\log(1+t)/(1+N_\tau)}.$$

其中 d 为 max(0,delta/Z)，g 为 max(0,F_after-F_before)，EMA 系数 0.8，beta=0.1。所有量均在统一收益尺度。选择 argmax s，平局按固定随机种子。为避免某任务永久饥饿，每 5 个自适应 Oracle 强制从访问次数最少的任务中选择最长未访问任务。任务调度只是可计算的近似优先级，不等于真实全空间能力缺口；当前估计是历史信息而非精确 upper bound。

每次训练一个新 Actor 后，对全部目标对手及 Q 补齐新行，求解全部任务 F_after；更新被选任务 d,g,N，并记录全局 C 与所有任务的增益。历史 d 可能过时，随 Q 变化记录 matrix_version；新风险列加入后保留次数但将 d,g 乘 0.5。候选不做性能门控：固定预算内训练完即加入，以保证算法和消融预算清晰。C 用于调度与分析，而非额外的预实验放行机制。

### 4.5 外层训练循环

默认共享 warm-start：A、B 各 1 个随机策略，然后各进行 4 次标准 PSRO BR。固定训练目标集合 T（第 8 节）。之后 A 方 32 个新增 Actor，B 方 16 个新增 Actor：每两个 A 扩展为一组，第一步标准 A 均衡 BR；第二步对偶 Oracle；每组结束前 B 针对当前 A 的 Nash 混合训练一个风险 BR。所有方法共享 B 方扩展次数、A 方扩展次数及每次训练步数；独立种子导致实际对手集合可不同，最终必须在共同评估集合上比较。

```text
initialize P,Q,T; evaluate M,R
warm-start Nash-PSRO; save shared checkpoints and reference
for block in range(16):
    x_ne,y_ne = nash(M)
    A = RL_BR(Q,y_ne); freeze/add/evaluate new row
    update v_eff; solve all frontier tasks
    tau = scheduler.select()
    x,F,mu,eta = frontier_lp(M,R[:,k],v_eff-eps)
    A = RL_BR(merge([D_k],Q), normalize([1,*mu]))
    evaluate new row; compute delta and all frontier gains on fixed Q,T,floor
    add A; update scheduler and matrix
    x_ne,y_ne = nash(M)
    B = RL_BR(P,x_ne, player=B); freeze/add/evaluate new column
    update v_eff; log metrics and checkpoint
freeze final P,Q,M,R
```

对照实验中，Nash-PSRO 将第二个 A Oracle 替换为均衡 BR；随机任务消融保持对偶 Oracle，仅替换任务选择；无对偶消融保留任务选择，训练仅针对 D_k。不得为本方法额外增加 BR 训练次数而不计入预算。

## 5. 强化学习响应预言机

所有种群方法采用相同基础 Actor、Critic、RL 算法与环境交互预算。默认 PyTorch PPO，离散动作 categorical + legal action mask，连续动作可使用 tanh Gaussian（扩展环境才需要）。

- Actor：局部观测 MLP 128-128，输出动作 logits；若需要局内历史，使用共同 GRU 64 后接 logits；poker 优先使用合法信息状态张量。
- Critic：同样局部可用信息，MLP 128-128 输出标量。不得访问私有对手信息；基线使用同一配置。
- PPO：lr=3e-4，gamma=1（有限时域累计收益），GAE lambda=0.95，clip=0.2，entropy_coef=0.01，value_coef=0.5，max_grad_norm=0.5，rollout=2048 受训方决策步，minibatch=256，epochs=4。
- 每次 BR 默认 100000 受训方决策步（Kuhn 可 30000），最后一个 rollout 按实际步数记录；所有方法固定预算。另报总环境步、时间和 GPU 小时。
- 每次 Oracle 新建网络和优化器，随机初始化；可选 warm-start 只能作为单独实验且各方法一致。
- 对手在 episode reset 时采样，整局冻结，独立随机数；训练方 B 时使用 -A reward。chance 节点由环境采样；turn-based 的 reward/discount 处理按己方决策间隔累积；终止时 bootstrap=0。
- Actor checkpoint 保存模型参数、观测规格、动作规格、合法动作规则、seed、policy_id。加入种群后永不修改参数。

## 6. 创新二：历史条件化在线适应

### 6.1 可观测输入及网络

部署时只知道自己的种群及 M、每局公共/己方合法观测、己方动作、已实际观察的对手行为、已结算奖励。不得使用真实对手 ID、类别、参数、隐藏动作或私有牌。

每局构造历史序列 H_e，包含局内合法信息状态、己方动作、可观测对手动作及可见掩码、奖励、终止标记。对于 poker，不允许把环境完整 state 或对手未公开牌传入网络；使用己方 observation/information_state 以及公共动作。用逐步 MLP 64 + 局内 GRU 64 得到局摘要 q_e；附加上一局实际选择的己方策略 embedding（32 维）与归一化回报。跨局 GRU 128 更新 z_e。初始 z_0=0。允许用单层 GRU 直接编码带 episode boundary 的整个序列作为等价简化。

己方策略编码 e_i=Embedding(i)，32 维，ID 固定不复用。最终 P 冻结后再训练预测模型，embedding 行数为 n，不需要任意增长的输出头。

共享 MLP：[z_e;e_i] (160维) -> 128 -> 64 -> 1，ReLU，输出标量预测收益。批量输出 [batch,n]。建议使用 3 个独立预测器组成 ensemble（作为辅助不确定性估计，不是新增贡献），默认主实验用均值；保守预测可选消融采用 mean-0.5*std。主方法固定 epsilon 扫描，不另加自适应风险函数，以清楚评价权衡。

### 6.2 监督数据与反事实标签

在最终种群冻结后，另生成独立的上下文训练对手集合 B_ctx_train（不得与最终 test 重叠；可含训练 T/Q）。按 match 收集连续历史：行为策略以 0.5 概率用 Nash mixture、0.5 概率在 P 中均匀选择；每局选择仅依据训练数据采集规则，不能用目标对手标签作为输入。

针对固定无跨局记忆的训练对手 B，真实标签 u_i=U(A_i,B) 可由独立交叉评估获得（poker 可精确枚举；否则每组合至少 256 局），与历史生成随机种子独立。对手隐藏信息不可进入输入。

对于跨局状态变化的对手，在历史前缀结束后深拷贝环境外对手状态（包括更新规则所需状态）并保持前缀一致，然后对各 A_i 独立模拟下一局，估计条件期望；每策略默认 32 次 continuation，必要时增加至 128。对手状态仅在离线模拟标签生成时访问，永远不进入预测器。随机数应从正确条件分布采样，不能复制同一随机流造成伪重复。若无法克隆某类对手，则该类仅用于在线测试或采集真实选中策略的 bandit 标签，不伪造全向量监督。

默认每类训练对手 128 个 match，每 match 32 局，采样前缀长度 [0,1,2,4,8,16,24,31]；全部 Actor 标签共享前缀。训练/验证/测试按完整对手身份（包含生成种子与训练 lineage）分组，而不是按轨迹随机拆分。对于固定对手可缓存 payoff 标签；非平稳对手按前缀缓存。验证集仅用于选预测器 checkpoint，不用于种群生成或最终测试。

### 6.3 训练损失

$$L_{pred}=\frac{1}{Bn}\sum_{b,i}(\hat u_{bi}-u_{bi})^2.$$

Adam lr=3e-4，batch=64 个前缀，50 epochs，选验证 MSE 最低 checkpoint；记录 MSE、rank correlation（并列处理）、决策遗憾。基础 Actor 保持冻结。默认不增加对手分类损失、行为重建、对比学习。对所有方法使用相同的数据预算与模型结构。

### 6.4 部署求解

在第 e 局开始前，以 H_{e-1} 预测收益向量 u_hat，求解：

$$x_e=\arg\max_{x\in\Delta^n}x^T\hat u\quad\mathrm{s.t.}\quad M^Tx\ge(v_{eff}-\epsilon)\mathbf1.$$

第一局无信息时明确使用 Nash mixture（所有在线基线同样处理），结束后更新 GRU；以后每局求一次 LP，采样 Actor，整局执行。无梯度、无真实对手访问、无额外 rollout。若 LP 软件失败，回退可行的 Nash mixture 并记录错误；不能据此宣称对任意真实对手安全。

```text
z=0; history=[]
for e in range(H):
    x = x_NE if e==0 else frontier_lp(M,predict(z,ids),floor).x
    i = categorical(x)
    trajectory,reward = play_full_episode(P[i],external_opponent)
    z = context_update(z,observable_summary(trajectory),i,reward)
    log(e,x,i,reward)
```

风险约束仅直接约束固定离线风险对手的一局期望收益。若真正对手可根据历史改变行为，或其内部状态随历史而变化，静态 M 不代表所有条件收益。即使每局 LP 可行，也不推出整个 match 的全局 minimax 保证。对历史自适应系统要以独立学习型对手的实际对抗结果评价，不把静态混合的精确 exploitability 当作在线系统 exploitability。

## 7. 数学示例与实现核对

### 7.1 互补贡献示例

M=R 的三行分别为 [0.9,-0.8,-0.8]、[-0.8,0.9,-0.8]、[-0.8,-0.8,0.9]。固定最低收益 L=-0.3，目标 B1。原种群最优收益=-0.1，均衡价值=-0.233333（所以约束可行）。加入 A4=[0.85,-0.7,-0.7] 后，最优收益为 -0.03（由 LP 求得，勿使用此前讨论中的错误近似值）；加入 A5=[0.6,0.1,0.1] 后，最优收益=0.733333...。A5 虽非任何单列最强，却大幅改善风险受限组合。

### 7.2 石头剪刀布

策略顺序 [石头,布,剪刀]，M=[[0,-1,1],[1,0,-1],[-1,1,0]]。Nash=[1/3,1/3,1/3]，v=0。若目标收益向量是 [-0.1,0.75,-0.65]，L=-0.3，则最优 x=[1/3, 1/3+0.3, 1/3-0.3]，收益 0.42，最坏收益 -0.3。这里用于核对 LP，不作为主要论文实证。

必须编写单元测试：LP 原对偶一致性、矩阵方向、矩形矩阵、零和符号、epsilon 单调性、固定风险集合下加入行的非减性、重复行无增益、合法动作掩码、对手采样频率、episode 内 Actor 不切换、部署输入无对手特权字段、训练测试对手分离。测试是正常软件正确性检查，不是研究放行机制。

## 8. 公共基准与对手集合

主实验使用 OpenSpiel（https://github.com/google-deepmind/open_spiel），Kuhn Poker 与 Leduc Poker。前者用于精确博弈价值与可利用度核对，后者为主要多步不完美信息基准。补充一个公开 Markov game：OpenSpiel 的 `markov_soccer`（先核对安装版本是否支持及收益定义），如不支持则采用 OpenSpiel `oshi_zumo`（指定相同游戏参数），在配置中明确记录实际环境。仅采用确认双人零和的配置。重复 RPS 用作解释与非平稳机制示例，不以自建环境充当主要结果。无需实现任何现实对抗或物理控制场景。

统一 Gym-like adapter：reset(seed), observation(player), legal_mask(player), step(action), is_terminal(), returns(), current_player(), chance_outcomes()；对 simultaneous game 提供 joint step。保存环境版本、游戏参数及观察编码。游戏价值和精确 exploitability 使用 OpenSpiel 官方工具；可用时通过 CFR/CFR+ 高迭代近似及 NashConv 报告误差。Kuhn 价值需按玩家角色与归一化核对，不能默认零。

对手分割（默认每类至少 8 个不同实例或独立训练 seed，预算允许时增加）：

| 集合 | 用途 | 构成 |
|---|---|---|
| T | 离线目标 | 合法均匀随机、不同偏置规则、独立 RL checkpoint（弱/中/强） |
| Q | 风险约束 | warm-start 与持续 Nash BR 对手 |
| B_ctx_train | 预测训练 | T/Q 及额外独立训练对手、已知切换与记忆规则 |
| B_ctx_val | 预测验证 | 独立 seed 与规则参数 |
| B_test | 最终未知对手 | 独立 PPO/DQN/CFR 策略、未见规则族、未见参数、切换对手、历史适应对手 |
| B_audit | 风险审计 | 独立训练的针对静态或整个在线系统的 BR，测试专用 |

poker 规则策略可包括保守跟注、偏好加注、按合法私有牌强度设置阈值；仅使用各自合法信息状态。非平稳测试至少包括固定第 16 局切换及随机 hazard=0.1 的切换；新策略需来自测试池，不向受测模型告知切换时刻。历史适应对手根据可见公共动作与已结算收益进行调整，不提供额外特权。所有对手形式应通过统一 policy 接口封装，真实部署无需知道是哪一种。

## 9. 核心实验设计（直接执行完整实验）

### 9.1 方法对照

| 方法 | 种群生成 | 部署 |
|---|---|---|
| PPO self-play | 单网络常规自博弈 | 单网络 |
| Nash-PSRO | 标准 Nash BR | 固定 Nash |
| Uniform-PSRO | 均匀对手 BR | 均匀混合 |
| Nash-PSRO + BPR/回报 bandit | 标准种群 | UCB/EXP3 等策略重用；明确实现版本 |
| Nash-PSRO + Nash-BR interpolation | 标准种群 | 相同预测器，Nash 与预测最优单策略插值；系数按相同历史风险 floor 选取 |
| Nash-PSRO + online LP | 标准种群 | 与本方法完全相同的 GRU+ID+LP |
| PSD-PSRO + online LP | 已发表种群扩展方法 | 同一在线模块 |
| DACE | 完整对偶与任务调度 | GRU+ID+LP |

PSD-PSRO 应按论文/官方实现复现，不能用任意 KL 奖励冒充。若资源限制导致未复现，明确报告缺项及原因，不虚构对比。BPR 与 EXP3 不同，不可将简化 bandit 标为原始 Deep BPR+；默认报告 EXP3 策略重用，另有条件时复现 Deep BPR+。

### 9.2 四组主结果

RQ1 抗利用性：每个 checkpoint 计算静态 Nash 混合单方可利用度和双边 NashConv；另对在线完整系统进行独立 RL BR 审计，至少 3 个训练 seed，报告最强发现对手下的平均收益。对 poker 的整局混合，精确 BR 需使用 realization-equivalent policy（按信息集己方 reach posterior 加权，或显式边缘化隐藏策略索引），不能逐状态简单平均 logits。使用 OpenSpiel policy aggregator 并与枚举结果核对。近似 RL BR 提供可利用度下界而非上界。在线系统审计必须将历史 GRU 状态更新、采样与完整 match 当作被攻击的策略整体。

RQ2 收益—风险前沿与互补性：在共同固定评估目标对手和共同风险集合上计算 F_tau 与 MCC（不参与训练）。画横轴实际独立评估风险/可利用度、纵轴测试目标平均收益的曲线，同时画以 epsilon 为横轴的约束前沿。区别 oracle 潜在前沿（使用真实评估收益）与实际在线收益（仅历史）。报告新增 Actor 的 C、各目标增益分布、种群大小与前沿面积；以固定参考阈值比较，不混用不同 v_eff。可选报告 leave-one-out 贡献 C_i=A(P)-A(P\\{i})，仅在去掉后仍可行时计算。

RQ3 未知对手快速适应：match H=32 和 64；报告累计归一化回报、逐局均值曲线、前 4/8/16 局平均收益、切换后 1/4/8 局平均收益。固定对手的 adaptation regret=F_tau-U(x_e,B)，F_tau 用共同风险集合可行的 oracle LP。非平稳对手只有在能从相同前缀条件估计各策略收益时才计算对应遗憾，否则仅报告真实回报和切换恢复。不得使用未来标签决定当前部署权重。

RQ4 机制消融：同样 Actor 数和 BR 步数，比较完整算法、Nash-only expansion、uniform task + dual、scheduler + target-only BR；部署侧对比固定 Nash、无风险约束 argmax、GRU+LP、随机/无历史上下文预测器。全部种群对比使用相同在线模块训练协议。任务调度作用与对偶加权作用分开报告，不把额外训练预算当成算法优势。

### 9.3 预算与统计

默认 5 个全流程独立 seed [11,22,33,44,55]；每个 test 对手每个 seed 运行 128 matches（同样的初始随机种子列表用于各方法）。交叉评估每组合 512 局，独立最终审计至少 2048 局或精确枚举。记录总 BR 数、实际 PPO steps、评估局数、上下文训练样本数、墙钟时间。方法间采用相同训练步数与种群大小；额外标签生成成本单独报告。均值及 95% CI 按训练 seed 聚合，或按 seed/对手分层 bootstrap，不将相关 episode 当作独立样本。画真实数据，不预设本方法优胜。

## 10. 工程结构及执行接口

```text
dace/
  configs/{kuhn,leduc,markov_soccer}.yaml
  envs/openspiel_adapter.py
  policies/{actor_critic,registry,rule_policies}.py
  rl/{ppo,rollout,oracle}.py
  games/{payoff,nash_lp,frontier_lp}.py
  population/{psro,dual_oracle,scheduler,dace}.py
  adaptation/{dataset,context_encoder,value_model,online_solver}.py
  evaluation/{opponents,exploitability,frontier,adaptation,audit}.py
  baselines/{selfplay,uniform,psd,exp3,interpolation}.py
  scripts/{train_population,train_context,evaluate,run_all,plot}.py
  tests/
  outputs/<game>/<method>/<seed>/
```

必要接口：

```python
Policy.act(obs, legal_mask, rng) -> action
Oracle.train(opponent_policies, probs, player, steps, seed) -> FrozenPolicy
PayoffTable.evaluate(pi_a, pi_b, seeds) -> mean, var, count
NashSolver.solve(M) -> x, y, value
FrontierSolver.solve(M, c, floor) -> x, value, mu, eta
TaskScheduler.select(tasks) -> task
TaskScheduler.update(task, normalized_delta, task_gain, global_gain)
ContextModel.predict(history, policy_ids) -> [N]
OnlineAgent.begin_episode(history) -> policy_id, meta_strategy
OnlineAgent.end_episode(observable_trajectory, reward)
```

配置示例：

```yaml
seed: 11
game: leduc_poker
warmstart_br_rounds: 4
expansion_blocks: 16
br_steps: 100000
payoff_eval_episodes: 512
risk_grid: [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
scheduler: {ema: 0.8, beta: 0.1, forced_visit_period: 5}
context: {id_dim: 32, hidden_dim: 128, lr: 0.0003, batch: 64, epochs: 50, ensemble: 3}
match_horizon: [32, 64]
test_matches: 128
```

命令行契约（需由 Codex 实现，不代表现有命令已可用）：

```bash
python -m scripts.train_population --config configs/leduc.yaml --method dace --seed 11
python -m scripts.train_context --run outputs/leduc/dace/11
python -m scripts.evaluate --run outputs/leduc/dace/11 --suite all
python -m scripts.run_all --config configs/leduc.yaml --seeds 11 22 33 44 55
python -m scripts.plot --root outputs --game leduc
```

产物：config_resolved.yaml、environment.json、policy_registry.json、checkpoint 文件、M/R 的带版本 npz、oracle_log.jsonl、frontier.csv、match_returns.parquet、audit.csv、summary.csv、论文图（PDF/SVG/PNG）与 README。oracle_log 至少含 task_id、matrix_version、floor、x、mu、eta、w、delta、C、每任务 gain、训练步数和 seed。保存 RNG 与 scheduler 状态，支持断点续跑。使用独立随机种子流管理训练、评估、对手采样、网络初始化。禁止覆盖基线结果。

## 11. 理论表述与审稿问答

- 为什么不是普通 PSRO？标准 Nash-PSRO 的 Oracle 指向均衡响应；本文新增面向目标对手和风险约束的对偶 Oracle，优化整个任务前沿而非只优化均衡点。
- 为什么不是普通多样性？MCC 直接度量可实现收益前沿的扩展，不需要人为定义动作距离。PSD 等仍是重要对比。
- 为什么不直接对目标对手 BR？目标专精可能被其他对手克制。mu 给出风险约束压力，指导 Oracle 搜索更有价值的响应；通过 target-only 消融验证。
- 为什么不用对手真实元策略？部署预测己方策略收益，输入只含可观察历史。未知对手不必是混合种群，也不需要固定类别。
- 是否严格保证不被利用？仅在固定风险集合和准确收益下保证该约束的一局安全下界；完整博弈需独立 BR，跨局非平稳需要整体系统审计。不可夸大全局保证。
- 对偶机制是否最优？固定任务、精确 BR 与有限策略空间等条件下可借助列生成分析；任务调度与近似 RL 是工程算法，未证明全局最优。种群扩展优化潜在适应能力；有限交互实际适应由另一个模块改善，尚非端到端联合最优。
- ID embedding 会不会失效？最终己方种群固定，所有 ID 都有监督训练，不要求新己方策略零样本预测；真正未知的是外部对手。
- 贡献是否重复？相同研究问题不等于相同方法。应比较具体目标、Oracle 权重推导、任务调度和部署机制；目前相关文献初查支持问题定位，但不能宣称绝对首次。列生成和对偶优化均为已有数学工具。

## 12. 相关文献（实现者应阅读并核对）

1. Lanctot et al. A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS 2017. https://proceedings.neurips.cc/paper_files/paper/2017/file/3323fe11e9595c09af38fe67567a9394-Paper.pdf — 原始 PSRO。
2. Policy Space Response Oracles: A Survey. IJCAI 2024. https://ijcai.org/proceedings/2024/880 — MSS、Oracle、种群扩展的文献体系。
3. Policy Space Diversity for Non-Transitive Games. NeurIPS 2023. https://arxiv.org/abs/2306.16884 — 多样性与均衡质量的区别，重点种群基线。
4. Towards Unifying Behavioral and Response Diversity for Open-ended Learning in Zero-sum Games. NeurIPS 2021. https://proceedings.neurips.cc/paper_files/paper/2021/hash/07bba581a2dd8d098a3be0f683560643-Abstract.html — 行为与响应多样性。
5. A Unified Diversity Measure for Multiagent Reinforcement Learning. NeurIPS 2022. https://papers.nips.cc/paper_files/paper/2022/hash/435cce71b4007699041dfffa4f034079-Abstract-Conference.html — 面向陌生对手的多样性，需重点排查。
6. Safe and Robust Subgame Exploitation in Imperfect Information Games. ICML 2024. https://proceedings.mlr.press/v235/ge24b.html — 安全利用与适应安全，区别在种群扩展与历史条件化部署。
7. A Deep Bayesian Policy Reuse Approach Against Non-Stationary Agents. NeurIPS 2018. https://proceedings.neurips.cc/paper_files/paper/2018/hash/85422afb467e9456013a2a51d4dff702-Abstract.html — 未知非平稳对手策略重用。
8. Combining Deep Reinforcement Learning and Search with Generative Models for Game-Theoretic Opponent Modeling. IJCAI 2025. https://ijcai.org/proceedings/2025/19 — PSRO 与对手建模的直接相关研究。
9. Global Policy-Space Response Oracles for Two-Player Zero-Sum Games. ICML 2026. https://proceedings.mlr.press/v306/zhang26ho.html — 种群扩展目标的最新相关工作。
10. Self-adaptive PSRO: Towards an Automatic Population-based Game Solver. IJCAI 2024. https://ijcai.org/proceedings/2024/16 — 自适应 PSRO 命名及机制区别。
11. OpenSpiel algorithms and games documentation. https://openspiel.readthedocs.io/en/latest/algorithms.html ; https://openspiel.readthedocs.io/en/stable/games.html — 基准及精确 BR 支持。

## 13. 实现交付要求

直接实现完整训练、评估、消融与绘图流程，不设计研究 Go/No-Go、门控放行或层层预实验。正常单元测试与环境接口检查属于工程正确性要求。若资源不足，仍交付可运行完整流程、明确已运行范围和未完成项；不得用假设数据替代实验数据。超参数为本文确定的首版工程默认值，不代表经过调优。论文主张由真实实验结果决定。
