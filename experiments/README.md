# 独立对照实验

从项目根目录用 `python -m experiments.<模块名> --help` 查看各自入口。主线训练、在线决策和正式报告均不导入这个目录。

- `candidates` 合并了原来的 `scripts.train_candidates` 与 `dace.offline_candidates` 中的独立候选实验。这个对照利用扑克完整博弈信息构造候选，须单独解释结果。
- `evaluate_normal`、`report_normal`、`diagnose_candidate_choice`、`diagnose_risk_pool` 用于固定候选与风险覆盖分析。
- `safe_actor_probe`、`report_safe_actor_probe`、`warmstart_reference` 用于单策略和热启动基准分析。

需要复现旧主线的冻结选项筛选流程时，使用 Git 检查点 `c23c031`。当前主线的 [在线 LP 说明](../docs/DACE_逐对手LP.md) 单独说明了两版部署方式的差异。
