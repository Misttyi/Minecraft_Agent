# Phase 1 执行记录

- 工作区 `C:/Users/吕琦融/.codex/worktrees/agent3-phase1-skill-bc-v2/Minecraft_Agent`
- 分支 `agent3/phase1-skill-bc-v2`。冻结起点 `538c32b6dabef2ea7d7caf9bb61d8d667926e5a8`。当前提交用 `git rev-parse HEAD` 查看。
- 最新任务书 GitHub blob `47a9df7c4abe04ed66fc0e65ed0be0c1a7089d81`。
- 冻结数据 `runs/demo/phase0_v2`，包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。冻结基线声明 12,832 训练行 / 5,454 验证行。
- 已建立并附加独立 worktree。工作区已启动 Phase 1。Docker Desktop 已启动。

## 离线实现

- `48e1208` 新增 `mc_rl/skill_bc.py` 与初始路由配置。冻结数组按原清单和 `(path,row)` 连接，训练样本仅含 POV、67 维标准向量、有效动作掩码和单个条件。
- `scripts/phase1_skill_bc.py` 提供预检、固定配置训练、原分布验证和按轮恢复。当轮权重、Adam 与随机状态写入 `conditional/epoch_NN.pt`。重跑同一 train 入口自动从最近完整轮恢复。
- 已复用 `minecraft-agent3-route3-runtime` 容器，`/venv/bin/python`，NumPy 1.23.5，PyTorch 2.4.1 CPU，MineRL 0.4.4。容器内临时执行工作区位于 `/phase1`，权重和日志会回收到独立 worktree。

## 正式训练已结束

- `7b7b0b6` 固化跨技能木材条件。只接受明确 wood 源任务或连续导航后由标准背包证实的原木增长。
- `6150db6` 冻结离线产物。预检退出 0，12,832 / 5,454 行，抽样 8,000 行，预检 loss 2.909235，首轮粗条件采样数 gathering 965、hunting 122、navigation 1,011、shelter 299。
- 训练退出 0，10 轮，每轮 63 次更新，总计 630，训练与验证累计 23.13 秒。训练交互 0 决策 / 0 局。选中第 4 轮，核心 995 个验证实例，按世界宏平均准确率 65.39%，核心 NLL 1.524737。
- `bc.pt` SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`。十个 epoch 检查点及 Adam / RNG 状态同时在 worktree 的 `runs/bc/phase1_skill_bc_v2/conditional/` 及容器 `/phase1/runs/bc/phase1_skill_bc_v2/conditional/`，训练进程已退出。Git 保存选中权重、完整每轮抽样序列与统计、选点记录。
- `0bbe9bc`、`ae9c87e` 接入 B 方案和派发。下一步执行无 detector 的 mock/边界测试及开发和留出局。
