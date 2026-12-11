# Phase 1 执行记录

- 工作区 `C:/Users/吕琦融/.codex/worktrees/agent3-phase1-skill-bc-v2/Minecraft_Agent`
- 分支 `agent3/phase1-skill-bc-v2`。冻结起点 `538c32b6dabef2ea7d7caf9bb61d8d667926e5a8`。当前提交用 `git rev-parse HEAD` 查看。
- 最新任务书 GitHub blob `47a9df7c4abe04ed66fc0e65ed0be0c1a7089d81`。
- 冻结数据 `runs/demo/phase0_v2`，包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。冻结基线声明 12,832 训练行 / 5,454 验证行。
- 已建立并附加独立 worktree。当前状态为实现中，训练及真机评测尚未启动。Docker Desktop 已请求启动，检查本地镜像后复用。
- 下一步：实现冻结数据消费、条件映射、分层采样和训练入口，再跑真实 batch 预检。

## 离线实现

- `48e1208` 新增 `mc_rl/skill_bc.py` 与初始路由配置。冻结数组按原清单和 `(path,row)` 连接，训练样本仅含 POV、67 维标准向量、有效动作掩码和单个条件。
- `scripts/phase1_skill_bc.py` 提供预检、固定配置训练、原分布验证和按轮恢复。当轮权重、Adam 与随机状态写入 `conditional/epoch_NN.pt`。重跑同一 train 入口自动从最近完整轮恢复。
- 已复用 `minecraft-agent3-route3-runtime` 容器，`/venv/bin/python`，NumPy 1.23.5，PyTorch 2.4.1 CPU，MineRL 0.4.4。容器内临时执行工作区位于 `/phase1`，权重和日志会回收到独立 worktree。
