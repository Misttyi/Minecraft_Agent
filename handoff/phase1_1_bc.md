# Phase 1.1 B · Conditional BC

- B 分支 `phase1-1/conditional-bc`，工作区 `C:/Users/吕琦融/.codex/worktrees/phase1-1-conditional-bc/Minecraft_Agent`。
- 基线 A `02b471d91696e6d1cfb61db284ebd4ed187ac511`，任务书 `5697b4f` / blob `faae7a3745ebc55eec32405befcd9924c113424e`。分支当前 SHA 用 `git rev-parse HEAD` 获取。
- A 的 interface `d539a87948b118183aae14001322794abf880adb693dae30ba47674ef9728e47`、routes `fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee`、lock `68f199418dbb5e4cdc5c3f0a1f195f48e166654905862c9a9a1d5d34e50d5bc9` 以只读方式消费。复用现有条件与 ID，挖掘及封顶归 A 规则，主动站点池剔除稳态验证。
- 数据 `runs/demo/phase0_v2` SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。初始化 `runs/bc/phase1_skill_bc_v2/conditional/bc.pt` SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`。
- 容器 `minecraft-agent3-route3-runtime`，B 执行目录 `/phase11b`，`/venv/bin/python`（3.8.20）。冻结数据和历史权重从 `/phase1` 链接复用。A 实机 2 局已读，B 训练与实机尚未启动。
