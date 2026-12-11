# Phase 1.1 B · Conditional BC

- B 分支 `phase1-1/conditional-bc`，工作区 `C:/Users/吕琦融/.codex/worktrees/phase1-1-conditional-bc/Minecraft_Agent`。
- 基线 A `02b471d91696e6d1cfb61db284ebd4ed187ac511`，任务书 `5697b4f` / blob `faae7a3745ebc55eec32405befcd9924c113424e`。分支当前 SHA 用 `git rev-parse HEAD` 获取。
- A 的 interface `d539a87948b118183aae14001322794abf880adb693dae30ba47674ef9728e47`、routes `fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee`、lock `68f199418dbb5e4cdc5c3f0a1f195f48e166654905862c9a9a1d5d34e50d5bc9` 以只读方式消费。复用现有条件与 ID，挖掘及封顶归 A 规则，主动站点池剔除稳态验证。
- 数据 `runs/demo/phase0_v2` SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。初始化 `runs/bc/phase1_skill_bc_v2/conditional/bc.pt` SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`。
- 容器 `minecraft-agent3-route3-runtime`，B 执行目录 `/phase11b`，`/venv/bin/python`（3.8.20）。冻结数据和历史权重从 `/phase1` 链接复用。A 实机 2 局已读。

## 离线和联调

- `e0027fd` 固定映射和抽样。BC ID 与 A 旧接口逐一相同。采集粗条件每轮 1,000 次，接近 400、拾取 350、收割 250，接近从已冻结导航窗口取并计入导航原额度。导航粗条件每轮 1,000 次，前进及前跳 500、大转向 300、其他 200。主动庇护粗条件仅有站点，挖掘与封顶细条件留离线诊断，稳态 verify 每轮 150 次。
- `38d7994` 加入可续训入口和分阶段选点。真实 batch 19 行，loss 0.92330，旧参数同输入逐元素前向相同，预检 0 更新。首轮 6,000 次抽样 / 2,761 个物理源行。庇护 374 行，余额同协议转给导航、采集和恢复。
- 正式训练退出 0。3 轮各 47 次更新，共 141 次，6.89 秒。合格候选第 1 轮主动分 0.466010，第 2 轮未通过保留线，第 3 轮合格但主动分较低，因此早停。选中权重 SHA-256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`。第 1 轮保留线为细收割 379/388，放台 32/32，装备及实际进食 26/27。历史旧值只用于诊断。粗导航 top‑1 335/1509，粗采集接近 17/134、拾取 3/155、收割 314/388，主动站点 10/27，封顶诊断 0/4。
- `f403016` 加入单实例候选评测与标准前态记录。6 项 B 专项测试退出 0。A 冻结 Manager 下 mock 1,100 刻、138 宏、74 个 BC 实际宏，无非法动作。
- `8e2fc8d` 保存评测锁与选中权重，锁 SHA-256 `b829692153dcead9935204c79a9f6ee27268424b63fd08b8663d1d30c7385675`。训练 `conditional/epoch_01.pt` 至 `epoch_03.pt` 在 worktree 和容器，含 Adam 与 RNG。用同一 train 入口可读取完整序列和最近检查点，完成或已早停时不会继续更新。
- [A 问题复现](../runs/bc/phase1_1_bc/manager_feedback.md) 记录 16 次近台挥砍后工作台回包与随后的重放台。B 只在冻结训练数据上改粗采样。

## 实机执行中

- 种子 `91031521,91031537,91031551` 已固定。旧数据、Phase 1 协议和 A 协议的保留世界均已排除。B MAX 为 3 次启动、71,400 刻、8,925 宏、3,600 秒，单实例。
- `docker exec -d` 在容器 `/phase11b` 运行。日志 `/phase11b/minerl.stdout`，退出码 `/phase11b/minerl.exit`；账本与回放 `/phase11b/runs/bc/phase1_1_bc/eval/minerl/`。每 500 刻写进度，三局完成或预算触发后自动退出。
- 当前继续操作：等候真实进程完成，复制 `eval/minerl` 与 `minerl.stdout`、`minerl.exit` 回工作区。逐局核对 BC 实际动作、加工时间、实际放台、制具、封顶证据及进食可用状态。
