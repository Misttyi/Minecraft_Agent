# Agent 3 · Phase 1 V2 Conditional BC

分支 `agent3/phase1-skill-bc-v2` 从 `538c32b6dabef2ea7d7caf9bb61d8d667926e5a8` 开出。任务书为 GitHub blob `47a9df7c4abe04ed66fc0e65ed0be0c1a7089d81`。[任务书](https://github.com/Misttyi/Minecraft_Agent/blob/docs/agent-task-plans/docs/agent-task-plans/phase-1/agent-3.md)

## 冻结候选与复现

- 条件和运行资格分别在 [condition_map.json](../runs/bc/phase1_skill_bc_v2/condition_map.json) 和 [dispatch.json](../runs/bc/phase1_skill_bc_v2/dispatch.json)。具有训练数据且验证至少 3 行的条件取得常规资格。验证 0–2 行的条件受每局 16 个宏、每条件 4 个宏限制。在线检测器为 `None`。
- 冻结包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。训练 12,832 行、44 世界（V1 11,857 / V2 975），验证 5,454 行、28 世界（V1 5,267 / V2 187）。
- 权重 SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`，按验证选中第 4 轮。实际 10 轮、80,000 个抽样实例、630 次 Adam 更新。离线学习交互为 0 次决策、0 局。预检、训练和测试均退出 0。[训练条件及数据指纹](../runs/bc/phase1_skill_bc_v2/preflight.log) · [每轮训练](../runs/bc/phase1_skill_bc_v2/conditional/train.jsonl) · [离线指标](../runs/bc/phase1_skill_bc_v2/conditional/offline_metrics.json)
- 核心选点 995 个验证实例，按世界宏平均 top-1 为 65.39%，NLL 为 1.5247。细条件原分布 top-1 为 3,024/5,454，粗条件 1,310/2,935。关键标签：放台 32/32，进食 12/12，封顶 0/4。
- B 方案使用状态与历史选择目标。粗采集标签只从明确采木任务，或由标准背包原木增长支持的连续导航片段引入。课程掩码与派发限制分别记录，V1 迁移掩码与原标签可按冻结窗口索引追溯。主动攻击的狩猎和敌对规则独立。敌对接触缺少足够在线证据时选择撤退。

在已安装的 Linux / MineRL 容器中从 repo 根运行：

```bash
python -B scripts/phase1_skill_bc.py preflight --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase1_skill_bc_v2/tests -p 'test_*.py' -v
python -B scripts/phase1_skill_bc.py train --variant conditional
python -B scripts/phase1_skill_bc.py eval --env mock --split smoke
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split development
python -B scripts/phase1_skill_bc.py lock
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split holdout
```

Windows 本机保留所有 `conditional/epoch_NN.pt`，包含 Adam 和随机状态。运行相同训练入口会验证环境输入指纹和每轮抽样序列，自动从最近完整检查点续训。容器启动方法、日志定位、当前 SHA 和续接记录见 [phase1_progress.md](phase1_progress.md)。

## 联调与真机进度

最终候选的 9 项 Phase 1 联调测试退出 0，旧 dispatch 的 24 项 Phase 0 测试也通过。最终候选在 1,100 刻 mock 中执行了 109 个 BC 宏。[联调日志](../runs/bc/phase1_skill_bc_v2/tests.log) · [冻结协议](../runs/bc/phase1_skill_bc_v2/protocol.json) · [Mock 结果](../runs/bc/phase1_skill_bc_v2/eval/smoke/summary.json)

### 真实开发结果

3 个世界各运行 13,000 刻并存活，总计 2,135 个 BC 实际宏。只有 `91031347` 在第 4,336 刻出现原木入包，没有验证制台放台或封顶。修正无效挥砍和树荫庇护进场后，同一离线权重经新版 mock 检查并锁定。开发和留出的代码指纹分别登记，留出正在运行。[开发汇总](../runs/bc/phase1_skill_bc_v2/eval/development/summary.json) · [留出锁](../runs/bc/phase1_skill_bc_v2/lock.json)
