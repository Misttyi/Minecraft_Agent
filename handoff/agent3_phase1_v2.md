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

最终候选的 10 项 Phase 1 联调测试退出 0，旧 dispatch 的 24 项 Phase 0 测试也通过。最终候选在 1,100 刻 mock 中执行了 109 个 BC 宏。[联调日志](../runs/bc/phase1_skill_bc_v2/tests.log) · [冻结协议](../runs/bc/phase1_skill_bc_v2/protocol.json) · [Mock 结果](../runs/bc/phase1_skill_bc_v2/eval/smoke/summary.json)

### 真实开发结果

3 个世界各运行 13,000 刻并存活，总计 2,135 个 BC 实际宏。只有 `91031347` 在第 4,336 刻出现原木入包，没有验证制台放台或封顶。修正无效挥砍和树荫庇护进场后，同一离线权重经新版 mock 检查并锁定。开发和留出的代码指纹分别登记。[开发汇总](../runs/bc/phase1_skill_bc_v2/eval/development/summary.json) · [留出锁](../runs/bc/phase1_skill_bc_v2/lock.json)

### 冻结留出结论

**组合候选达到任务书的最低实机门槛。** 两个独立留出世界覆盖原木入包与实际封顶庇护两类核心链，并有逐宏的 BC 推进记录。其中采木由 BC 出手，入坑和放置封顶由规则控制，BC 负责封顶后的稳态验证和守夜。两次完整留出均以 20 点生命达到 23,800 刻。

| 留出世界 | 首木 | BC 实际宏 | 游戏结果 |
| --- | ---: | ---: | --- |
| 91031383 | 后态缺失 | 来源缺失 | 9,136 刻因 Python 3.8 装备结算异常中止，保留 614 个宏的 9,136 条底层动作 |
| 91031397 | 3,048 刻 | 1,506 | BC 于 2,544、2,552 刻换位，3,000 刻下发挥砍，3,048 刻确认原木入包。全天存活 |
| 91031409 | 4,398 刻 | 540 | 规则下挖至 3 格，11,038 刻实际发出泥土放置，11,046 刻确认泥土 5→4 且保持遮蔽。BC 在 11,046 刻选择稳态验证，11,054 刻进入守夜。全天存活 |

[留出汇总](../runs/bc/phase1_skill_bc_v2/eval/holdout/summary.json) · [采木世界证据](../runs/bc/phase1_skill_bc_v2/eval/holdout/seed_91031397.json) · [封顶世界证据](../runs/bc/phase1_skill_bc_v2/eval/holdout/seed_91031409.json)

以下分母是两个具有完整后态的世界中连续分派到同一技能的区间。所有 BC 调用均完成选动作并至少发送一个游戏动作。生存使用整局完成证据，夜间各区间的未知项仍保留。

| 技能 | 分派机会 / 世界 | BC 调用 / 实际宏 | 规则宏 | 观测到的结果 | 未确认区间 |
| --- | ---: | ---: | ---: | --- | ---: |
| 导航 | 28 / 2 | 396 / 396 | 57 | 23 次区间有位移 | 5 |
| 采集 | 32 / 2 | 551 / 551 | 102 | 4 次采集区间原木入包。另有 1 次在恢复路由原木入包 | 4 |
| 合成 | 0 / 0 | 0 / 0 | 0 | 完整留出中无分派 | 0 |
| 恢复 | 35 / 2 | 123 / 123 | 283 | 29 次区间有位移 | 0 |
| 庇护 | 17 / 2 | 888 / 888 | 186 | 1 次实际放置封顶并稳定过夜 | 1 |
| 食物 | 0 / 0 | 0 / 0 | 0 | 完整留出最低饱食均为 20 | 0 |
| 生存 | 19 / 2 | 79 / 79 | 1,915 | 2 个世界达到全天终点 | 18 |
| 狩猎 | 0 / 0 | 0 / 0 | 0 | 两局均无低饱食引发的狩猎窗口 | 0 |
| 战斗 | 1 / 1 | 9 / 9 | 1 | 进入撤退，击中和脱战保留未知 | 1 |

- 采木到工作台和制具仍有缺口。两个完整留出最多分别持有 2、3 根原木，Manager 的 3 根储备挡住木板加工分派。中止局回放可复核 8,896 刻开始加工、8,920 刻制台、最后一次放台指令在 9,064 刻、9,080–9,112 刻附近制具、9,120 刻装备木镐。该局缺完整观测与动作来源，单独保留指令证据。
- 两个完整留出均未形成煤炭、火把、熔炉或烹饪链。火把、放置、装备、熔炉及烹饪具备材料和合法动作条件下的路由，煤炭材料获取仍缺经过验证的专门目标。真实进食按肉减少且饱食增加计数。狩猎命中与离水需要额外状态证据。
- 低层定位重点：采集有 27 次有界回退边界。庇护站点粗条件在 `91031397` 的 864 个 BC 边界选择 `sneak`，该世界未封顶。下一次有条件改动时先用现有回放复验木材加工门槛，并核对庇护站点样本与等待样本的混合。给未来训练适配保留宏边界条件、课程及有效 mask、结果、BC／规则来源和对应 POV。
- 首个留出错误退出 1。等价改写 Python 前缀切片并补测后，续跑入口退出 0。原锁 `3e247a84c8f7450e42296d657ef6427de70a9b270da703b8b98e694a3b57b8d6`，兼容修复后锁 `a712f2a98eaf1b43f6802252268d86750317a84ada1271880b0642a4224fe22c`。原局留在预算账，续跑使用另两个预登记 seed。[原失败日志](../runs/bc/phase1_skill_bc_v2/holdout_python38.stdout) · [兼容修复锁](../runs/bc/phase1_skill_bc_v2/lock.json)
- 真实冻结评测共启动 6 局，95,736 次 repeat=1 调用和游戏刻，回放复核 7,892 个宏。可按完整边界归因的 BC 实际宏为 4,181 个。开发及留出账记录合计约 1,647 秒本地运行时间。此账单列评测，离线训练游戏账为 0 局、0 决策。
