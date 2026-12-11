# Phase 1.2 · Manager 1.2 修复交接

## 冻结版本

- 分支 `phase1-2/manager-fix`，基线 `2e25f0cf0729a2affcd96977d273723b37fb4f87`（Phase 1.1 B 最终提交）。
- 工作树 `D:/Junior Year of College/大三课程/AI理论及应用/MinecraftAgent/Minecraft_Agent_phase1_2_manager`。
- BC 模型 CBC1.1 权重 `runs/bc/phase1_1_bc/conditional/bc.pt`，本轮未改动、未重训。
- Manager 版本 M1.2，本轮只修改 Manager 运行时代码，不改变 BC 权重、67 维观测 schema、33 个宏动作编号、课程动作掩码定义。
- 本轮预算：0 次新增真实游戏启动、0 次新增游戏决策、0 次 BC 训练更新、0 次新增教师示范。

| 冻结输入 | SHA-256 |
| --- | --- |
| CBC1.1 权重 | 0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6 |
| Phase 0 V2 数据包 | 5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e |
| B dispatch.json | 62228b1adc173e225797a25fd2465aa1a81f5d11fc19c8fbc50fcb40850d3700 |
| B condition_map.json | 480b8bfa576a0f9675e607df978a9d796d9f1083e7b4e820641f5c059a0f5300 |
| M1.2 routes.json | fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee |

## 两个缺陷与原始回放证据

证据从 B 的真实回放 `runs/bc/phase1_1_bc/eval/minerl/*.macros.jsonl.gz` 提取，归档在
[replay_evidence.json](../runs/bc/phase1_2_manager/replay_evidence.json)，由
`runs/bc/phase1_2_manager/collect_evidence.py` 生成。

### A · 工作台回包后反复放置循环

- `91031537` 宏 806–811：宏 810（10,712–10,760 刻）`goal:gathering` 下 BC 选 `chop`，
  此时 `table_near=true`，工作台 0→1、原木不变；宏 811 立即 `place_table`。
- `91031551` 宏 264–265：2,376–2,424 刻同样复现，宏 265 在原位
  `[-273.7, 63.0, -7.3]` 重新放台。
- 根因：Manager 的 `Memory.table_anchor` 与 SkillAgent 特征记忆
  `EpisodeMemory.table_pos` 是两套独立状态；两者只在成功放置时写入，从不在工作台
  被收回时失效。于是 `state["table_near"]` 一直为 True，`production_step` 见
  `can(place_table)` 就立即重放台，跨“采集挥砍→回包→重放→再采集”循环无法被
  单技能短循环规则识别。

### B · 竖井挖过深且无法退出

- `91031551` 宏 1047–1052：规则挖掘在 10,872–10,936 刻使 Y 从 64 降到 60（超 3 格）；
  宏 1049 转 `shaft_overshot → shelter/site → goal:shelter`，但课程掩码仍允许
  `dig_down`，宏 1049–1052 的 BC 继续选 `dig_down`。整局 528 个站点宏中 122 次下挖。
- 根因：`dig_down` 展开为多个底层挥击，只有宏结束后才检查深度；`shelter_rule` 在
  `shaft_overshot` 后清空 `memory.shaft`，而选址阶段的有效掩码没有否决 `dig_down`，
  BC 得以反复下挖。

## 修改文件与关键位置

| 文件 | 位置 | 修改 |
| --- | --- | --- |
| mc_rl/survival_manager.py | Memory 字段 | 新增 `table_recalled`、`rejected_table` |
| mc_rl/survival_manager.py | settle | 检测“非 craft_table 的工作台库存上升”并失效台位 |
| mc_rl/survival_manager.py | phase1_day_rule | 回包后走有界换位，近台采集先离开台位 |
| mc_rl/skill_agent.py | _shaft_depth | 用井口参考位置和标准位置观测计算下挖深度 |
| mc_rl/skill_agent.py | __call__ | 宏内逐底层动作检查深度并截断 dig_down |
| mc_rl/skill_agent.py | __call__ | 回包后同步清除 EpisodeMemory.table_pos |
| mc_rl/skill_agent.py | _choose_phase1 | shelter/site 有效掩码否决 dig_down/seal_above |

### 修复原理 A

1. 只有证据支持时才失效：当 `crafting_table` 库存上升且上一动作不是
   `crafting_table 宏（craft_table）`时，判定为已放置工作台被收回。
2. 失效时同时清除 `Memory.table_anchor` 与 `EpisodeMemory.table_pos`，并把当前
   决策的 `state["table_near"]/["table_offset"]` 置空，后续不再用旧台位计算
   `table_near`/`table_offset`。
3. 回包后不立即原地重放：`phase1_day_rule` 走 `start_recovery("crafting",
   "table_recall")`，复用 M1.1 的有界恢复设计（最多 2 次、每次 4 宏、240 刻冷却）。
4. 跨技能循环保护：当需要采集且 `table_near=true`（有效台位在近旁）时，先
   `table_clear` 有界换位离开台位，再采集，避免 BC 挥砍到工作台。
5. 合法挥砍不全局禁止；真正返台制具（`return_table → make_tools`）与正常放台
   （首次制作、材料满足制台）保持原逻辑不变。

### 修复原理 B

1. `dig_down` 宏内截断：SkillAgent 记录首个挖击时的井口参考位置 `_dig_origin`，
   每次底层动作返回新观测后用 `井口Y - 当前Y` 计算深度（水平漂移超过
   `shaft_radius` 时不计算，交给 Manager 边界判断）。
2. 深度达到 `depth_min` 时立即清空剩余队列；`dig_depth > depth_max` 记为
   `dig_overshot`，否则记为 `dig_target_reached`，并保留实际执行步数
   `emitted_steps`。
3. 过深后状态机：`shelter_rule` 仍保留失败井位于 `rejected_site`，在离开旧井位
   （漂移 > `shaft_radius`）前不允许当前位置当作新井口。
4. 选址阶段掩码：`shelter/site` 的有效掩码否决 `dig_down` 与 `seal_above`；
   挖掘与封顶只由 Manager 规则（`shelter/dig`、`shelter/seal`）通过 controller 发出。
5. 已满足封顶条件（`three_deep` 且 seal 合法）时优先封顶；无法恢复时有界退出，
   不虚报庇护成功。危险抢占（缺氧、受伤）继续优先于挖掘截断。

## 运行与测试

本轮未新增真实游戏交互。以下测试全部在本机执行（Python 3.12 运行时 +
torch 2.6 CPU；项目原 3.8.20 容器不参与本轮离线测试）。

```bash
PYTHONPATH=. python -B -m unittest discover -s runs/bc/phase1_1_manager/tests -p 'test_*.py' -v   # 15 passed
PYTHONPATH=. python -B -m unittest discover -s runs/bc/phase1_2_manager/tests -p 'test_*.py' -v   # 9 passed
PYTHONPATH=. python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v  # 24 passed
PYTHONPATH=. python -B scripts/phase1_2_manager.py freeze
PYTHONPATH=. python -B scripts/phase1_2_manager.py eval --env mock
PYTHONPATH=. python -B runs/bc/phase1_2_manager/collect_evidence.py
```

冻结权重 mock 联调：`91031001`，1,100 刻、138 宏、74 个 BC 实际宏、0 非法动作，
与 B 的 mock 冒烟一致；实际加载 CBC1.1 权重（`torch.load(weights_only=True)`），
67 维输入、33 维输出、条件 ID 与 dispatch 一一对应。

顶层 `tests/` 的 `test_dashboard_disambiguates_same_named_run_directories` 存在
一处与本轮无关的既有失败（Windows 路径反斜杠在渲染 HTML 中被转义为 `\\`），
本轮未触碰 `mc_rl/display.py` 与 `tests/test_infrastructure.py`，记为无关既有失败。

Phase 1.1 B 的 `runs/bc/phase1_1_bc/tests/test_candidate.py` 在 M1.2 下不再适用：
其 `manager_contract` 按 SHA 锁定 A 冻结的 `mc_rl/survival_manager.py` /
`mc_rl/skill_agent.py`，M1.2 修改后必然拒绝（报错 `A runtime input changed`）。
其等价覆盖（BC 加载、67/33、掩码合法、reset、低空气抢占、dusk→site）由 M1.2 的
`FrozenWeightTests` 与仍通过的 Phase 1.1 A 回归测试承担。

## M1.2 运行目录与锁定

- 运行目录 `runs/bc/phase1_2_manager/`：routes.json、interface.json、lock.json、
  replay_evidence.json、collect_evidence.py、tests/test_manager_m12.py。
- 入口 `scripts/phase1_2_manager.py`：`freeze` / `eval --env mock`；`--env minerl`
  按本轮预算拒绝执行。
- 复用 B 的 dispatch 与 condition_map（只读），路由为 M1.2 独立 `routes.json`
  （内容与 A 冻结路由一致，manager 参数沿用 recovery_attempts=2、
  recovery_macros=4、cooldown_ticks=240）。

| 产物 | SHA-256 |
| --- | --- |
| M1.2 interface.json | e10e07c9567c573f8421b1b2a57c3f21edf02d2d0486b6675d6faf87544d3af8 |
| M1.2 lock.json | c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843 |

## 本轮预算账

| 项目 | 预算 | 实际 |
| --- | ---: | ---: |
| 新增真实游戏启动 | 0 | 0 |
| 新增游戏决策 | 0 | 0 |
| BC 训练更新 | 0 | 0 |
| 新增教师示范 | 0 | 0 |
| mock 冒烟 | 允许 | 1 局 1,100 刻 |
| 回放只读分析 | 允许 | 2 个缺陷窗口 |

## 尚未经真实游戏验证的问题

本轮没有新增实机评测，以下仅由回放复现、单元测试与冻结权重 mock 联调覆盖，仍待
真实游戏确认：

1. 真实世界的工作台被挥砍后是否稳定触发“台位失效 + 换位离开”而非原地重放。
2. `action_repeat=8` 下单次环境动作造成的竖井超调能否被及时截断并进入退场流程。
3. 换位离开旧台位/旧井位后在真实几何下的重新放台、重新选址是否成功。
4. 旧有正常能力（采集、加工、制台、放台、制具、正常三格封顶）是否在真实世界
   保持不变。

M1.2 不宣称提高了任何真实游戏成绩。

## 后续 DAgger 交接说明

- 模型 CBC1.1：`policy(obs, condition: str) -> float[33]`，输入只含
  `pov uint8[64,64,3]`、`vec float32[67]`、`mask bool[33]`，输出 33 个 logits。
- 条件 ID 见 B 的 `condition_map.json` / `dispatch.json`（39 个条件，0–38）。
- 粗条件映射：`goal:navigation`=navigation/search+approach、
  `goal:gathering`=gathering/locate、`goal:hunting`=hunting/find、
  `goal:shelter`=shelter/site。
- 有效掩码：`mc_rl.skill_bc.route_mask(name, course_mask, routes)` 在课程掩码上只做
  局部否决（attack 门控、hunting attack 关闭、shelter/site 否决 dig_down/seal_above）。
- 挖掘与封顶为 Manager 规则（controller），选址为 BC+规则回退；DAgger 记录所需的
  前态（标准观测）、学生动作、专家动作、实际条件和有效 mask 均可由现有
  `SkillAgent.boundaries` 逐宏复现。
- 低层策略问题（接近树木、连续挥砍命中、拾取与转向偏差、偏离专家轨迹后的纠正）
  由 DAgger 解决，不再继续推给 Manager。

## 全项目统一命名规则

### BC 模型

| 名称 | 定义 |
| --- | --- |
| BC0 | 最初普通 BC |
| CBC1.0 | Phase 1 初始 Conditional BC，第 4 轮选中权重 |
| CBC1.1 | Phase 1.1 B 微调后选中权重（本轮唯一 BC） |
| CBC1.2 | 预留给未来新的纯 BC 权重更新 |

### Manager

| 名称 | 定义 |
| --- | --- |
| M1.0 | Phase 1 初始 Manager |
| M1.1 | Phase 1.1 A 修复后的 Manager |
| M1.2 | 本轮交付的 Manager |
| M1.3 | 预留给未来进一步修改 |

### 后续学习模型

| 名称 | 定义 |
| --- | --- |
| DAgger1.0 | 首次完成 DAgger 训练后选中的候选权重 |
| DAgger1.1 | 后续 DAgger 更新候选 |
| DAPG1.0 | 首次 DAPG 训练后选中的候选权重 |

DAgger/DAPG 内部迭代轮次使用独立编号（`round_01` 等），每一轮训练不代表新模型版本。

### 组合版本

| 组合名称 | 含义 |
| --- | --- |
| CBC1.0 + M1.0 | Phase 1 初始组合 |
| CBC1.0 + M1.1 | 仅更新 Manager |
| CBC1.1 + M1.1 | Phase 1.1 最终验收组合 |
| CBC1.1 + M1.2 | 本轮目标组合 |
| DAgger1.0 + M1.2 | 后续 DAgger 组合 |

修改 Manager 不递增 BC 版本，修改 BC 权重也不自动递增 Manager 版本。所有报告必须
记录模型版本、Manager 版本、权重 SHA-256、Git 提交 SHA、dispatch 与 condition
mapping 版本、routes 及运行配置散列。
