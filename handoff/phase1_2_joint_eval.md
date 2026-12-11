# Phase 1.2 · CBC1.1 + M1.2 联合验收

## 冻结版本

- 分支 `phase1-2/joint-eval`，基线 `aa73eabfb927416712356f8be0e42630f6b9de4d`（Phase 1.2 Manager 交付）。
- 组合：CBC1.1 + M1.2。
- 权重 `runs/bc/phase1_1_bc/conditional/bc.pt`，SHA-256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`，本轮未改动。
- M1.2 冻结产物（`runs/bc/phase1_2_manager/` 与 `mc_rl/survival_manager.py`、`mc_rl/skill_agent.py`）未修改；本轮只新增评测入口与输出。
- 本轮新增文件：`scripts/phase1_2_joint_eval.py`（联合评测入口）、`scripts/phase1_2_acceptance.py`（专项验收分析）、`runs/bc/phase1_2_joint_eval/`（输出）。

## 运行环境验收（正式 Python 3.8.20）

在本地 Docker Desktop 容器 `minecraft-agent3-route3-runtime`（MineRL 0.4.4 课程运行时）执行，未使用任何远程服务器。

| 项 | 结果 |
| --- | --- |
| Python | 3.8.20 |
| MineRL | 0.4.4+local.1 |
| Java | OpenJDK 1.8.0_512 |
| torch / numpy | 2.4.1+cpu / 1.23.5 |
| CBC1.1 权重散列 | 匹配（0f19ffd6…） |
| 67 维观测 / 33 宏动作 | 通过（vector_size=67，NUM_MACROS=33） |
| condition mapping / dispatch | 39 条件，ID 与 checkpoint 一致 |
| 有效动作掩码 | 课程掩码 + 局部否决，无空掩码 |
| action_repeat=1/8 | 两条路径由回归覆盖 |
| 危险抢占 / 跨局 reset | 回归覆盖 |
| 回归测试 | phase1_1_manager 15、phase1_2_manager 9、phase0_manager_v2 24，全部通过 |
| mock 冒烟 | 1,100 刻、138 宏、74 BC 宏、0 非法动作 |

`evaluation_config.json` 与 `environment_check.json` 记录完整环境与配置。

## 真实游戏评测结果

每局目标 23,800 刻且存活，`action_repeat=1`。

| 种子 | 结果 | ticks | life | 首木 | 技能链 | 封顶 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 91031537 | 完成一天，存活 | 23,800 | 20 | 8,536 | 制台放台，无工具 | 否 |
| 91031551 | 完成一天，存活 | 23,800 | 20 | 1,920 | 完整木剑链 | 是（shaft_sealed） |
| 91031611 | 夜间死亡 | 17,697 | 0 | 448 | 完整木剑链 | 否 |

综合 `summary.json`：3/3 世界取得原木，2/3 完整制作链，1/3 封顶，2/3 完成一天，2/3 有恢复证据。预算：3 次启动、65,297 刻、6,460 宏、约 1,070 秒墙钟，训练 0。

## 专项验收：工作台回包循环

指标对比 Phase 1.1 B 真实回放（6 次回包）与本轮（1 次回包）：

- `91031537` 与 `91031551` 的工作台回包事件均为 0（B 分别有 4、2 次）。
- `91031611` 出现 1 次回包（tick 968），`immediate_replaces_after_recall=0`：回包后 Manager 走 `production_cooldown → turn_right_big` 有界换位，没有在原位立即重放台；随后 `table_near` 已变为 False，旧台位记忆正确失效。
- 正常制作、放置、返台制具保持：91031551 完整制剑，91031611 放台 8 次、制具 1 次。

结论：工作台回包循环真实修复。残余 1 次回包属于 BC 在 `goal:navigation` 下误选 `place_table` 的低层策略偏差，归 DAgger 处理。

## 专项验收：竖井过深与退出

指标对比 Phase 1.1 B（`shelter/site` 阶段 122 次 `dig_down`）：

- 本轮三个世界 `site_dig_down_macros` 均为 0，`shelter/site` 有效掩码正确否决 `dig_down`/`seal_above`。
- `91031551`：过深（`shaft_overshot`，tick 11064）后停止下挖，重新选址（tick 13808 `shaft_begin`），随后封顶（tick 14000/14096 `seal_above`），环境证据 `shaft_sealed`。这是 B 中完全无法封顶的种子，现已恢复正常庇护。
- 宏内截断（`dig_overshot`/`dig_target_reached`）本轮未触发：三局中过深均发生在宏边界，由 `shelter_rule` 的 `shaft_overshot` 分支处理；宏内截断作为单次环境动作超调的防御层，由 M1.2 单元测试覆盖（`action_repeat=8` 注入超调验证）。

结论：竖井过深后停止继续下挖、并能在关键种子重新选址封顶，核心问题真实修复。

### 新发现（不修改冻结产物，仅报告）

`91031537` 过深后（`shaft_overshot`，tick 11688）进入 `shelter/site`，`shelter_site_rule` 的 `forward_jump` 换位在受限地形（井内/井口边缘）无效，角色在 y≈58–59 原地弹跳、从 tick 13008 直到 23,184 无法水平离开，最终未封顶（但存活至一天结束）。该换位失效是 M1.1 即存在的回退路径在真实几何下的问题，本轮按约定只记录证据，不混入评测分支。

最小修复建议（供后续阶段评估）：

1. `shelter/site` 的换位不只依赖 `forward_jump`，失败时可改为“转身 + 后退/侧移”并以水平位移做判定。
2. 对 `site` 阶段加硬性预算（如连续 N 个换位宏无水平位移即转 `hold_night` 或 `navigation/avoid` 冷却），保证有界退出。

## 综合能力检查

按技能统计（`per_skill`，见各 `seed_*.json`）：

| 技能 | 91031537 | 91031551 | 91031611 | 说明 |
| --- | --- | --- | --- | --- |
| 采集 gathering | 263 BC / 1 成功 | 435 BC / 3 成功 | 238 BC / 1 成功 | 均有机会 |
| 加工/制台/放台 crafting | 3 / 1 区间 | 148 / 4 区间 | 77 / 4 区间 | 2 局完整制剑 |
| 工具制作 | 未触发 | 木剑 | 木剑 | 2/3 |
| 庇护 shelter | 0 封顶 | 1 封顶 | 0 封顶 | 1/3 封顶 |
| 导航 navigation | 31/33 有位移 | 46/54 | 29/34 | 正常 |
| 恢复 recovery | 76 区间 | 74 区间 | 65 区间 | 2 局有气量恢复 |
| 食物/狩猎 | not_triggered | not_triggered | not_triggered | 无合法机会 |
| 战斗 combat | 未触发 | 未触发 | 18 次撤退，死亡 | 撤退无效 |

`food`、`hunting` 三局均为 `not_triggered`（无合法触发机会），不判定为失败。

## 最终判断

1. 接口联合验收：通过。CBC1.1 正确加载，M1.2 正确装配，67/33/39 接口兼容，BC 在连续宏边界实际调用，危险抢占与掩码正常。
2. 工作台回包循环：真实修复（6→1，且无原位立即重放）。
3. 竖井过深：真实修复（选址下挖 122→0，关键种子可重新选址封顶）。
4. 原有核心技能：采集、加工、制台、放台、制具保持；正常三格封顶在 91031551 恢复。
5. 每局 23,800 刻且存活：2/3 达到（91031537、91031551）；91031611 夜间被怪物击杀（无封顶 + combat/retreat 无效）。
6. 仍存在的明显失败：a) 91031537 过深后 `shelter/site` 换位卡住；b) 91031611 无庇护时夜间被怪物击杀，`combat/retreat` 未有效脱离；c) `goal:navigation` 下 BC 偶发误选 `place_table`（低层策略）。
7. 是否建议冻结并进入 Phase 2 DAgger：建议冻结 `CBC1.1 + M1.2` 组合并进入 Phase 2 DAgger。两个 Manager 缺陷已修复，剩余失败集中在低层策略（接近/命中、换位逃逸、战斗脱离、导航误选），正是 DAgger 的研究对象。建议将 91031537 的过深换位失效与 91031611 的夜间死亡列为 DAgger 数据缺口。

## SHA-256 清单

| 文件 | SHA-256 |
| --- | --- |
| CBC1.1 权重 | 0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6 |
| M1.2 routes.json | fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee |
| M1.2 lock.json | c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843 |
| evaluation_config.json | 396bdac66bfb981ce63e43b87f339940a6960cc194aa7484711377f63176df54 |
| environment_check.json | 65ea19d1b1515a6745f454fbd3a6c2b6f35c76c9c726c666e457dd7acf45cf12 |
| acceptance.json | e2eca532bebc557cebf04b6bc7bcefc5950ffcf9a16cdd2d7f378e4198cb573e |
| eval/minerl/summary.json | 7215c5766f27519ae0e02931d9bf2ce77dfdbeda11bf5a4179ab74eddfc659cf |

## 执行命令（容器内，/venv/bin/python）

```bash
python -B scripts/phase1_2_joint_eval.py check
python -B scripts/phase1_2_joint_eval.py eval --env mock
xvfb-run -a python -B scripts/phase1_2_joint_eval.py eval --env minerl
python -B scripts/phase1_2_acceptance.py
```

## 说明

- 首次真实评测因后台 shell 缺 xvfb（无虚拟显示）在世界创建前失败，3 个失败账本（0 游戏刻、0 wrapper calls）已归档于 `eval/minerl/_pre_xvfb_failed/` 作为证据；改用 `xvfb-run -a` 后重跑，未产生真实游戏消耗。
- 明确区分：Mock 结果、回放复核（`acceptance.json`）与真实游戏结果分别记录；91031611 为死亡局，不虚报为成功。
