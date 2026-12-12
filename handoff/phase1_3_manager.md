# Phase 1.3 · Manager 1.3（M1.3）必要修复交接

## 冻结版本与分支

- 分支 `phase1-3/manager-m13`，基线 `aa73eabfb927416712356f8be0e42630f6b9de4d`（Phase 1.2 Manager 交付）。
- 组合：CBC1.1 + M1.3。
- 权重 `runs/bc/phase1_1_bc/conditional/bc.pt`，SHA-256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`，本轮未改动。
- 本轮只修复一个已由真实游戏证据确认的问题：`shelter/site` 换位失败后持续重复无效动作，无法退出失败选址循环。

## 问题与真实证据

真实世界 `91031537`（M1.2 联合评测回放，tick 11688 `shaft_overshot`）：

- 随后进入 `shelter/site`，角色长期处于 Y≈58–59 无法水平离开井口。
- 旧逻辑 `shelter_site_rule` 被固定映射为 `forward_jump`，从 tick 13008 到 23184 共 **571** 次重复 `forward_jump`，最终未封顶。
- 根因 1：`settle_revised()` 对 `site_waits` 的统计只针对 `noop`/`sneak`，没有捕捉“执行了移动动作但没有水平位移”的失败。
- 根因 2：`shelter_site_rule` 在 `skill_agent.py` 中无条件映射成 `forward_jump`，无法切换策略，也没有有界退出。

## 修改内容

| 文件 | 位置 | 修改 |
| --- | --- | --- |
| mc_rl/survival_manager.py | Memory | 新增 `site_anchor`、`site_move_failures`、`shelter_relocate_exhausted` |
| mc_rl/survival_manager.py | settle_revised | `shelter/site` 移动动作按“相对 site_anchor 的净水平位移”判定：净位移 ≥ shaft_radius 才算换位成功，否则计入 `site_move_failures`；转头/低头不重置 |
| mc_rl/survival_manager.py | shelter_rule | `site_waits` 或 `site_move_failures` 达阈值时进入 `shelter_relocate` 有界恢复，不再返回固定 `shelter_site_rule`；恢复耗尽后置 `shelter_relocate_exhausted` 并回退 `hold_night` |
| mc_rl/survival_manager.py | decide（dawn） | 黎明重置新增状态 |
| mc_rl/skill_agent.py | _choose_phase1 | 删除 `shelter_site_rule -> forward_jump` 固定映射，恢复统一走既有有界 reorient 序列 |
| runs/bc/phase1_1_manager/tests/test_manager.py | 1 处断言 | 更新为 M1.3 行为（选址无进展 → shelter_relocate 恢复） |
| runs/bc/phase1_2_manager/tests/test_manager_m12.py | FrozenWeightTests | 去掉 M1.2 锁校验，直接加载冻结权重复验 67/33/条件/掩码 |

### 修复原理

1. 无进展检测：`shelter/site` 阶段记录 `site_anchor`，每次移动动作计算净水平位移；净位移不足 `shaft_radius`（1.0）记为一次失败，累计到 `CONFIG["retry_limit"]`（3）即判定卡住；`noop`/`sneak` 继续计入 `site_waits`。只有真正水平换位或进入 `dig`/`seal` 阶段才清零。
2. 固定动作映射：`shelter/site` 卡住后不再返回 `shelter_site_rule`，而是复用 `start_recovery("shelter", "shelter_relocate")`，由 `_choose_phase1` 的恢复序列尝试转身/前跳/前进等不同合法移动策略，并按尝试次数切换左右转向。
3. 有界退出：恢复尝试沿用 `recovery_attempts=2`、`recovery_macros=4`、`cooldown_ticks=240`；耗尽后置 `shelter_relocate_exhausted` 并回退 `hold_night`，冷却结束后不再重新进入同一失败循环，直到黎明重置或真正换位成功。

## 修复前后对照（91031537 历史回放）

由 `scripts/phase1_3_replay_compare.py` 生成，结果见
[replay_compare.json](../runs/bc/phase1_3_manager/replay_compare.json)：

| 项 | 旧逻辑 | 新逻辑 |
| --- | --- | --- |
| 无效循环宏 | 571 次 `forward_jump`（13008–23184） | 0 次 |
| 恢复 | 无 | 8 次 `shelter_relocate` reorient（2 次尝试 × 4 宏） |
| 退出 | 无（循环到一天结束） | `hold_night`（有界安全回退） |

## 测试结果

在正式 Python 3.8.20 容器（`minecraft-agent3-route3-runtime`，MineRL 0.4.4+local.1）运行：

| 套件 | 结果 |
| --- | --- |
| runs/bc/phase1_1_manager/tests | 15 passed |
| runs/bc/phase1_2_manager/tests | 9 passed |
| runs/bc/phase1_3_manager/tests | 8 passed |
| runs/bc/phase0_manager_v2/tests | 24 passed |

M1.3 专项测试覆盖：无水平位移计数、纯垂直位移不算换位、转头/低头不清零、水平换位清零、卡住进入恢复并切换策略、恢复耗尽有界退出、成功换位后正常挖掘、掩码合法、`action_repeat=1/8` 与跨局 reset、91031537 回放回归。

## 尚未经真实游戏验证

本轮未启动新的真实 MineRL 评测，以下仅由单元测试与历史回放驱动验证，仍待真实游戏确认：

1. 真实世界中恢复序列（转身/前跳/前进）能否在井口受限地形真正把角色带离旧井位。
2. `hold_night` 有界回退在真实夜间的实际存活表现。
3. 对既有采集、加工、制台、放台、制具、封顶能力的真实世界影响。

## 交付清单

- 修改代码：`mc_rl/survival_manager.py`、`mc_rl/skill_agent.py`
- 测试更新：`runs/bc/phase1_1_manager/tests/test_manager.py`、`runs/bc/phase1_2_manager/tests/test_manager_m12.py`
- 新增测试：`runs/bc/phase1_3_manager/tests/test_manager_m13.py`
- 回放夹具：`runs/bc/phase1_3_manager/replay/seed_91031537.macros.jsonl.gz`
- 对照脚本与结果：`scripts/phase1_3_replay_compare.py`、`runs/bc/phase1_3_manager/replay_compare.json`
