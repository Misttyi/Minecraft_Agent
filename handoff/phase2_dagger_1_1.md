# DAgger1.1 交付与预算结算

**Agent 4 的 DAPG 初始化交付采用 CBC1.1 + M1.2。** 本轮未产生新权重。M1.3 已集成并通过离线验证，实机验收仍缺。本交付未启动 DAPG。

## 冻结的 DAPG 接口

在 `phase1-2/joint-eval` 的已验收提交 `c90ae947f3d24f8e6b641338e8f6456f1fa072a2` 使用以下产物。DAgger1.1 开发分支的运行时源码使用 M1.3。

| 部件 | 路径或入口 |
| --- | --- |
| CBC1.1 | `runs/bc/phase1_1_bc/conditional/bc.pt`，SHA‑256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6` |
| M1.2 | `mc_rl/survival_manager.py` 与 `mc_rl/skill_agent.py`，由 `runs/bc/phase1_2_manager/lock.json` 核验 |
| 条件词汇和路由 | `runs/bc/phase1_1_bc/condition_map.json`、`runs/bc/phase1_1_bc/dispatch.json`、`runs/bc/phase1_2_manager/routes.json` |
| 掩码 | `mc_rl.macros.action_mask` 生成标准课程掩码。运行时使用 `mc_rl.skill_agent.SkillAgent` 的路由掩码。训练批次沿用 `mc_rl.skill_bc.route_mask`。 |
| 加载入口 | `scripts.phase1_2_joint_eval.load_joint_agent()`。加载并严格校验冻结条件映射及权重。其 `agent.policy(obs, condition)` 返回 33 个动作分数。 |

学生输入为 `uint8[64,64,3]` 的 POV、`float32[67]` 的向量、`bool[33]` 的掩码及 39 个冻结条件之一。使用 `mc_rl.skill_bc.ConditionalBC` 并严格加载 checkpoint 的 `model`。以 checkpoint 的 `conditions` 校验条件字符串和 ID。标准评测入口禁用检测器。

[既有 CBC1.1 + M1.2 实机验收](../runs/bc/phase1_2_joint_eval/eval/minerl/summary.json) 覆盖 3 个开发世界。3/3 获得首木并完成工作台制作和放置，2/3 完成木制工具链，1/3 封顶，2/3 全天存活。首木分别出现在 tick 8536、1920、448。[M1.3 历史回放](../runs/bc/phase1_3_manager/replay_compare.json) 记录 8 个恢复宏后回退到 `hold_night`，原 571 个连续 `forward_jump` 在回放中消失。

## DAgger1.1 离线集成

- 从 `32ad021c0fc83826bdd38905867ea2e8c162d7b3` 建立独立分支。M1.3 来自 `f9be758c198a48f8e106b38b0befa31a028b22e2`。[冻结输入](../runs/bc/phase2_dagger_1_1/locks/inputs.json)
- 采集入口的 `TeacherSidecar` 调用 Agent 2 提交 `144db42a917aef2a197ea3ae5a48f00aa6ccdd00` 的树干定位及收割、typed-log 拾取、可见威胁撤退函数。typed-log 解码在训练采集器初始化时安装。撤退提案作为诊断，因为当前链路尚无可认证首次路线选择的闭环证据。
- 单次纠正记录实际学生输入与宏、实际条件、双掩码、专家方法、当前帧证据和该动作执行后的进展。获得进展的记录仍须通过逐条 POV 复核。新记录禁止由旧方向启发式重分类。公开气量恢复与可见树木导航共用采集、聚合和训练条件范围。
- 训练按实际条件与 approach、harvest、pickup 片分配纠错。每条最多采样两次，限制单世界及可选条件占比，报告实际送入优化器的纠错样本数及比例。本轮未开训，采样比例不适用。[训练配置](../runs/bc/phase2_dagger_1_1/locks/train_config.json)
- 两个评测臂使用相同的 M1.3 加载入口和开发种子。候选需要先通过离线选点，晋级还要求首木改善并保持合成、庇护、恢复及全天存活等真实指标。本轮实机配对数为 0。[种子名单](../runs/bc/phase2_dagger_1_1/locks/seed_roster.json)

## 样本准入与共享额度

| 记录 | 来源 | 决定 |
| --- | --- | --- |
| `agent2_followup_02_91032003_0` | Agent 2 自然开发世界 | 准入。可见树干、首次合法纠正和同目标角度改善有复核证据。保留原来源，计为历史补充样本。 |
| `controlled_pickup_archived_08_0` | 受控地形 | 保留作诊断。原木在 5 个宏后入包，无法独立验证首次侧转作为学生标签。 |
| `controlled_night_04_10` | 受控夜间 | 保留作诊断。首次转向为查看，路线选择未认证。 |
| `controlled_night_final_12_62` | 受控夜间 | 保留作诊断。首次转向为查看，路线选择未认证。 |

[准入记录](../runs/bc/phase2_dagger_1_1/round_01/data/agent2_admission.json) 保留样本散列和来源。[开训门槛](../runs/bc/phase2_dagger_1_1/round_01/data/train_gate.json) 要求至少 16 条新学生主目标纠错、至少两个新世界有纠正前的纯学生边界，以及实际验证过的收割或拾取纠错。本轮新样本为 0，历史补充样本为 1，训练更新为 0。

[Agent 4 的联合账本](https://github.com/Misttyi/Minecraft_Agent/blob/758e29a/handoff/agent4.md#4-实际预算以这里为准) 已结算 99 局及 77,261 决策步。后续 [DAgger1.0](phase2_dagger.md) 完成 4 个真实训练世界，另有 2 次作废启动。仅计已完成局数，项目也已至少结算 103 局，超过 100 局上限。真实采集与评测入口读取[共享预算核对记录](../runs/bc/phase2_dagger_1_1/locks/shared_training_budget.json)，本轮启动数为 0。旧账本未重置，Agent 2 的历史豁免未继承。

[本轮结果](../runs/bc/phase2_dagger_1_1/result.json) 记录 `keep_cbc1_1`。

离线回归共通过 93 项。预检环境为 Python 3.8.20、MineRL 0.4.4+local.1、PyTorch 2.4.1+cpu。
