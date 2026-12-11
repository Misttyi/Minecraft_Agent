# Minecraft Agent 任务安排

当前沿用课程路线 3，执行基线为官方 v1.2.0。2 号已封存补采，3 号已发布 V2 数据包 `ready_with_gaps`。Phase 1 训练 Conditional BC，再以 B 方案接线并综合真机试跑。本轮暂停补采及各类对照。Phase 2 和 DAPG 的后续衔接待新版冻结结果。

| 阶段与负责人 | 当前任务书 | 交付入口 |
| --- | --- | --- |
| Phase 0 V2 · 2 号 lwy | [真实狩猎与进食补采](phase-0/agent-2.md) | `handoff/agent2_phase0_v2.md` 与 `runs/demo/phase0_v2_supplement/` |
| Phase 0 V2 · 3 号 lqr | [联合验收与新版接口适配](phase-0/agent-3.md) | `handoff/phase0_v2_delivery.md` 与 `runs/demo/phase0_v2/` |
| Phase 1 V2 · 3 号 lqr | [技能条件化 BC 与 Survival Manager 联调](phase-1/agent-3.md) | `handoff/agent3_phase1_v2.md` 与 `runs/bc/phase1_skill_bc_v2/` |

## 已确认的分支

| 分支 | 状态与用途 |
| --- | --- |
| [`integration/course-v1.2.0`](https://github.com/Misttyi/Minecraft_Agent/tree/integration/course-v1.2.0) | 远端新版集成起点为官方 `3add573f62ec1aad576012ef38c02cc73bac0edb`。补采、适配执行分支从这版创建。 |
| [`integration/phase0`](https://github.com/Misttyi/Minecraft_Agent/tree/integration/phase0) | 远端旧联合交付 `2f82e0e`。查历史 61 维示范、真实链和 Manager。 |
| [`agent2/phase0-demos`](https://github.com/Misttyi/Minecraft_Agent/tree/agent2/phase0-demos) | 远端旧示范交付 `fc153ed`。V1 包仍用对应代码复验。 |
| [`docs/agent-task-plans`](https://github.com/Misttyi/Minecraft_Agent/tree/docs/agent-task-plans) | 远端任务安排与版本登记。组内默认分支为 `main@4a097a2`。 |

新版补采分支 `agent2/phase0-v2-supplement` 的远端交付为 `1f39de9`。3 号已发布 `agent3/phase0-v2-adapt@538c32b`。下一步从此提交建立 `agent3/phase1-skill-bc-v2`，沿用冻结 V2 包。执行前在独立 checkout 检查 `git rev-parse HEAD`、`git status --short --branch` 和 `git worktree list`。本地原工作树 `agent3-route3-fresh@6c6ac3c` 有现存改动，保留作为历史开发工作树。

## 合同与阶段门槛

- [迁移说明](course-v1.2-migration.md)登记课程差异。[共享接口 v1](phase-0/contract.md)保留旧词表与原始逐行语义。V2 schema 由 3 号依新版课设及 2 号真实原件统一确认。2 号对 `ae1911d` 旧 Manager 的反向审阅已由 `1f39de9` 收据登记。[旧联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)
- 新版统一 67 维、64×64、33 宏动作。2 号保存原件、候选窗口和诊断，3 号负责最终 world split、特征/掩码验证、支持表和两套狩猎/交战开关。Phase 1 按冻结清单训练已准入样本，B 方案一次性开放有训练与验证支持的运行条件，验证不足的条件可受限试跑。零训练条件使用规则或转入已学习的粗目标。
- 课程 `evaluate(agent)` 使用正式十种子，满一天按 `survival_steps >= 23800` 且仍存活判定。1 号负责课程基线、正式评测、提交入口和打包，2 号负责老师和技能证据，3 号负责 Manager、BC、后续 DAgger、看板和报告，4 号负责 PPO/DAPG、课程总账、消融与展示。[课程原文](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/Homework2-Minecraft.md) · [四人分工](https://github.com/Misttyi/Minecraft_Agent/blob/main/handoff/team-plan.md)
- 最终采用路线按 100,000 次训练决策或 100 局先到即停，老师采集、离线更新、冻结评测和历史路线分别记录。Phase 1 的真机评测只运行冻结的 Conditional BC+Manager。长期项目消融所需的配置、随机种子、采样序列和权重在训练时保留。
