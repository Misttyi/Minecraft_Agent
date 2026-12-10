# Minecraft Agent 任务安排

本目录记录四人组路线 3 的分阶段任务书。Phase 0 完成核心示范和规则技术交付。Phase 1 由 3 号训练技能条件化 BC 并接入 Survival Manager，按任务书的签收和支持范围启动。

| 执行者 | 本阶段任务书 | 交给下一方 |
| --- | --- | --- |
| 2 号 lwy | [全技能示范整理与定向补采](phase-0/agent-2.md) | 可读取的示范、逐行动作标注、覆盖与缺口 |
| 3 号 lqr | [Survival Manager 高层规则设计](phase-0/agent-3.md) | 可执行验收的规则设计、场景和对 2 号数据的接口签收 |
| 双方 | [Phase 0 共享接口 v1](phase-0/contract.md) | 技能与阶段、观测、动作、进展和交接判定 |

## Phase 0 交付

联合交付分支为 `integration/phase0`，冻结提交 `2f82e0e`。核心数据验收和 3 号数据签收已完成。合同状态为 `blocked`，等待 2 号对 Manager 的反向签收。签收后的覆盖结论为 `ready_with_gaps`。交付报告列出产物、复验入口、阶段覆盖与 Phase 1 的前置事项。[Phase 0 联合交付与验收](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)

## 课程 v1.2.0 迁移

已锁定官方 `SeasonMist/Homework2-MC@3add573`，新版代码在组内 `integration/course-v1.2.0`。2 号补采后将原始录制与证据统一交给集成负责人，接口与 Phase 1 配置由同一人定版。 [迁移与交接安排](course-v1.2-migration.md)

## Phase 1 任务安排

[3 号任务书 · 技能条件化 BC 与 Survival Manager 接线](phase-1/agent-3.md)。原执行基线为 `integration/phase0@2f82e0e`，目前保留为技术参考。新版补采和接口验收完成后，更新 Phase 1 执行基线与预算登记。此前确认的运行时缺口仍作为新版检查项。

## 作业及后续阶段

- 课程要求在原版 MineRL 0.4.4 生存环境完成路线 3 的五项 TODO，证明学习组件有效。正式入口为 `submission.agent`，经过课程固定十种子评测，全天按 `survival_steps >= 23800` 判定。需交三基线、学习策略和消融结果、回放、看板、报告、展示和提交包。以[课程原文](../../大作业2-Minecraft.md)为准。
- 1 号负责基线、正式评测、提交接口与打包。2 号负责老师、示范和技能证据。3 号负责 BC、DAgger、报告与看板，本次总体蓝图把 Survival Manager 设计分配给 3 号。4 号负责 PPO、DAPG、联合训练预算、消融和展示。[GitHub 四人分工](https://github.com/Misttyi/Minecraft_Agent/blob/main/handoff/team-plan.md)
- 本轮总体蓝图先准备示范和规则，再训练技能条件化 BC 并接入 Manager；之后才从新 BC 出发，对学生实际失败且老师能救回的低层技能做定向 DAgger。统一冻结验收比较 `bc0`、新 BC + Manager 与定向 DAgger 候选，覆盖完整技能链和全天生存。路线 3 的 DAPG、消融与课程交付仍按四人分工衔接。Phase 1 的冻结结果决定哪些低层失败进入下一阶段。

## 版本与工作目录

- 文档分支 `docs/agent-task-plans` 以 GitHub [`new@aaad523`](https://github.com/Misttyi/Minecraft_Agent/tree/aaad523ede37d2563994422809f26d04d2069fc8) 为项目快照。该提交包含 2 号较新的老师和累积示范。后续任务书按 `docs/agent-task-plans/phase-N/` 放在本分支，并在本页登记任务、基线提交和共享接口版本。
- 启动时在自己的专用 checkout 中执行 `git rev-parse --show-toplevel`、`git status --short --branch`、`git worktree list`。接下来的任务命令和产物路径均相对 repo 根。各阶段从该阶段任务书指定的基线建立执行分支。Phase 0 的执行分支为 `agent2/phase0-demos`、`agent3/phase0-manager-rules`，Phase 1 使用 `agent3/phase1-skill-bc`。已有工作树中的未提交变更交由其所有者保留。执行产物随各自任务交付，规划分支集中维护任务书和合同。
- 输入基准是已发布的快照和下列已标识的历史证据。同步前遇到分支、向量布局或动作映射冲突，报告具体路径和差异，继续独立可做的部分。两个 Agent 都能从本目录读到完整任务上下文。
