# 课程 v1.2.0 迁移与 Phase 0 补采安排

本轮使用 [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/CHANGELOG.md)，固定提交 `3add573f62ec1aad576012ef38c02cc73bac0edb`。组内起点为 [`integration/course-v1.2.0`](https://github.com/Misttyi/Minecraft_Agent/tree/integration/course-v1.2.0)，分支初始树与官方提交一致。组内 `integration/phase0@2f82e0e` 继续作为旧代码、规则和真实示范的冻结来源。三份新版任务书在[任务索引](README.md)登记。Phase 1 的执行起点为已签收的 `agent3/phase0-v2-adapt@538c32b`。 [旧版联合验收](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)

## 已核对的兼容范围

| 层面 | 新版实际变化 | 迁移处理 |
| --- | --- | --- |
| 学生向量 | 61 → 67，旧 61 列的顺序、缩放、课程任务 one-hot 和旧主手槽位保留。末尾按 `mutton, chicken, cooked_mutton, cooked_chicken, rabbit, cooked_rabbit` 追加库存特征。新增肉类在旧主手 one-hot 中仍占 `other` 槽，原始标准观测则能区分品种。 | 新录制保留新版原始观测和 67 维向量。旧样本若有足够源字段，按新版特征重建。旧源未记录新增库存时，迁移副本可按官方兼容方式尾补六个零，标记来源及补零状态；补零不能证明当时确实没有这些肉。 |
| 动作与效果 | 33 个宏动作名称及整数 ID 顺序一致。挖掘可能先找方块中心，封顶增加等待拍，进食、装备与烹饪等逻辑支持更多肉类和不同前态。 | 沿用动作编号。保留原前掩码来源；字段足够时用新版标准前态重算再验证标签。旧挖掘和封顶可作历史参考；新版成功、时长、恢复和掩码结论用新版回放验收。 |
| 画面与评测 | 支持声明画面尺寸，评测 JSON 记录 `pov_size`；正式入口给策略的环境视图只含 `action_space/action_repeat`。在存活且达到 23,800 刻时完成一天，优先读 `completed_day_count`。 | 本轮训练、补采和评测统一 64×64 并显式声明。复用新版 `MacroAgent` 的放置和记忆逻辑，接线测试用正式环境视图。当前综合真机试跑只运行冻结的 Conditional BC+Manager。 |
| 历史 `bc0` | 新 CNN 插入无参数池化层，原权重中的 `pov.net.7.weight/bias` 在新版对应 `pov.net.8.*`。新版加载器直接严格匹配键，`upgrade=True` 发生在首次匹配之后。 | 引用旧结果作为历史背景。已存在课程转换器，保留兼容记录，当前任务无需转换或重测 `bc0`。 |

依据为[新版向量定义](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/features.py)、[宏动作](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/macros.py)、[示范读取器](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/imitation.py)、[正式评测入口](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/eval.py)与[官方汇总](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/scoring.py)。队内已有[课程权重转换器](https://github.com/Misttyi/Minecraft_Agent/blob/7d65dbab5d2a7d65ea27f495616579556d10856f/deliverables/export_course_checkpoint.py)。

## 补采与接口的单点交接

1. [2 号补采](phase-0/agent-2.md)已封存原始包与反向审阅，收据为 `1f39de9`。本轮使用现有 V1/V2 原件。
2. [3 号联合验收与适配](phase-0/agent-3.md)是 V2 训练接口的唯一编辑者。检查 61→67 逐列映射、原生 mask、零样本阶段、狩猎攻击与敌对迎击开关、课程新版时钟与正式评测入口，重生实际训练/验证清单、覆盖、dispatch 及包 SHA-256。结构与安全验收通过后，按实际范围发布 `ready_with_gaps`。
3. [3 号 Phase 1](phase-1/agent-3.md)从已验收提交训练与评测。采用 B 方案，Manager 根据标准状态和历史调度，BC 从 POV 选择动作。合格局部技能可训练，验证不足的低饱食狩猎可安全、有界试跑。训练交互按最终采用路线端到端计入课程预算，纯老师示范和冻结评测规模单列。
