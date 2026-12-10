# 课程 v1.2.0 迁移与 Phase 0 补采安排

本轮使用 [SeasonMist/Homework2-MC v1.2.0](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/CHANGELOG.md)，固定提交 `3add573f62ec1aad576012ef38c02cc73bac0edb`。组内起点为 [`integration/course-v1.2.0`](https://github.com/Misttyi/Minecraft_Agent/tree/integration/course-v1.2.0)，分支初始树与官方提交一致。组内 `integration/phase0@2f82e0e` 继续作为旧代码、规则和真实示范的冻结来源。原 Phase 1 任务书可参考训练方案，执行起点、数据宽度、兼容验收和启动条件等待补采后统一更新。 [旧版联合验收](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)

## 已核对的兼容范围

| 层面 | 新版实际变化 | 迁移处理 |
| --- | --- | --- |
| 学生向量 | 61 → 67，旧 61 列的顺序、缩放、课程任务 one-hot 和旧主手槽位保留。末尾按 `mutton, chicken, cooked_mutton, cooked_chicken, rabbit, cooked_rabbit` 追加库存特征。新增肉类在旧主手 one-hot 中仍占 `other` 槽，原始标准观测则能区分品种。 | 新录制保留新版原始观测和 67 维向量。旧样本若有足够源字段，按新版特征重建。旧源未记录新增库存时，迁移副本可按官方兼容方式尾补六个零，标记来源及补零状态；补零不能证明当时确实没有这些肉。 |
| 动作与效果 | 33 个宏动作名称及整数 ID 顺序一致。挖掘可能先找方块中心，封顶增加等待拍，进食、装备与烹饪等逻辑支持更多肉类和不同前态。 | 沿用动作编号。保留原前掩码来源；字段足够时用新版标准前态重算再验证标签。旧挖掘和封顶可作历史参考；新版成功、时长、恢复和掩码结论用新版回放验收。 |
| 画面与评测 | 支持声明画面尺寸，评测 JSON 记录 `pov_size`；正式入口给策略的环境视图只含 `action_space/action_repeat`。在存活且达到 23,800 刻时完成一天，优先读 `completed_day_count`。 | 本轮训练、补采和评测统一 64×64 并显式声明。复用新版 `MacroAgent` 的放置和记忆逻辑，接线测试用正式环境视图；冻结对照在同一新版口径重测。 |
| 历史 `bc0` | 新 CNN 插入无参数池化层，原权重中的 `pov.net.7.weight/bias` 在新版对应 `pov.net.8.*`。新版加载器直接严格匹配键，`upgrade=True` 发生在首次匹配之后。 | 保留原权重作冻结对照。现有课程转换器可生成独立副本；验证相同 64×64 样本的合法 logits/贪心动作与原模型一致，再按新版规则对跑。 |

依据为[新版向量定义](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/features.py)、[宏动作](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/macros.py)、[示范读取器](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/imitation.py)、[正式评测入口](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/eval.py)与[官方汇总](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/scoring.py)。队内已有[课程权重转换器](https://github.com/Misttyi/Minecraft_Agent/blob/7d65dbab5d2a7d65ea27f495616579556d10856f/deliverables/export_course_checkpoint.py)。

## 补采和接口单点交接

1. **集成负责人锁定 2 号的录制入口。** 补采以 v1.2.0 和 64×64 为目标。当前组内新版分支是课程模板，仍有老师生存调度 TODO。开跑前由集成负责人提供或指定一个在新版上已做短 mock 验证的采集入口，复用队内实录采集器和老师策略；录制适配只负责取得原件与版本信息。迁移时逐项核对旧老师的牛猪硬编码与新版 `ANIMALS/MEAT_DROPS`，避免直接替换整份老师而丢失原恢复行为。如果已有一批用旧代码录成，作为独立旧源保留。旧补采启动额度已用完，新增真实补采沿用本轮另行分配的额度。 [旧老师与采集记录](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/agent2_phase0.md)
2. **2 号只交一次完整证据包给集成负责人。** 包含原始录制、连续回放、实际动作号和前掩码、版本/种子/拆分、游戏刻与动作行区间、负例和文件 SHA-256。记录可用的标准背包和主手字段，尤其是新增生熟肉；网格、射线和实体 ID 留诊断侧。采集重点是正常空背包全天低饱食且缺肉时的搜猎、拾肉至进食、以及新版宏动作下的黄昏挖掘与确证封顶。动物尽量覆盖两种以上，至少有新版增加的猎物；按实际遇敌、遇水、可进食等机会记分母。保留原标签与世界划分，新增场景或技能缺口可在交接描述，接口由集成负责人随后决定。饱食阈值附近与罕见状态无法自然触发时如实报告。
3. **补采交齐后由集成负责人一次定版。** 旧 Phase 0 执行包和校验器继续在旧快照复验。由一人完成新旧源对照、接口升版、按世界查重、迁移视图及验证器，统一训练读取器与 Manager 的标准输入。先移植独立的 Phase 0 规则与通过新接口验收的组内实现，选择性移植已有老师、白天基线、BC 与 PPO 的团队改动。新版 `survive_day/`、任务与正式评测使用官方代码。补齐已知七个零样本阶段的路由或补采证据，以及低饱食条件下的动作支持表。
4. **同时冻结 BC 输入与执行方案。** 新数据包须全量连接源行和动作前掩码，按世界隔离，证明旧向量前缀不动、新六列可直接由新版观测生成，并标出处置了哪些旧食物、挖掘、封顶窗口。用 64×64 样例校验新策略前向、单宏动作边界与跨局重置，确认仍满足 Phase 0 签收条件。更新 Phase 1 的执行分支、67 维输入、短局协议及 completion 口径，完成后由同一版本交给 3 号训练。

迁移计划已核对源代码、动作表和 `bc0` 的权重键名。新版实机采集、混合数据训练和新版评测均属于后续执行。
