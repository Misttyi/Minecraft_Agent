# Agent 2 · Phase 2 最小修复与真实验证交付

日期：2026-12-12。分支：`agent2/phase2-expert-audit`。

**本次已继续执行最小修复、mock、3 次真实 MineRL 验证和逐条验收。实际消耗 215 宏、3320 tick；新增可训练纠正为 0。按任务书能力与数据质量停止条件结束后续补采，未把候选、专家续行或几何进展冒充合格数据。** 这不是“仍在等待预算”，也不代表全部专家能力通过验收。

本报告接续并更新 [前次审计报告](agent2_phase2_expert_audit.md) 中阶段 3–5 的处理决定。旧审计/原始数据不改写。此前没有实机启动的表述仅对应旧交付；本次预算单独记账。

## 固定输入与任务依据

- [正式任务书 d9076f4](https://github.com/Misttyi/Minecraft_Agent/blob/d9076f42b1c6e8213ac592f63ea180f63a0675de/docs/agent-task-plans/phase-2/agent-2-expert-audit-and-targeted-data.md)。
- [Agent 3 修正审计 039ff9d](https://github.com/Misttyi/Minecraft_Agent/blob/039ff9d6f508c9fbe3898cb74e2c3fb60dd35eb2/handoff/phase2_dagger_pipeline_learnability_audit.md)，按用户指定替代任务书中的旧报告提交。
- 专家基线 `1f39de9b8449d0ad011ceedf4ce53141da6719c0`；DAgger1 原始 queries/interventions/manifest/aggregate_report/成对评测/teacher_diagnostics 基线 `e13a777e83ed9941a15b00ec1ee5b362534d60c1`。
- CBC1.1 + M1.2 固定：运行依赖 55 文件来自 e13a777，逐字节复核；原控制器与 `mc_rl/privileged.py` 没有修改。权重 SHA-256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`；M1.2 lock SHA-256 `c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843`。

## 五阶段交付

| 阶段 | 证据与结果 |
|---|---|
| 1 专家及调用链审计 | [代码/特权表](../evidence/agent2/phase2_expert_audit/stage1_code_audit.md)、[9项探针](../evidence/agent2/phase2_expert_audit/stage1_probes.json)。原专家不读POV；隐藏目标/敌位和内部历史能改变相同公开输入下的动作 |
| 2 历史复核 | [27行复用清单](../evidence/agent2/phase2_expert_audit/dagger27_reuse.json)、[Phase0清单](../evidence/agent2/phase2_expert_audit/phase0_reuse.json)、[零纠错世界](../evidence/agent2/phase2_expert_audit/zero_world_review.json)。原27行数组对齐通过，但0直接准入；19排除、8待证 |
| 3 最小修复 | [修复说明与回归](../evidence/agent2/phase2_expert_repair/stage3_repair.md)：保留原木物品类型、保守当前视野候选、无目标历史记忆、修正stationary计数误判；11检查通过；独立入口R3直接保存学生实际输入 |
| 4 真实验证 | [结果与局限](../evidence/agent2/phase2_expert_repair/stage4_validation.md)、[逐条人工审阅](../evidence/agent2/phase2_expert_repair/manual_review.json)。3次真实尝试，3条首次候选纠正、7条专家续行，未完成拾取、未通过完整训练准入 |
| 5 必要定向补采 | [8要素及停止决定](../evidence/agent2/phase2_expert_repair/stage5_targeted_data.md)、[正式数据清单](../evidence/agent2/phase2_expert_repair/targeted_data/manifest.json)。eligible_rows为空；质量未通过后停止，无额外普通示范 |

## 最新能力矩阵

六选一结论针对可给学生学习的能力，不把“能输出宏动作”等同于成功。

| 能力 | 规定类别 | 当前证据与边界 |
|---|---|---|
| 采集接近与重新定位 | 必须修复专家 | 最小保守候选已实现并真实执行转向；当前帧目标可靠辨认未建立，3条候选未全部过门槛。不能声称通用POV定位已修好；停止不合格补采 |
| 原木掉落拾取 | 专家无法有效处理 | 物品类型丢失已修复，首局识别到原木掉落；3局均无原木入包，不能认证定位→接近→拾取闭环 |
| 战斗撤退 | 必须修复专家 | 原完整调用链依赖隐藏敌位；公开威胁识别、有效退路和脱离确认不能由本次最小补丁补齐，按阶段1/3停止。夜间实机有效性仍未证明 |
| 受限地形导航/脱困调度 | 不属于 Agent 2 工作范围 | 已审计专家历史/网格依赖；不修改M1.2调度、超时、退出和Agent3侧车同步 |
| 庇护选址衔接 | 复用现有数据即可 | 按任务书保留M1.2已验收行为，本轮不补采、不新增效果保证 |
| 已对准树木收割 | 复用现有数据即可 | 旧18世界有射线命中/原木增加证据，6组画面已核。保持teacher_only和原世界划分，不冒充学生失败纠正 |

## 特权信息对照：原专家与本次修复

原调用链和函数定位详见阶段1报告。修复只在Agent2验证进程启用，不改变学生输入接口。

| 信息 | 原专家/修复使用情况 | 学生是否可见与标签后果 |
|---|---|---|
| POV | 原专家不读取；修复仅校验shape，人工逐条看原图 | 学生有64×64×3；几何候选不是像素识别结果，需另过可见性门槛 |
| 67维vec | 原专家读上游全state；R3另存模型实际vec用于对齐 | 学生可见实际vec，不应以独立memory重算替代；R1/R2首条因此隔离 |
| 实体精确位置/类型 | 原专家猎物/敌人/肉类使用；补丁保留log/log2身份 | 不直接可见；背后或不可辨的物品/敌人不能作精确方向标签 |
| ray | 收割命中判据 | 不直接可见；中心像素可提供类别线索，不能自动证明精确距离可学 |
| grid/logs | 原专家定位和避险；修复视锥、遮挡、脚下路径检查 | 学生仅见投影表面；候选能过网格检查仍不等于在像素里可辨 |
| attempts/blacklist/no_progress/chops/target | 原专家使用；独立CorrectionExpert不使用 | 原内部历史不在单帧输入，相关精确标签不可复用；新候选消除此类状态依赖 |
| 完整state/坐标 | 原专家及修复几何使用 | 学生只拿缩放/裁剪vec及POV；绝对坐标、完整精确偏移不可直接假定可见 |
| 其他memory/tracker/种子偏好 | 原完整调度使用；新纠正器不依赖它们选目标 | vec仅包含部分stuck、damage_recent、home方向等；并非所有memory都隐藏，也并非全部公开 |

## 关键复核结果与隔离

DAgger1 的1528查询、30干预和27聚合行已按原始row联结；27行意图为 **10 gathering / 17 navigation**。世界3、4查询均带priv_before，世界4虽diagnostics为空，356条查询的logs均为空。91032002的443条查询缺几何/POV，无法认证附近无可达树；91032004只能认证查询时有限网格无编码原木。不能从库存0推定木荒。无目标forward/turn_right_big不作为正标签；建议Agent3后续先解决证据缺口再决定种子用途。

三次新运行都采用旧失败种子作诊断，不是独立评测。相同seed出生位置有差异，不能当原轨迹精确重放。91031611新运行在白天结束；旧夜间死亡回放仍只证明学生失败，未证明专家逃脱有效。

首次纠正之前，学生实际生成的动作被专家替换；不是同一世界两条反事实轨迹都执行。报告中的学生失败判据是原地空挥或拟议转向扩大当前候选角误差。实际执行效果与该判据分开记录，避免夸大因果收益。

必须区分三类问题：

1. **专家能力**：像素目标未认证、拾取闭环未完成、隐藏敌位撤退不适于单帧学习。
2. **我方验证入口**：R1/R2首次介入vec未直接取自模型，已修正为R3；旧证据隔离，不归咎Agent3。
3. **Agent3链路**：原TeacherSidecar初始化后不再observe的反例、可选技能验证/条件语义等仍由Agent3处理，本分支未改其代码。

## 预算与验收

最新用户指令撤销项目剩余额度核对门槛，本轮已经登记并实际执行，不再等待该信息。首批2次，之后为最小回归登记增加1次；累计限制3次/6000宏/3600秒/单实例，没有重置已用账本。

[结算](../evidence/agent2/phase2_expert_repair/budget_closeout.json)：3次真实启动，215宏，3320tick，运行进程累计318.407秒；从初次登记到最后关闭507.063秒。训练更新0、普通演示补采0、合格新增纠正0。

[核验](../evidence/agent2/phase2_expert_repair/verification.json)：215行前后态/POV/tick/mask对齐；3局源代码快照散列一致；55份冻结依赖与e13a777一致；130份旧审计文件与已发布a73a359逐字节一致；原控制器及privileged源码不变。数组对齐通过不等于样本质量通过。

离线复核命令（不启动Minecraft）：

```text
python -B -m unittest evidence.agent2.phase2_expert_repair.test_repair
python -B -m evidence.agent2.phase2_expert_repair.finalize
```

## 发布收据

远端分支：`origin/agent2/phase2-expert-audit`。当前完整发布SHA在推送回读后给出；不要用中间提交代替最终交付。

新修复/验证证据包：[delivery_manifest.json](../evidence/agent2/phase2_expert_repair/delivery_manifest.json)，502份载荷文件，SHA-256：

`1c30bdae664e7d744369b18b0501684f12758fd81814c52c31e235ad054d7ca2`

旧审计包SHA-256保持：`1bd6c8e1c0fd104fe9fb371963a8ad25bd4b3f75d2d9ba4b291ce4aa845b94b6`。散列算法及每个文件的SHA见清单；清单不包含自身和本交接收据，避免自引用。

本包可供Agent3审计与修复准入，但**不放行第二轮DAgger训练**。未解决能力和缺证据项已经分别标明，不能将空eligible清单理解为漏传数据。
