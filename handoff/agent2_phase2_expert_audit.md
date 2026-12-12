# Agent 2 · Phase 2 专家审计交付

日期：2026-12-12。执行分支：`agent2/phase2-expert-audit`，基于专家基线 `1f39de9b8449d0ad011ceedf4ce53141da6719c0`。

**结论：审计交付完成，专家可学习纠正能力未全部通过验收；按任务书停止条件，不开展新实机验证或补采。新增MineRL启动/reset/宏决策/训练更新全部为0。** 没有用“多采普通示范”替代专家能力问题。

正式任务书 [d9076f4](https://github.com/Misttyi/Minecraft_Agent/blob/d9076f42b1c6e8213ac592f63ea180f63a0675de/docs/agent-task-plans/phase-2/agent-2-expert-audit-and-targeted-data.md)；Agent3修正版审计报告 [039ff9d](https://github.com/Misttyi/Minecraft_Agent/blob/039ff9d6f508c9fbe3898cb74e2c3fb60dd35eb2/handoff/phase2_dagger_pipeline_learnability_audit.md)；第一次DAgger原始证据 [e13a777](https://github.com/Misttyi/Minecraft_Agent/tree/e13a777e83ed9941a15b00ec1ee5b362534d60c1/runs/bc/phase2_dagger/round_01)。任务书旧报告引用按用户指示替换为039ff9d，未修改任务书分支。

## 关键结论

1. **专家不读取POV。** `chop_toward`用隐藏原木网格定位，`SupplementTeacher.act`用隐藏敌人坐标决定撤退；同公开输入只改变隐藏坐标即可产生相反转向。attempts/blacklist/no_progress/chops/搜索节奏也能改变同前态输出。
2. **原木拾取能力没有成立。** 实际EntityTable编码将原木掉落变成通用item；nearest_drop只归纳肉。偶然走到原木上入包不等于能定位并定向拾取原木。
3. **27条原纠错不等于27条可直接学习的纠错。** 数组、前态SHA和mask全部对齐，但19条排除于当前gathering正标签、8条等待目标可见性/进展证据；直接放行0条，诊断可复用27条。保留原始标签和聚合结果，未改Agent3数据。
4. **零纠错世界需要分别结论。** 91032004所有356条查询保存了logs摘要且均为空，能独立证明查询时有限网格无编码原木；91032002没有归档摘要或POV，无法独立证明附近无树。两者都不能从库存0推成“整个世界无可达树”。
5. **夜间失败是真实的，专家补救有效性仍未证明。** 91031611的18次CBC撤退宏水平位移均为0，晚期受困、生命降至0；该局没有执行专家，不能将其归为专家成功或失败。
6. **发现独立侧车同步问题。** 原始DAgger TeacherSidecar在初始化后不再更新EpisodeMemory.observe；离线真实调用链复现教师stuck保持0。这属于Agent3调用链范围，本分支只提供证据，未修改。

## 能力矩阵

| 能力 | 六选一结论 | 本轮处理 |
|---|---|---|
| 采集接近与重新定位 | 必须修复专家 | 通用POV定位需新视觉能力，超出最小修复；停止隐藏目标补采 |
| 原木掉落拾取 | 专家无法有效处理 | 身份丢失且无专用纠正证据，不能仅扩特权编码后宣称支持 |
| 战斗撤退 | 证据不足，先做小规模验证 | 先满足公开威胁/路线证据及预算授权，本轮不启动 |
| 受限地形导航/脱困调度 | 不属于 Agent 2 工作范围 | 专家隐变量已审计，Manager/侧车问题交Agent3 |
| 庇护选址衔接 | 复用现有数据即可 | 遵任务书不补采，不新增能力保证 |
| 已对准树木的收割 | 复用现有数据即可 | 18世界有历史成功候选，6组前后帧已核；不采普通示范 |

机器版及对应证据：[capability_matrix.json](../evidence/agent2/phase2_expert_audit/capability_matrix.json)。完整特权信息表：[阶段1](../evidence/agent2/phase2_expert_audit/stage1_code_audit.md)。**历史teacher_only仍为teacher_only，validation不移入train，专家演示不伪装学生失败前态。**

## 对Agent3报告的独立更正

- 最终27条按row_id联结原始干预，教师意图为 **10 gathering / 17 navigation**，不是11/16。
- 世界3、4的全部queries有priv_before摘要；世界1、2没有。世界4诊断文件虽0行，查询文件并非无证据。
- 世界1的11条聚合行缺目标几何；其中7条后期升级。无法只凭yaw改变独立认证目标误差改善。世界3另1条升级有几何证据。
- 世界3的16条固定目标角度进展均可验证，但目标可见性/意图一致性另行不通过，不混为同一准入标准。

## 分阶段证据

| 阶段 | 交付与状态 |
|---|---|
| 1 | [代码/特权表](../evidence/agent2/phase2_expert_audit/stage1_code_audit.md)、[9项离线探针](../evidence/agent2/phase2_expert_audit/stage1_probes.json)：完成 |
| 2 | [历史复核](../evidence/agent2/phase2_expert_audit/stage2_history_review.md)、[27行复用决定](../evidence/agent2/phase2_expert_audit/dagger27_reuse.json)、[零世界逐查询证据](../evidence/agent2/phase2_expert_audit/zero_world_review.json)、[Phase0复用清单](../evidence/agent2/phase2_expert_audit/phase0_reuse.json)：完成，缺证据明确标出 |
| 3 | [最小修复评估](../evidence/agent2/phase2_expert_audit/stage3_repair_decision.md)：无满足约束的安全最小修复，按条件停止；未修改专家/privileged |
| 4 | [有效性验证说明](../evidence/agent2/phase2_expert_audit/stage4_validation.md)、[逐前态验证记录](../evidence/agent2/phase2_expert_audit/stage4_validation.json)：离线完成；实机能力验收未通过，未授权新启动 |
| 5 | [最小补采清单及8要素阻塞表](../evidence/agent2/phase2_expert_audit/stage5_targeted_data_decision.md)：执行清单为空，停止 |

回放证据：[27张纠错前态](../evidence/agent2/phase2_expert_audit/visual_review/dagger27_0.png)、[第2页](../evidence/agent2/phase2_expert_audit/visual_review/dagger27_1.png)、[第3页](../evidence/agent2/phase2_expert_audit/visual_review/dagger27_2.png)；[历史砍树前后帧](../evidence/agent2/phase2_expert_audit/visual_review/phase0_harvest.png)；[夜间失败](../evidence/agent2/phase2_expert_audit/visual_review/night_retreat_1.png)。全部是原始64×64像素最近邻放大，未增强或生成场景。

## 预算、冻结和复核

[budget_audit.json](../evidence/agent2/phase2_expert_audit/budget_audit.json)保存只读SQLite行、预算摘要和四对评测。Phase0原24次已用完；DAgger采集已记6次而锁为4次，评测已有4对而此账本记0次。**项目累计可用余额和本轮新实机授权均未核实，不从旧global_remaining推算可用预算。**

CBC1.1权重SHA：`0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`。专家实际DAgger副本SHA：`a545816430ecab8b65dcd9aa25b35e76b83d4488d04d0665a8de395c76265d24`，与指定基线源码一致。冻结CBC数据包SHA：`5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`；Agent2旧原始补采包SHA：`6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb`，两者用途不同。

92份输入快照逐字节与固定提交Git blob核对通过；27行前态/数组/mask对齐通过；全24局历史宏计数复核；修改范围只在本审计目录及本交接文件。报告/数据SHA见 [delivery_manifest.json](../evidence/agent2/phase2_expert_audit/delivery_manifest.json)，核验结果见 [verification.json](../evidence/agent2/phase2_expert_audit/verification.json)。

复现（Python + NumPy + Pillow，不需要MineRL）：

```text
python -B -m evidence.agent2.phase2_expert_audit.audit_probes
python -B -m evidence.agent2.phase2_expert_audit.audit_history
python -B -m evidence.agent2.phase2_expert_audit.review_existing
python -B -m evidence.agent2.phase2_expert_audit.manual_reviews
python -B -m evidence.agent2.phase2_expert_audit.validate_archived_states
python -B -m evidence.agent2.phase2_expert_audit.finalize_audit
```

Agent3可使用这些审计和隔离清单开展准入/调用链修复，但**本交付不构成第二轮DAgger训练或实机采集的放行**。无需等待本Agent新增普通示范。

## 发布收据

- 远端执行分支：`origin/agent2/phase2-expert-audit`。
- 审计载荷提交：`3aaf2876826578bf1c332bcdb4fe0d23021e535f`；后续收据提交只更新本交接文件。
- 审计包SHA-256：`1bd6c8e1c0fd104fe9fb371963a8ad25bd4b3f75d2d9ba4b291ce4aa845b94b6`。
- 载荷129文件、13,393,259字节，另含清单文件本身。canonical算法在delivery_manifest中明确；清单不包含自身及本交接收据，避免自引用。
- Git暂存区逐文件字节/散列与清单全部一致，允许CRLF的空白检查通过。原始快照保持原字节；未为了行尾格式改写证据。
- 最终收据提交SHA由发布后的远端回读提供；中间阶段提交不能替代此完整载荷（仓库通用忽略规则中的JSON/runs快照已在载荷提交强制纳入）。
