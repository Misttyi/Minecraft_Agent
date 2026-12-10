# Agent 2 · Phase 0 V2 执行中交接

2026-12-10（Asia/Shanghai）。负责人已确认 runtime 入口和 24 次启动/reset、48,000 次宏决策、8 小时、单实例额度。登记已提交 e750bc9，真实补采已开始。基线3add573，分支 agent2/phase0-v2-supplement，独立 checkout C:/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent。

当前仍在采集，尚无最终负载 SHA。旧 package_manifest.json 是历史准备包，不代表当前真实包。第一局原始证据已推送2f8ae24；第二局原件与第三版控制器已整理为下一检查点。两次失败启动均计账；修订记录保留原全局起始时钟和已用额度，逐局 source_snapshot 保留当时源码。runtime/官方定义/计划及预算未改。最新实际消耗见 evidence/agent2/phase0_v2_supplement/live_accounting/ledger.json；已完成局汇总见 budget.json。

第三版控制器复用冻结2f82e0e旧老师的陆地路径、沿岸恢复和跑跳路径，更新五动物/十肉支持，避免仅因低于出生点误判危险。真实第三局已自然制成木剑并正常跑跳，尚待自然 food<=15 且无肉的完整狩猎证据。mock、诊断与真实证据分别保存，不将公开扫描之外的隐藏坐标动作当成学生可学标签。

Manager ae1911ddc8b14e4c5551777c4812644acf266bb7：已审阅 / 对直接用于V2有异议。旧36测试通过；9000刻狩猎截止、旧肉类词表及兔肉装备进展问题已复现，具体见 evidence/agent2/phase0_v2_supplement/manager_review.md。3号仍是训练接口映射、掩码重算、准入与冻结的唯一编辑者。

候选train/validation清单只包含物化的合格行切片；完整混合原录制和teacher_only诊断另存。最终将关闭账本，统计世界去重覆盖、吃下/命中/入包事实与缺口，生成连续回放、全量散列，并运行任务书要求的 verify 命令后交付。当前不可宣称V2覆盖完成或最终验收通过。
