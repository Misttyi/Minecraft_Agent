# Agent 2 · Phase 0 V2 执行中交接

2026-12-10（Asia/Shanghai），本文件是中途检查点，最终包尚未关闭。已获负责人确认并登记runtime和24次启动/reset、48,000宏、8小时、单实例上限。实际代码和原件已推送至cbd85c25443bf78f52a6c783fc457f06ae189ea1；远端已回读确认。

当前6次启动，前5局已关闭并通过逐行原始对齐检查；第6局运行中。前5局共扣4,656宏，完成4,653宏，3个未完成调度照扣并保留。前5局累计真实进食6次，完整低饱食链训练0/目标2、验证1/目标1。猪和鸡的新版命中、对应肉入包及生肉吃下已确认；鸡的命中后发生近敌抢占，恢复后拾取，单列连续窗口，不放宽为未中断完整链。训练和验证已有真实下挖/封顶尝试与材料事件。羊、兔、熟肉和训练侧完整链仍缺。新鲜消耗以本地 live_accounting/ledger.json 为准，已推送 progress_checkpoint_05_closed.json 是第五局结束快照。

验证成功窗口：raw/003_720102/actions.npz动作[640,677)，回放从边界639开始；命中与入包同在676行，两个事实事件、一个strike主标签，独立pickup标签0。677装备猪肉，678实际进食，food14->17。手动连续帧复核见manual_chain_reviews.jsonl，遮挡/换目标已说明，隐藏几何行动仍teacher_only。可打开 evidence/agent2/phase0_v2_supplement/replays/validation_low_food_success.html。

训练鸡窗口：raw/005_720104，连续边界935..980；963同对象鸡血量4->0，965抢占，969重新find，977鸡肉入包，978装备，979吃下，food14->16。这个恢复窗口不进入完整链成功分子。独立拾取标签和实际入包分别统计。其后打空、再次进食和下挖封顶也完整保留。

第一、二局无有效低饱食进展，第四局溺亡；失败不隐藏。录制专用控制器的修订仅发生于局间，保留旧注册、原因、测试及逐局source_snapshot，总账起始时钟与额度不变。revision4只做诊断，当前实际revision5已结合缺氧上浮和小动物瞄准修正，通过8项检查与32/33 mock；其启动登记为cbd85c2，测试源码提交5475e46。原runtime/官方定义/计划未改。

旧Manager ae1911ddc8b14e4c5551777c4812644acf266bb7反向签收：**已审阅 / 对直接用于V2有异议**。原36测试通过；9000刻狩猎截止、旧肉类词表和兔肉装备进展问题已复现，见evidence/agent2/phase0_v2_supplement/manager_review.md。3号仍是V2训练接口、字段映射、掩码重算、准入和冻结的唯一编辑者。候选清单只列物化合格行，混合原件及特权诊断另存，未声称学生整链准入。

最终仍需：结束补采、更新两个覆盖矩阵与缺口、复核代表性成功/失败/不可判定回放、核对所有源码提交及原件散列、运行指定verify命令、生成最终package_manifest并填写最终负载提交/SHA。当前旧package_manifest是历史准备包，不能用于当前真实包。达到任一预算上限即停止采集，按任务书交已通过部分及缺口。

基线3add573f62ec1aad576012ef38c02cc73bac0edb；分支agent2/phase0-v2-supplement；独立checkout C:/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent。可写范围仅两个任务书目录及本handoff。学生训练和参数更新始终为0。
