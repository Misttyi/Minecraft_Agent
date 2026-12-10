# Phase 0 V2 真实补采包（执行中）

负责人原已确认 runtime 入口及 24 次启动/reset、48,000 次宏决策、8 小时、单实例上限；随后要求缩减剩余运行到 90 分钟以内。实际额度已降为总计 16 次启动/reset、32,000 次宏决策、从首次启动累计 12,662 秒、单实例，原计时和消耗均保留。采集截止为北京时间 2026-12-11 00:07，预留验收交付至 00:32。见 user_budget_reduction.json、registration.json 和预算变更历史。真实采集已经开始；当前包尚未关闭，不能把旧准备阶段的 package_manifest.json 当作最终散列。

`registration.json` 保存授权原文、额度和源码绑定；`live_accounting/ledger.json` 为总账。`progress.py` 只读报告实时额度和最后持久化边界。计划原件冻结保留，其 proposed 字段由登记覆盖，实际消耗以总账为准。失败、筛查和重试均扣账；学生训练与参数更新为零。

专用控制器修订只在采集间隙进行，保留前版注册、修订理由、测试、原始起始时钟及全部已用预算；每个世界保存当时 source_snapshot。runtime 监督入口、官方代码、观测和宏动作均不变。源码修订由 2 号在任务书授权范围维护，不冒充负责人逐版签字。

原始完整录制在 runs/demo/phase0_v2_supplement/raw。N 个动作使用 N+1 个边界；未完成动作和已返回子步骤保留。老师实体、射线、网格和血量属于诊断，teacher_only/uncertain/setup 不进入候选。candidates 是从原始动作按行物化的切片，train.txt/validation.txt 只列这些切片；最终准入、字段映射及接口冻结仍由 3 号负责。

`analyze.py` 生成事实事件、世界去重覆盖及缺口；`render_windows.py` 生成原始连续帧 HTML 回放。阶段意图不等于目标在 POV 可见，命中与吃下必须独立核对。旧牛猪证据见 legacy_hunt_index.jsonl，不冒计新版独立世界。

闭合采集后执行：

```text
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
```

最终清单对 evidence 和 runs 两个允许目录的文件按 repo 相对路径排序，UTF-8 JSON：sort_keys=true、ensure_ascii=false、separators=(',',':')、allow_nan=false；排除清单自身、pycache 和负载外 handoff 收据。残余 .tmp 原片也保留散列，不作为完整边界。旧准备阶段检查记录保留为历史。

Manager 反向签收见 manager_review.md：已审阅，对旧9000刻狩猎截止、旧肉类词表和进展判定用于 V2 有异议。运行结果、最终负载 SHA 和交接结论将在关闭采集后写入 handoff/agent2_phase0_v2.md。
