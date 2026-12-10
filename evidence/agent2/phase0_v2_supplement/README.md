# Phase 0 V2 开跑前准备包

**状态：准备检查通过，真实补采尚未启动，不能验收为 V2 完成包。**

- `task_book.md`：任务书快照；`provenance.json`：基线/任务书/Manager/旧包提交。
- `manager_review.md`：反向签收及两项已复现的不兼容；`manager_source/` 保留原件。
- `entrypoint_review.md`：官方生存入口 TODO、教师证据边界、当前 mock 入口的能力与未完成项。
- `registration.json`：负责人入口与实际预算未登记；`budget.json` 和空 `attempts.jsonl`：真实消耗为 0。
- `collection_protocol.md` 和 runs 下的 `collection_plan.jsonl`：24 世界预排程，尚未授权冻结。
- `mock/`：8 动作、9 边界的纯诊断回放；`diagnostic_windows.jsonl` 定位。十肉 fixture 不是采集证据。
- `hunt_coverage.csv`、`meal_coverage.csv`、`gaps.json`：实际分母和覆盖均为 0，缺口保留。
- `commands.json` 和各日志：执行命令/退出码。标准复验命令见下。

从 repo 根运行：

```text
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
```

返回 preparation_verified_live_blocked 表示准备检查通过，不代表真实采集或训练准入通过。校验器目前刻意要求真实清单为空；它不是可接收真实完整包的最终接口。真实入口及实际额度确认后，再完成获准控制器和全局预算的 mock 验收、真实录制、逐行初标及相应校验扩展，最终准入由 3 号负责。

整包 SHA 按 `package_manifest.json` 的路径排序记录作 UTF-8 JSON 规范化生成：sort_keys=true, ensure_ascii=false, separators=(',',':'), allow_nan=false。清单自身排除。包负载是本 evidence 目录和 runs/demo/phase0_v2_supplement 两棵目录，handoff 是外部收据，避免把自身提交号/散列循环写进负载。原始文件也各自记录字节数及 SHA-256。

重放旧测试需设置 PHASE0_BASELINE_ROOT 为 manager_source 的绝对路径。不要重跑 mock 到同一目录；现有录制不可覆盖。`record --kind minerl` 是拒绝启动测试入口，不是可开采的控制器。
