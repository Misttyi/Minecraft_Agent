# Phase 0 V2 开跑前准备包

**状态：新增真实录制入口已实现并通过 mock；待负责人登记确认。真实补采尚未启动，不能验收为 V2 完成包。**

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

返回 preparation_verified_live_blocked 表示准备检查通过，不代表真实采集或训练准入通过。校验器目前刻意要求真实清单为空；它不是可接收真实完整包的最终接口。runtime/controller/live_io 已实现并通过 Windows 和 WSL 的 mock 验收。入口提案见 entrypoint_proposal.json，负责人确认并登记实际额度后才能真实录制；随后逐行初标及扩展真实包检查，最终准入由 3 号负责。

整包 SHA 按 `package_manifest.json` 的路径排序记录作 UTF-8 JSON 规范化生成：sort_keys=true, ensure_ascii=false, separators=(',',':'), allow_nan=false。清单自身排除。包负载是本 evidence 目录和 runs/demo/phase0_v2_supplement 两棵目录，handoff 是外部收据，避免把自身提交号/散列循环写进负载。原始文件也各自记录字节数及 SHA-256。

重放旧测试需设置 PHASE0_BASELINE_ROOT 为 manager_source 的绝对路径。不要重跑 mock 到同一目录；现有录制不可覆盖。`record --kind minerl` 是拒绝启动测试入口，不是可开采的控制器。

新增：`runtime.py` 监督进程及预算账本，`controller.py` 专用老师，`live_io.py` 原始边界/子步骤落盘，`test_runtime.py` 13 项测试，`runtime_mock/` 诊断原件。运行 `python -B -m unittest evidence.agent2.phase0_v2_supplement.test_runtime -v` 会创建新的、单列的 mock 证据，使包清单需要重建；只读复验请使用 verify 命令。
