# Phase 0 · 3 号交付与签收

> 3 号已完成最终数据签收。下文记录初次交付时的状态，当前结论、数据版本和实读证据见 [Phase 0 联合交付与验收](phase0_delivery.md)。

Survival Manager 高层规则、离线参考原型、静态场景与自动测试已交付。规则验收通过。Phase 0 联合状态为 **`blocked`**，2 号 Phase 0 真实样例和最终数据待签收，双方复核与 Phase 1 核心链路尚未验收。

| 项目 | 版本或结果 |
| --- | --- |
| 代码基线 | `new@aaad523ede37d2563994422809f26d04d2069fc8` |
| 任务与合同 | `docs/agent-task-plans@3d4dc8db199c0df548ec29d11053f675ae79b027`，`phase0.v1` |
| 执行分支与起点 | `agent3/phase0-manager-rules`，从 `3d4dc8d` 独立 checkout，开始时工作树干净。使用 `git log -1 --format=%H -- runs/bc/phase0_manager/reference.py` 查交付版本 |
| 规则验收 | 33 个场景、153 个决策边界，覆盖 9 个技能的 35 个合法阶段。36 项单测通过，0 失败 |
| 用量 | 真实启动 0，学生交互 0 决策 / 0 局，评测 0 局，计费调用 0，参数更新 0，支出 0。使用既有 Python 3.12.14 与 NumPy 2.3.5 |

开工核对了 `git rev-parse HEAD`、`git status --short --branch` 和 `git worktree list`。规则阈值从历史证据与实现约束选出后固化在配置中。空气连续两个边界 ≥295 仅解除缺氧状态，干地另判。持肉且日落将至时先备庇护，遮蔽后允许紧急进食。三格井深、库存扣减和遮天必须分别核对。视觉近距迎击默认关闭。

## 复现

在 checkout 根目录执行。前两个命令分别验收规则和复查冻结历史证据。测试中的长时间间隔是用于直接触达超时或晨昏边界的合成输入。日志保留命令、退出码和具体结果。

```bash
python -m unittest discover -s runs/bc/phase0_manager -p 'test_*.py' -v
python -m runs.bc.phase0_manager.check_history
python -m evidence.agent2.phase0.verify --root runs/demo/phase0_v1
```

- [规则与理由码](../runs/bc/phase0_manager/rules.md) · [阈值配置](../runs/bc/phase0_manager/config.json) · [规则原型](../runs/bc/phase0_manager/reference.py)
- [静态场景](../runs/bc/phase0_manager/cases.jsonl) · [自动验收](../runs/bc/phase0_manager/test_rules.py) · [测试日志](../runs/bc/phase0_manager/rules_test.log) · [数据试读日志](../runs/bc/phase0_manager/data_check.log)

## 历史数据实读

使用 NumPy 独立读了冻结的 `runs/demo/route3_dagger01_lessons` 全部 103 个入选 NPZ，校验索引和文件 SHA-256、世界隔离、61 维向量、33 项掩码、任务解码、动作前掩码和行数。原历史 `evidence.agent2.dagger01.verify` 入口尝试过，当前解释器缺少 PyTorch，退出码为 1，因此实际运行的是独立历史核验入口。日志含两个清单及索引 SHA-256。历史数据仅提供真实证据，Phase 0 逐行标注另由本轮交付提供。

| 历史清单 | 文件 | 动作 | 独立世界 | 清单 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| train | 65 | 10,900 | 26 | `c1405a5c06402b14395e4c462fdaf09df72f2bb9e40bc44b689e3b0a35e4aa28` |
| validation | 38 | 4,965 | 14 | `42dd1a2cfbe59e21d67e84a88adba6abdf8e2cc22a3bc29c80d2498a0b07058b` |

两条历史真实源轨迹逐行动作对齐。下列阶段关联依据共享合同复核，正式逐行标签有待 2 号发布。

- **3958 障碍放台**。原录制动作 69–71 对应切片 `[45,72)` 的行 24–26，在 1208–1232 刻依次制板（动作 15）、制棍（16）、制台（17）。原行 75 在 1256–1272 刻执行放台 19，库存仍为 1，属单次无进展，未计入切片。原行 78 在 1288–1304 刻再次执行放台 19，库存 1→0，保留在 `[76,79)` 的行 2。实际落台位置以教师回放证实。[2 号原始证据](../evidence/agent2/dagger01/README.md)
- **3972 水域恢复到采木**。整窗 `[0,16)` 的第 1 行即原动作 1，8–16 刻向前跳（2），空气 230→300，脚仍在水中。第 11 行 88–96 刻向前（1），空气已满且脚下转为固体，才可作离水证据。第 15 行 160–208 刻挥击（12），原木 0→1。此窗展示 `恢复呼吸 → 离水 → 采木` 的顺序。离水标签用回放的脚部/脚下字段判定，Manager 保持未知直到有标准画面支持。[2 号原始证据](../evidence/agent2/dagger01/README.md)

## Phase 0 签收登记

| 核验项 | 状态 |
| --- | --- |
| 2 号真实样例与跨技能标注 | 待签收。GitHub 建议分支 `agent2/phase0-demos` 查询返回未找到，本地 checkout 无 `runs/demo/phase0_v1` |
| 最终提交或包 SHA-256 | 待提供。Phase 0 的两份清单、三份索引和标注行实读均为 0 |
| `evidence.agent2.phase0.verify` | 已尝试，退出 1，缺少 `evidence.agent2.phase0` 模块 |
| 核心链路 | Phase 0 两侧的导航/采木、实制放台、拾肉、实际进食、真正离水、实际封顶与黄昏或夜间证据待核。狩猎与进食各至少两个训练世界待核 |
| 规则的交叉核对 | 等待 2 号复核阶段词表、可标注事件和离线证据边界。交接依据为同分支的 `rules.md`、`config.json` 和日志 |

收到资料后，以实际提交或归档 SHA-256 绑定两份清单，用合同的原版验证器和 `load_demos` 计数核对全部标注。逐行核对一个跨技能真实窗的 `row/step/tick/expert_action`、进展和失败或未知对照，再签收各核心链路。默认暂缓需要未验证 POV 的进攻、真实离水确认及其他依赖未覆盖数据的阶段，使用规则表中的限时搜索、呼吸恢复、撤离或庇护。联合状态以真实证据和双方签收为准，Phase 1 启动另行安排。
