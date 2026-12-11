# Phase 0 V2 · 3 号验收任务书 · 冻结交接与 B 方案边界

## 当前交付

**Phase 0 V2 数据已发布 `ready_with_gaps`。** 工程基线是 [`agent3/phase0-v2-adapt@538c32b`](https://github.com/Misttyi/Minecraft_Agent/blob/538c32b6dabef2ea7d7caf9bb61d8d667926e5a8/handoff/phase0_v2_delivery.md)，上游为课程 v1.2.0 `3add573`。2 号反向审阅、旧新数据对齐、复标和派生包复验已记录。训练 **12,832 行 / 44 世界**，验证 **5,454 行 / 28 世界**。支持表有 28 个训练配对，其中 27 个双侧有样本。`runs/demo/phase0_v2/` 冻结包 SHA-256 为 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。[复验日志](https://github.com/Misttyi/Minecraft_Agent/blob/538c32b6dabef2ea7d7caf9bb61d8d667926e5a8/runs/bc/phase0_manager_v2/release_validation.log) · [阶段支持表](https://github.com/Misttyi/Minecraft_Agent/blob/538c32b6dabef2ea7d7caf9bb61d8d667926e5a8/runs/bc/phase0_manager_v2/support.csv)

冻结的 Phase 0 dispatch 仍是 `bc_pairs=[]`、`hunt_windows=[]`。这是数据验收时的运行配置。Phase 1 使用自己的候选 dispatch，按下文一次生成双侧支持的开放集合；Phase 0 的包、索引、原件和 dispatch 都保留以便复现。

## 本轮验收范围

- **沿用已签收数据。** 原验收允许有前态依据的局部技能窗。未中断链、恢复链、局部成功保持原统计口径。世界隔离、`(path,row)` 时序、前掩码、信息隔离和原始散列继续是硬门槛。使用现有 [V1/V2 复标与迁移记录](https://github.com/Misttyi/Minecraft_Agent/blob/538c32b6dabef2ea7d7caf9bb61d8d667926e5a8/handoff/phase0_v2_delivery.md)。新增补采、回放重标和原始负载全量审计本轮均为零。工程入口或取得的数据版本不一致时，只复验实际受影响的输入。
- **B 方案约束。** Phase 1 默认 `detector=None`。Manager 以标准状态、库存、主手、饥饿、时间、自身位置和已执行宏动作的历史选择目标与安全回退，BC 从标准前 POV 选择搜索、接近和技能动作。Manager 保留未知的目标、距离、命中、离水或封顶状态。旧“需要独立生产视觉识别才能开放”改为验证**这条运行路径全程只使用标准观测，且合法、有界、可被危险与黄昏抢占**。证据不足的低饱食狩猎可以作为限时试跑。
- **条件兼容。** 保留原细粒度 `(skill_id, phase_id)` 与源标注。若接线用粗粒度条件，Phase 1 额外冻结派生词表、从受支持源行到目标的映射、动作掩码及实际训练/验证计数。源阶段零训练样本时仍走控制，或由控制转入已学习的粗目标；决策日志明确实际调用的条件。零样本条件不得直接调用模型。此派生配置单独绑定到冻结包 SHA-256。
- **采用两个阶段的检查。** 离线开训只需要消费冻结包，证明读取、标注、采样和 67 维/33 动作的 Conditional BC 可复现。联调、dispatch 开放、危险优先级和真实执行归 Phase 1 真机试跑前验收。每项技能的实机成功由综合试跑记录。

## 交给 Phase 1 的已有产物

| 路径 | 用途 |
| --- | --- |
| `handoff/phase0_v2_delivery.md` | 当前签收、覆盖限制、源提交和包 SHA-256 |
| `runs/demo/phase0_v2/` | `schema.json`、`package_manifest.json`、两侧清单、`trajectories.jsonl`、`windows.jsonl`、`annotations.jsonl` 与四键 NPZ |
| `runs/bc/phase0_manager_v2/` | 支持表、复验日志、旧 dispatch、狩猎尝试分箱与适配测试 |

Phase 1 在自己的工作分支复用已通过的 Phase 0 构建与复验记录。核对冻结包标识并在实际训练入口试读。若替换文件或改动兼容层，用现有 `python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2` 复验发布包；接线改动只重跑相关测试。 [3 号 Phase 1 任务书](../phase-1/agent-3.md)
