# Phase 2.1 · DAgger 链路修复交接（Agent 3 自修复）

- 基线：CBC1.1（`runs/bc/phase1_1_bc/conditional/bc.pt`）+ M1.2，均未修改。
- 起点：`agent3/phase2-dagger` `039ff9d6f508c9fbe3898cb74e2c3fb60dd35eb2`。
- 本阶段性质：离线代码修复。未启动真实 MineRL，未采集，未训练 DAgger1.1，未发布新权重，未修改 Agent 2 文件，未访问 muse-server。

## 1. 修复摘要

本阶段修复 DAgger1.0 暴露的四个 Agent 3 自身问题，全部通过离线单元测试/数据链路测试验证：

1. 专家查询与验证：新增集中式条件验证模块 `mc_rl/phase2_dagger/conditions.py`，为 `goal:gathering`、`gathering/harvest`、`gathering/pickup`、`goal:navigation`、`goal:shelter`、`recovery/restore_air`、`recovery/unstick` 实现独立严格验证；`combat/retreat` 明确标记为 `condition_out_of_scope`（等待 Agent 2 隐藏敌位审计）。
2. 条件语义：训练侧引入「条件分区」，`goal:gathering` 的定位/接近纠错只与冻结数据中的定位/接近子片混合，不再挤压 `chop` 收割子片。
3. 数据混合与选点：实现按条件/来源控制的混合，保留全部原始 BC 数据，限制单条纠错重复；选点以 CBC1.1 为硬基线，候选主目标分必须高于基线且通过保留线，否则 `keep_cbc1_1`。
4. 证据与审计：被拒查询持久化学生前态、特权摘要、教师意图、拒绝原因；重分类保留原始判定、理由与时间戳。

## 2. 验证分类（修复前 → 修复后）

修复前 `_validate()` 对非 `goal:gathering` 条件一律返回 `expert_unsupported`，把「未实现验证」「真实无目标」「学生已一致」「非法动作」混为一谈（审计中 976 次误归因）。修复后的拒绝原因分类：

| 原因 | 含义 |
| --- | --- |
| `no_disagreement` | 学生已选择同一宏，无需纠错 |
| `mask_illegal` | 专家动作在 course/effective mask 下非法 |
| `expert_unsupported` | 专家在该状态/条件下确实无法给出有效动作 |
| `condition_mismatch` | 专家动作与该条件的目标或可见目标方向不一致 |
| `public_evidence_missing` | 无特权观测或公开证据不足以支撑该纠错 |
| `condition_out_of_scope` | 该条件不在本轮采集范围（如 combat/retreat） |
| `executed_no_progress` | 已执行但未验证到真实进展，永不进训练集 |

## 3. 条件验证定义

所有验证都要求：专家动作是合法宏、mask 允许、与学生动作不同、特权观测存在。

- `goal:gathering`（定位/接近）：动作 ∈ 采集动作集；必须存在可达原木；转向/俯仰/前进方向与最近原木一致；`chop` 仅当射线命中原木/树叶或已在 2.4 格内。
- `gathering/harvest`：仅接受 `chop`，且射线命中或存在可达原木。
- `gathering/pickup`：当前特权观测不暴露原木掉落物（`nearest_drop` 仅肉类），如实返回 `expert_unsupported`。
- `goal:navigation`：仅接受移动/转向/镜头动作；需「可达原木的接近」或「stuck ≥ 2 的脱困」两类公开证据之一，否则 `public_evidence_missing`。
- `goal:shelter`：仅黄昏（`sun<0.5`）接受 `look_down` 选址；其余转向/前进仅在 stuck≥2 时接受，避免把挖井/封顶（Manager 规则）混入。
- `recovery/restore_air`：仅当 `air<290` 时接受恢复动作。
- `recovery/unstick`：仅当 `stuck≥2` 时接受恢复动作。
- `combat/retreat`：`condition_out_of_scope`，待 Agent 2 确认隐藏敌位可学习性后再决定是否纳入。

进展验证（执行后）：

- `chop`：原木入包增加。
- 转向：以「拦截时验证过的那个目标」为固定参照，误差缩小或已对准（不再用转向后可能变化的最近原木做比较）。
- 俯仰/回正：固定目标误差缩小或已对准。
- `forward`/`forward_jump`：水平位移 > 0.1。
- 恢复：气量恢复或位移/脱困。

## 4. 训练条件分区

冻结词汇不能新增条件 ID（否则破坏 CBC1.1 权重兼容），因此采用「训练时按来源子片分区」：

- DAgger `goal:gathering` + 非 chop → `goal:gathering/approach` 子片，只替换冻结数据里同属定位/接近的旧行。
- DAgger `goal:gathering` + chop → `goal:gathering/harvest` 子片。
- 冻结数据里 `gathering/harvest`（chop）行永远属于 harvest 子片，不被转向纠错替换。

`old_row_slice()` / `training_slice_for()` 在 `conditions.py` 中实现，`build_epoch()` 按子片替换旧行，保证收割桶不被转向信号稀释。

## 5. 数据混合与选点

- 混合可配置：`TRAIN_BUDGET["dagger_share"]=0.20`（按实际支持量截断）、`dagger_per_row_cap=2`、`dagger_per_world_share=0.5`。
- 旧数据仍从冻结 `draw_epoch` 抽取，完整保留；DAgger 行只替换同子片的旧行。
- 每轮记录 `source_counts`（old/dagger）与 `condition_counts`（各条件实际采样数），写入 epoch 报告的 `sampling` 字段。
- 选点：`choose_candidate()` 是纯函数，要求候选 `retained=True` 且 `primary_score > baseline_primary`；否则不写 `bc.pt`，`selection=keep_cbc1_1`。彻底消除「主目标分低于基线却被选中」的路径。

## 6. 证据持久化与重分类来源

- 每次查询（含被拒）落盘：`requested_skill/phase`、`actual_condition`、`state_before`、`priv_before`（logs/ray/entities/nearest_*）、教师 `intent`、`rejection_reason`、`course_mask`/`effective_mask`。
- 干预样本额外落盘：`state_after`、`priv_after`、`executed_action_name`、`first_pass_eligibility`。
- 重分类 `reclassify_unverified()` 对旧数据（缺 `nearest_log_before` 的用方向回退，有则用固定目标验证）重算，并记录 `first_pass_eligibility`、`reclassified_from`、`reclassify_reason`、`reclassified_at`，manifest 同步保留这些字段。

## 7. 测试结果

- `runs/bc/phase2_dagger/tests/`：33 个测试全部通过（含新增 18 个修复回归：验证分类 10、条件分区 4、选点 3、训练混合 1、重分类来源 1）。
- `runs/bc/phase1_2_manager/tests/`：9 个冻结测试全部通过。
- mock 采集冒烟：2 局 1100 刻，新分类 `executed_no_progress` 正常出现，未计入真实预算。
- 旧 DAgger1.0 数据在新逻辑下仍得到 27 条 eligible（2 个世界，8 条带完整重分类来源）。

关键回归用例：

- 976 次误拒场景 → `goal:navigation` 无目标返回 `public_evidence_missing`、`goal:shelter` 白天返回 `public_evidence_missing`、`combat/retreat` 返回 `condition_out_of_scope`，都不再是 `expert_unsupported`。
- 110 次正确 `no_disagreement` → 单独分类，不混入误拒。
- 27 条条件混杂 → `training_slice_for("goal:gathering","chop")` 与 `turn_right` 分属不同子片；`build_epoch` 证明收割行不被转向纠错替换。
- 候选主目标分低于基线被选中 → `choose_candidate` 返回 None（keep_cbc1_1）。

## 8. 修改文件

- `mc_rl/phase2_dagger/conditions.py`（新增）
- `mc_rl/phase2_dagger/collector.py`
- `mc_rl/phase2_dagger/aggregate.py`
- `mc_rl/phase2_dagger/train.py`
- `mc_rl/phase2_dagger/constants.py`
- `scripts/phase2_dagger.py`
- `runs/bc/phase2_dagger/tests/test_collector.py`
- `runs/bc/phase2_dagger/tests/test_fixes.py`（新增）
- `runs/bc/phase2_dagger/tests/test_train_mixing.py`（新增）

## 9. 冻结产物 SHA-256（未变）

- CBC1.1 权重 `runs/bc/phase1_1_bc/conditional/bc.pt`：`0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`
- M1.2 锁 `runs/bc/phase1_2_manager/lock.json`：`c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843`
- 教师文件 `mc_rl/phase2_dagger/teacher_controller.py`：`a545816430ecab8b65dcd9aa25b35e76b83d4488d04d0665a8de395c76265d24`

## 10. 仍需等待 Agent 2 的事项

1. `chop_toward` 的转向是否可由学生 POV 学习（特权网格 `priv["logs"]`）。
2. 原木掉落物拾取能力（`nearest_drop` 目前仅肉类）。
3. `combat/retreat` 隐藏敌位可学习性，决定是否解除 `condition_out_of_scope`。
4. 91032002 / 91032004 零纠错世界的树木可达性独立核实。
5. 专家内部记忆 `attempts/blacklist/no_progress` 是否引入不可学习的历史依赖。

在 Agent 2 完成前，不启动第二轮 DAgger 训练。
