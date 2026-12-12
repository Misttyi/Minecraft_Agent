# Phase 2 · Agent 2 专家能力审计与定向补采任务书

## 1. 目标与范围

执行人是 2 号 Agent，负责其自有专家代码的能力审计与最小规模定向补采。本阶段只产出审计结论、能力矩阵、特权信息对照表和（仅在确有缺口时的）补采数据，不重新设计专家，不进行大范围普通示范采集。

审计结果直接服务于 Agent 3 的第二轮 DAgger 数据准入判断。最终目标不是增加示范数量，而是证明：每条将要进入训练集的纠错都对应一个真实的学生失败前态，并且专家给出的纠正动作既正确、又能被学生从现有 POV/vec/mask/condition 输入中学习。

本任务书只要求 Agent 2 审计自己负责的专家，**不要求**它：

- 修改 Agent 3 的采集链路、训练方法或选点规则；
- 修复 Manager（M1.2）的任务调度、无进展检测或退出机制；
- 重新设计专家策略；
- 无目标地补充大量普通砍树、导航、合成示范。

## 2. 基线、冻结输入与证据

当前正式保留组合：CBC1.1 + M1.2，不晋级 DAgger1.0。

必须读取的 Agent 3 审计报告及其证据（分支 `agent3/phase2-dagger`）：

- 报告：`handoff/phase2_dagger_pipeline_learnability_audit.md`，提交 `0ef296d9704e8e74e5378af7849ee56f3c5cc839`。
- 第一次 DAgger 提交：`e13a777e83ed9941a15b00ec1ee5b362534d60c1`。
- 逐局查询与拒绝：`runs/bc/phase2_dagger/round_01/collection/seed_*.queries.jsonl.gz`（1528 条查询，含 `actual_condition`、`query.intent`、`rejection_reason`）。
- 已执行干预：`runs/bc/phase2_dagger/round_01/collection/seed_*.interventions.jsonl.gz`（30 条）。
- 最终聚合与准入：`runs/bc/phase2_dagger/round_01/data/manifest.json`（27 条 eligible）、`aggregate_report.json`。
- 成对评测：`runs/bc/phase2_dagger/round_01/eval/minerl/pair_*.json`、`paired_summary.json`。
- 干预样本特权摘要：`runs/bc/phase2_dagger/round_01/teacher_diagnostics/seed_*.diagnostics.jsonl.gz`（仅世界 3、4）。

Agent 2 需要审计的专家代码：

- 仓库分支 `agent2/phase0-v2-supplement`，提交 `1f39de9b8449d0ad011ceedf4ce53141da6719c0`。
- 文件：`evidence/agent2/phase0_v2_supplement/controller.py`（`Expert` 与 `SupplementTeacher`）。
- 特权观测定义：`mc_rl/privileged.py`（`extract`、`summarize_privileged`、`make_privileged_env`）。

## 3. 第一阶段审计结论的转交

以下 5 项是 Phase 2.1 报告中标记为 `pending_agent2_audit` 的项，交由 Agent 2 核实。其余 `confirmed_agent3_issue` 与 `likely_agent3_issue`（采集链路验证、条件语义、训练混合、选点/保留线、证据持久化）**全部由 Agent 3 自己修复，不交给 Agent 2**。

## 4. 五个核心审计问题

审计收敛到以下五项，优先级从高到低。每项必须给出「学生是否可学习」的明确结论和证据，不得只复述代码。

| 优先级 | 审计对象 | 核心问题 | 代码位置（controller.py） |
| --- | --- | --- | --- |
| P0 | `chop_toward` | 它的转向方向是否真正依据 POV 可见的树干，而不是只依据特权方块网格 `priv["logs"]`？当树干在 POV 里不可见时，它给出的 turn/forward 是否属于不可学习？ | `chop_toward`（约 377 行）及其调用的 `_turn_towards`、`_pitch_towards`、`_blocks` |
| P0 | `nearest_drop` | 专家是否能识别并拾取**原木掉落物**，而不只是肉类掉落？`mc_rl/privileged.py` 的 `nearest_drop` 目前只归纳 `MEAT_DROPS`，需要确认原木掉落物是否被实体表编码、能否给出可公开解释的拾取动作。 | `privileged.py` `summarize_privileged`（约 81–100 行）、`Expert.act` 的 wood/craft 分支 |
| P0 | `combat/retreat` | 专家判断威胁方向是否依赖隐藏敌人精确坐标（`priv["entities"]`）？若是，转向敌方/逃跑的动作是否可从学生 POV 学习？ | `SupplementTeacher.act`（约 1522 行）的 enemies 分支、`Expert.combat`（约 1065 行） |
| P1 | 夜间撤退与脱困 | 针对 `91031611` 的夜间死亡案例：专家在公开观测下能否判断威胁方向、选择有效撤退、避开障碍、在无位移时改策略，并确认脱离？ | `combat`、`fight`、`go_home`、`_hazard_ahead` |
| P1 | 专家内部记忆 | `self.attempts` / `self.blacklist` / `self.no_progress` / `self.chops` 是否使动作依赖历史状态？如果同一公开前态在记忆不同时给出不同动作，该输出不可作为单帧 DAgger 标签。 | `chop_toward`（约 377–449 行）、`Expert.reset`（约 83 行） |

对每一项，报告必须回答：

1. 专家动作依赖哪些信息（对照第 6 节的信息表）；
2. 该信息学生是否可见；
3. 如果不可见，该动作能否改用学生可见信息完成；
4. 该动作是否适合作为 DAgger 标签；
5. 若不适合，是否需要修复专家，以及修复建议。

## 5. 零纠错世界独立核实（91032002、91032004）

这两个世界在 DAgger1.0 中 0 干预。Phase 2.1 报告基于「学生全程原木计数为 0」判定为木荒，但被拒查询没有归档特权网格。Agent 2 必须独立核实以下四点：

1. 这两个世界里学生探索路径附近是否确实存在可达树木（用世界回放或特权网格证据）；
2. 专家在那些前态下能否通过自己的观测发现树木；
3. 专家给出的 `forward` / `turn_right_big` 是「有目标的搜索」，还是「无目标的游走」；
4. 这类动作是否应当作为 DAgger 正标签。

结论直接决定下一轮是否继续使用这两个种子，以及「无目标游走」是否应被明确排除在标签之外。

## 6. 专家特权信息审计表

Agent 2 必须沿真实调用链审计 `SupplementTeacher` 及其辅助函数，填写并给出证据，不得只看变量名。

| 信息 | 专家是否使用 | 学生是否可见 | 依据与说明 |
| --- | --- | --- | --- |
| POV 像素 | 审计 | 是 | 学生输入含 64×64×3 POV |
| 67 维 vec | 审计 | 是 | 学生输入含 67 维向量 |
| 实体精确坐标（`priv["entities"]`） | 审计 | 核实 | 影响 hunt/combat/retreat |
| 射线结果（`priv["ray"]`） | 审计 | 核实 | 部分可由 POV 推断 |
| 方块网格（`priv["grid"]` / `priv["logs"]`） | 审计 | 核实 | 影响 chop_toward/approach |
| 内部目标记忆（attempts/blacklist/no_progress/target） | 审计 | 核实 | 历史依赖风险 |
| 完整环境状态（state 全量字段） | 审计 | 核实 | 学生只拿到缩放后的 vec |
| 其他隐藏信息 | 审计 | 核实 | 逐项列出 |

## 7. 能力结论与处理规则

对下表的每个能力，必须给出六选一的结论：`复用现有数据即可` / `必须修复专家` / `需要最小规模补采` / `专家无法有效处理` / `证据不足，先做小规模验证` / `不属于 Agent 2 工作范围`。不得强制每个能力都补采。

| 能力 | 希望解决的问题 | 初步判断（待 Agent 2 用证据确认或推翻） |
| --- | --- | --- |
| 采集接近与重新定位 | 空挥、方向错误、目标丢失 | P0 审计后决定；DAgger1.0 已有 27 条 turn/forward |
| 掉落物拾取 | 找到掉落物、移动拾取、确认入包 | `nearest_drop` 仅肉类，大概率需修复或判无法处理 |
| 战斗撤退 | 根据可见威胁有效脱离 | `combat/retreat` 疑依赖隐藏敌位，需 P0 审计 |
| 受限地形导航/脱困 | 更换方向和移动方式，摆脱无效循环 | 多数属 Manager 职责，仅审计专家动作可学习性，不补采 |
| 庇护选址衔接 | 选址、移动、挖掘、封顶连续执行 | 证据不足，且 M1.2 已稳定执行挖井封顶，本轮不补采 |

## 8. 必要补采的执行规范

只有满足「专家能力已被审计确认」且「确实缺少可用的纠错数据」两个条件，才安排补采。每项补采必须逐条写明：

1. 对应的真实失败案例（种子、tick、前态证据）；
2. 学生失败前态（POV/vec/mask/condition 的说明）；
3. 专家可使用的学生可见信息；
4. 需要执行的纠正动作；
5. 真实进展的确认标准；
6. 有效样本的接收条件；
7. 最大尝试次数；
8. 停止条件。

优先复用：Phase 0 原始专家示范、DAgger1.0 的 27 条有效纠错、历史专家回放、其他可验证数据。补采数量由实际缺口决定，不设为了完成任务的固定样本数。所有真实交互必须先核对项目总预算和授权余额，无明确授权不得启动。

## 9. 执行阶段

按顺序执行，每阶段有独立交付、验收条件和停止条件。

### 阶段 1：专家代码审计

- 交付：能力矩阵、特权信息对照表、五个核心问题的逐项结论。
- 验收：每个 P0/P1 问题都有代码位置 + 证据 + 结论；信息表每行都有依据。
- 停止条件：发现专家能力与公开观测存在不可调和的依赖时，记录缺口并停止该能力的补采规划。

### 阶段 2：历史数据复核

- 交付：已有数据复用清单与缺口清单。
- 验收：明确哪些历史样本可复用、哪些能力确实缺纠错数据、哪些样本应排除（如无目标游走）。
- 停止条件：无。

### 阶段 3：专家策略修复

- 交付：仅对经证据确认的专家能力缺陷做最小修复，附修复说明与回归。
- 验收：修复不改变已有能力，修复点有对应测试或回放证据。
- 停止条件：修复会破坏冻结能力或引入新特权依赖时，记录并停止。

### 阶段 4：小规模有效性验证

- 交付：专家在学生真实失败前态上能否给出有效纠正的验证结果。
- 验收：每项验证有前态、专家动作、公开证据、进展判定的完整记录。
- 停止条件：连续无法给出可验证纠正，停止该能力，不进入补采。

### 阶段 5：必要定向补采

- 交付：最小规模、可追溯的纠错数据及清单。
- 验收：每条数据符合第 8 节 8 要素，且与学生可见输入一致。
- 停止条件：预算余额无法核实，或数据质量无法保证时，立即停止。

## 10. 交付与 GitHub 发布

正式任务书：`docs/agent-task-plans/phase-2/agent-2-expert-audit-and-targeted-data.md`（即本文件）。

Agent 2 的产出必须提交到其执行分支并推送，回读核验后提供准确提交 SHA。报告需引用 Agent 3 审计报告 `handoff/phase2_dagger_pipeline_learnability_audit.md` 及本任务书列出的证据文件。

## 11. 后续衔接（Agent 3 验收要求）

Agent 2 完成后，Agent 3 将：

- 验收新增专家数据的前态、标签、掩码与条件；
- 复用原始 CBC1.1 数据，限制单条纠错重复使用；
- 针对真实失败开展 Conditional BC 微调；
- 使用独立世界做真实 MineRL 评测；
- 判断是否真正改善，而不是只看离线准确率。

在 Agent 2 完成之前，不得启动第二轮正式 DAgger 训练。

## 12. 明确不属于 Agent 2 的职责

以下全部属于 Agent 3，Agent 2 不得越权修改：

- `_validate()` 的可选技能验证实现；
- `goal:gathering` 条件拆分；
- 教师意图与动作标签的一致性判定；
- `forward` 接受角度阈值（45°）；
- DAgger 样本混合比例与重复次数；
- Epoch 选点与保留线；
- 查询证据及重分类记录的持久化。

上述条目在 Agent 3 的下一轮修改中处理，Agent 2 只负责专家能力本身。
