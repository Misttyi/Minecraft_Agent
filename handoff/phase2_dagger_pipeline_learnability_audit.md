# Phase 2.1 · DAgger 链路与学生可学习性审计（Agent 3 自审）

- 审计范围：Agent 3 自己的采集链路、数据处理、训练与评估流程。
- 审计对象：分支 `agent3/phase2-dagger`，提交 `e13a777e83ed9941a15b00ec1ee5b362534d60c1`。
- 冻结基线：CBC1.1（`runs/bc/phase1_1_bc/conditional/bc.pt`）+ M1.2。
- 审计性质：只读。未修改 CBC1.1 / M1.2 / DAgger1.0，未训练，未启动 MineRL，未补采，未改预算。
- 证据根目录：`runs/bc/phase2_dagger/round_01/`。
- 复现脚本（本地只读，未入库）：`runs/bc/phase2_dagger/_audit_analysis.py`、`_audit_analysis2.py`。

---

## 1. 审计摘要

DAgger1.0 退化不是「样本太少」一个原因，而是采集链路、训练条件与选点规则三处叠加的系统性问题。最直接的三条证据：

1. 约 64% 的专家查询被结构性浪费。全部 1528 次真实查询里，1086 次落在可选技能条件（goal:navigation 904、goal:shelter 168、recovery/restore_air 14）。其中 110 次 goal:navigation 是「教师与学生一致」的 no_disagreement，属于正确判定；其余 794+168+14=976 次因采集器 `_validate()` 只实现了 `goal:gathering` 验证、其余条件一律返回 `expert_unsupported`，导致战斗撤退、导航恢复、庇护选址这三类纠错从代码上就不可能被接受。
2. 27 条纠错全部是 `goal:gathering` 的「转向/前进」，并且与冻结训练数据里 `goal:gathering` 粗条件下含有的「砍树 chop」共用同一条件 ID 36。微调把这 27 条「转向」信号混进同时含约 250 条 chop 的粗条件桶，直接挤压 chop。真机里候选在 goal:gathering 下 chop 占比 0.209→0.132、forward 0.363→0.176、forward_jump 0.215→0.461，这正是候选落水死亡的行为来源（91032104 有 477 次 recovery/leave_water）。
3. 选点规则与主目标冲突。唯一提升 approach/pickup 的是 epoch 2（0.097 > 基线 0.073），但它把粗收割从 314/388 打到 296/388、越过保留线被否决；最终选出的 epoch 1 主目标分 0.062 反而低于 CBC1.1 基线 0.073。

结论：本轮失败根因是 Agent 3 自己的三个 confirmed_agent3_issue——可选技能验证未实现、训练条件与冻结粗条件语义纠缠、选点/保留线冲突。不应「多采一点」了事，而要先修链路和条件语义。

---

## 2. 数据采集全链路统计

真实采集 4 个有效世界（91032001–91032004）。两次作废启动：`_nearest_log`/`_target_angles` 把 `privileged.extract()` 返回的相对玩家坐标当成绝对坐标，导致过滤永不为真、两局 0 干预。修复后重跑，作废启动未进入最终 4 局统计，只占用 2 次启动额度（账本 6 次启动、其中 4 次有效）。

| 环节 | 数量 | 证据 |
| --- | ---: | --- |
| 学生实际访问的失败状态（source=bc 且 actual_condition 在目标集合） | 2499 | 各局 receipt in_scope_boundaries |
| 专家实际查询次数（写入 query 记录） | 1528 | *.queries.jsonl.gz 行数 |
| 专家成功返回动作名 | 1528 | 所有 query 都含非空 expert_action_name |
| 动作名到宏索引映射成功 | 1528 | 全部为合法宏名 |
| Mask 非法 / 合法 | 0 / 1528 | rejection_reason=mask 计数为 0 |
| 专家动作实际执行 | 30 | *.interventions.jsonl.gz 行数 |
| 进展判断成功 / 失败 | 27 / 3 | success=true 27，outcome_unverified 3 |
| 样本接受 / 拒绝 | 27 / 1501 | 聚合后 eligible 27 |
| 去重后进入训练集 | 27 | data/manifest.json count=27 |

按 actual_condition × 拒绝原因的完整拆解（1528 条查询）：

| 条件 | accepted | no_disagreement | condition | expert_unsupported |
| --- | ---: | ---: | ---: | ---: |
| goal:gathering（主目标） | 30 | 36 | 49 | 327 |
| goal:navigation（可选） | 0 | 110 | 0 | 794 |
| goal:shelter（可选） | 0 | 0 | 0 | 168 |
| recovery/restore_air（可选） | 0 | 0 | 0 | 14 |

关键结论：expert_unsupported 合计 1303，但其中 794+168+14=976 次是「可选技能条件未实现验证」，只有 327 次是主目标下「当前帧无可达原木」的真实验证结果。此前把 1303 全归因于专家不支持是误归因。

---

## 3. 两个零纠错世界的原因

世界 91032002、91032004 均为 0 干预：

- 91032002：443 次查询，state_before.log 全程最大值为 0（学生整局没拿到一块原木）。88 次教师 intent=gathering，动作几乎全是 forward(52) / turn_right_big(31) / look_level(4)——这是 chop_toward 在「没有可见树干」时的搜索/游走回退，不是「转向可见目标」。
- 91032004：356 次查询，state_before.log 全程最大值为 0。74 次 intent=gathering 里 forward 占 69——同样是盲目前行的搜索动作，没有可验证目标。

所以这两个世界的真实原因是：学生在整局探索路径上从未遇到可达原木（状态里原木计数恒为 0），专家给不出「对准具体树干」的纠错，只能给「继续找」的游走动作，而这类动作没有可验证进展、被正确拒绝。这是世界内容/出生点问题，不是采集 Bug。

证据缺口（必须标注）：expert_unsupported 判定来自采集器内存里的 `_nearest_log()`（检查特权网格里是否有相对高度 -0.5..3.6 的 log）。采集器只持久化了干预样本的特权摘要，没有持久化被拒查询的 priv_grid/logs，因此「当时确实没有可达原木」无法从归档独立复核。下一轮必须给每次查询都落一份特权证据。

---

## 4. 样本映射、过滤与聚合审计

- 映射：专家返回宏名到 MACRO_INDEX[name] 再到宏索引，全程无映射错误；30 次执行全部记录在案，无「执行但丢记录」。
- 掩码：0 次 mask 拒绝。原因是专家只提出移动/镜头类动作（turn/forward/chop），这些几乎永远合法，mask 检查实际上从未被真正触发。
- 查询时机：查询在冻结路由已选定学生宏之后、宏展开进队列之前插入，影子模式测试已证明纯学生路径与冻结 CBC1.1+M1.2 逐宏一致，无「先执行学生首刻再询问」问题。
- 进展判断与选后重分类：30 次执行，原始判定 19 次 eligible、11 次 outcome_unverified。世界 1/2 用严格版验证（转向后 |dyaw|<8°），世界 3/4 用改进版（对准误差缩小或已对准），同一实验内口径不一致。聚合阶段用 reclassify_unverified() 把 8 条 outcome_unverified 升级为 eligible（依据 yaw/pitch 朝已验证方向移动，逐条核对方向全部正确），但该升级只写进聚合清单、未回写原始证据，27 条里 8 条的 eligible 来源在归档中不可追溯。
- 最终 27 条 = 19 条原始 eligible + 8 条重分类；去重后仍 27（无重复）。
- 动作语义：27 条里教师 intent.skill_id 为 gathering 的只有 11 条，navigation 的有 16 条。近半数「gathering 纠错」其实是教师处于导航意图时给出的 forward/turn，被采集器按「动作属于采集动作集 + 存在可达原木」硬归到 goal:gathering。动作本身朝向原木（角度阈值 45° 偏宽），但标签语义与教师真实意图不一致，属于 likely_agent3_issue。

---

## 5. 学生可学习性分析

- 前态与标签对应：27 条样本的 POV/vec 均来自学生实际访问的宏边界前态（在替换前捕获），标签为实际执行的专家宏索引，且都满足 effective_mask。前态 SHA 两两不同，无错位证据。
- 标签质量：27 条两两 vec 欧氏距离最小 0.53、POV 平均绝对差 42/255，无「相似观测对应相反动作」的冲突对（阈值 0.35 下 0 冲突）。但动作多样性极窄：turn_right_big 7、turn_right 6、turn_left_big 9、turn_left 3、forward 2，全部是「对准/接近」类，没有 chop、拾取、后退/撤退。
- 样本多样性：27 条覆盖 27 个互不相同的状态（vec 距离分散），不集中少数近邻；但都是同一场景（goal:gathering 下离树干较近、需转向/前进），缺收割、拾取、撤退、选址等困难状态。
- 观测表达能力：学生输入仍是冻结 CBC1.1 的 64×64 POV + 67 维 vec + 33 维 mask + 条件 ID。冻结模型本就能在该输入上学到转向/前进/砍（离线 approach 17/134、harvest 314/388），说明输入对「转向对准树干」有一定表达力，但接近本身很难。专家动作是否只依赖当前帧 POV 可辨识的信息，属于 Agent 2 审计范畴，标记 pending_agent2_audit。
- 最关键结论：27 条样本全部带条件 goal:gathering(id=36)。而冻结训练数据里 goal:gathering 粗条件桶既含「定位/接近」的 turn/forward，也含「收割」的 chop（每轮约 250 条）。给同一条件喂 27 条「转向」纠错，就是在和同条件下的「砍」抢概率——这不是样本对之间的标签冲突，而是标签与冻结条件分布之间的冲突。

---

## 6. DAgger1.0 训练退化分析

- 原始数据是否完整：完整。FrozenData 重新加载冻结 Phase 0 包，SHA 核验通过，旧数据只读。
- 混合方式：每 epoch 4094 行 = 旧数据 4069（Phase 1.1 B draw_epoch 前 4069 行，技能分层/cap 保留）+ DAgger 25 行（27 条里按每世界不超过新样本一半抽 25）。DAgger 占比 25/4094 约 0.6%，信号被严重稀释。
- 重复次数：每条纠错每 epoch 至多 2 次，实际约 1 次/epoch，无过度重复。问题是占比过低，不是重复过高。
- 各 epoch（来自 epoch_*.pt 报告）：

| epoch | updates | train_nll | 主目标分 | 粗收割(基线314) | 细收割(基线379) | retained |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 32 | 1.1185 | 0.0624（< 基线 0.0731） | 323 | 382 | true |
| 2 | 64 | 1.1141 | 0.0972 | 296（-18） | 376（-3） | false |
| 3 | 96 | 1.1191 | 0.0796 | 303（-11） | 379 | false |

- 损失变化：train_nll 几乎不动（1.118→1.114→1.119），因为损失由 99.4% 旧数据主导，无法反映 DAgger 信号——典型的「损失平坦但策略大漂移」（argmax 边界处微小 logit 变化放大成动作分布巨变）。
- 验证指标下降：epoch 1 的 approach 0.112 / pickup 0.013 均低于基线（0.127 / 0.019）；epoch 2 提升到 0.149 / 0.045，却把粗收割打到 296。
- Epoch 1 为什么被选中：因为它是唯一通过保留线的 epoch。但它主目标分 0.062 < 基线 0.073，选出的候选在离线主目标上就不如 CBC1.1。
- 真实世界动作分布漂移（4 个留出世界汇总）：候选在 goal:gathering 下 forward_jump 0.215→0.461、forward 0.363→0.176、chop 0.209→0.132、turn_right_big 0.122→0.160。chop 和受控 forward 被替换成跳冲，对应候选在 91032104 的 477 次 recovery/leave_water 和两局死亡。
- 四个留出世界的具体问题：91032101 双方都无首木（木荒世界）；91032102 基线 7032 刻得木、候选全程无木；91032103 候选 312 刻得木但 12589 刻死亡（leave_water 65 次）；91032104 候选无木且 16336 刻死亡（leave_water 477 次）。

根因分类：confirmed_agent3_issue 是条件语义纠缠、选点/保留线冲突、可选技能验证未实现；likely_agent3_issue 是 0.6% DAgger 占比过低 + 损失平坦 + 边界放大、forward 接受角度阈值 45° 偏宽、近半数纠错教师意图是 navigation；pending_agent2_audit 是专家转向是否 POV 可辨识；insufficient_evidence 是两个零世界「无可达原木」缺持久化特权证据、死亡具体原因无精确字段。

---

## 7. 下一轮目标技能清单

| 技能 | 真实失败证据 | 现有数据覆盖 | 链路是否正常 | 学生是否具备学习条件 | 是否值得开展 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 采集·主动接近 | 候选 forward 0.36→0.18、首木 1/4 | 27 条 turn/forward | 正常 | 具备 | 值得，但需条件拆分 | confirmed_agent3_issue |
| 采集·重新定位 | 同左 | 27 条覆盖转向 | 正常 | 具备 | 值得 | confirmed_agent3_issue |
| 采集·树木收割 | 候选 chop 0.21→0.13 | 0 条 chop 纠错 | 主目标下能查，几乎无 disagreement | 具备 | 值得，非本轮主因 | insufficient_evidence |
| 采集·掉落物拾取 | 基线拾取本就 3/155 | 0 条 | 主目标下无拾取纠错 | 存疑 | 需 Agent 2 先证专家支持 | pending_agent2_audit |
| 战斗撤退 | 未改善撤退 | 0 条 | 坏了：_validate 不实现 combat/retreat | 存疑（专家用隐藏敌位） | 需 Agent 2 先证可学 | confirmed_agent3_issue（链路） |
| 导航恢复 | 候选 477 次 leave_water | 0 条 | 坏了：_validate 不实现 | 具备 | 值得，但多为 Manager 范畴 | confirmed_agent3_issue（链路） |
| 庇护选址 | 候选 2/4 死亡 | 0 条 | 坏了：_validate 不实现 | 存疑 | 需先判断是否 Manager 问题 | insufficient_evidence |
| 跨技能误动作/条件一致性 | 条件纠缠 | 有 | 采集正常，训练条件错 | 是下一轮头号问题 | confirmed_agent3_issue |

Manager 的任务调度错误、无进展检测缺陷、环境不可行问题，按任务书不交给 DAgger，单独列出不进入训练目标。

---

## 8. Agent 2 必须审计的专家能力清单

本报告不对专家代码下结论，只列 Agent 2 需要核实的点：

1. chop_toward 的转向方向是否只依赖当前帧 POV 可辨识的树干（专家用 priv["logs"] 特权网格）。
2. 专家是否具备可靠的掉落物拾取动作（privileged.nearest_drop 是否只归纳肉类掉落）。
3. SupplementTeacher.act 的 combat/retreat 是否使用隐藏敌位、转向敌方的动作是否可被 POV 学习。
4. 专家的夜间撤退/脱困动作在公开 POV 下是否有可验证进展。
5. 专家在「无可达原木」时给出的 forward/turn_right_big 是否属于无目标游走，不应作为正标签。

---

## 9. Agent 2 需要提供的证据

1. 对每条木材定位/接近纠错，给出「学生 POV 可见树干」的判定证据。
2. 拾取纠错能力：专家能否在掉落原木前态给出合法且可公开解释的拾取动作。
3. 战斗撤退：专家转向/逃脱动作是否在 POV 中可辨识威胁与方向。
4. 对两个零纠错世界，提供世界内树木分布的独立证据（或确认「学生路径上确实无树」）。
5. 专家内部状态（attempts/blacklist/no_progress）是否影响其输出，若影响，哪些输出属于历史依赖、不可学习。

---

## 10. 下一轮 DAgger 的修改建议

1. 修 _validate 的可选技能分支（confirmed）：为 navigation/combat/shelter/recovery 实现各自「目标一致 + 公开证据 + 进展可验证」判断，或明确本轮只采 gathering，并把其余条件的拒绝原因单列为 condition_not_implemented，不再混入 expert_unsupported。
2. 改专家查询方式（confirmed）：对 goal:gathering 直接查目标一致原语 chop_toward，而不是完整 act(survive_day)，并记录实际调用方法。
3. 拆条件语义（confirmed）：把「定位/接近」纠错与「收割 chop」从训练条件上分开，避免 27 条转向污染 goal:gathering 里的 chop。候选方案：为定位纠错建立独立条件 ID，或同时补采等量 chop 纠错平衡，或训练时对 goal:gathering 的 chop 行做保护性重采样。
4. 修选点/保留线冲突（confirmed）：主目标分必须和保留线在同一分布上评估；当选出的 epoch 主目标分低于基线时判 keep_cbc1_1 而不是发布。
5. 提升 DAgger 权重并报告真实占比（likely）：在「至多 20%」上限内提高纠错占比，或对纠错行做均衡重复，记录每 epoch 实际抽样次数。
6. 收紧 forward 接受阈值并记录教师意图一致性（likely）：45° 太宽，把「教师意图不等于 gathering 的纠错」单独标记、不进主目标训练。
7. 持久化全部查询的特权证据与重分类来源（confirmed）：每次查询落 priv_grid/logs/ray 摘要，reverified 回写原始记录。
8. 验证口径固定：一轮内统一「对准误差缩小或已对准」的进展判定，不再中途换标准。

---

## 11. 尚未解决的问题和启动条件

尚未解决：

- 两个零纠错世界「无可达原木」缺乏归档级特权证据（只有内存判定 + 学生全程 0 原木的间接证据）。
- 死亡精确原因（落水 vs 怪物）无结构化字段，只有 recovery/leave_water 计数佐证。
- 专家动作的 POV 可辨识性未审计（待 Agent 2）。

下一轮启动条件（缺一不可）：

1. 本审计第 10 节的 1、2、3、4、7 条修改落地并有测试。
2. Agent 2 就第 8、9 节给出木材定位/接近/拾取/撤退的可学习性证据。
3. 下一轮采集世界不再选「学生路径无树」的种子（先做种子植被预检，不占采集额度）。
4. 数据准入、训练条件、保留线、选点规则冻结成 locks/train_config.json 后再开训。
5. 预算账本与 seed_roster 续接本次账本，不重复计费。

本阶段到此停止。不启动下一轮 DAgger，不让 Agent 2 补采。
