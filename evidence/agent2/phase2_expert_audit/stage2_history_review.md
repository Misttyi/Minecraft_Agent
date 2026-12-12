# 阶段 2：历史数据与零纠错世界独立复核

本阶段只读 `e13a777` 原始归档和 `1f39de9` 历史包。阶段1提交 `9664b9b`。逐行统计可重跑 `audit_history.py`，Phase0普查可重跑 `review_existing.py`；人工逐帧判定在 `dagger27_reuse.json`、`visual_review/receipt.json`。

## 原始 DAgger 核对

1528 queries / 30 interventions / manifest 27行 / 原始eligible 19 / 聚合重新归类8，数量一致。27行全部通过原始POV+float32 vec的前态SHA、聚合npz逐元素对应、label/effective mask/course mask、condition=36校验。**这种对齐合格不是标签语义/可学习性合格。**

与 `039ff9d` 报告不一致的地方，均以逐行原始证据为准：

1. 最终manifest的教师意图为 **gathering 10 / navigation 17**，不是11/16；见 `dagger27_checks.json` 的row_id联结结果。
2. 世界3的215条queries、世界4的356条queries实际保存了 `priv_before` 摘要（logs/ray/n_entities/nearest_log）。没有完整grid和实体坐标。不能笼统写“所有被拒查询都没有特权证据”。世界1/2的queries均无该摘要。
3. 世界1的11条聚合行没有 `nearest_log_before`、priv_before/after，也没有可回放的独立post POV；其中7条由outcome_unverified升级。只能确认转向真的发生，无法凭归档独立证明转向缩小了**对应树目标**的误差。另1条重分类在世界3，有目标几何可复核。
4. 世界3的16条聚合行可用固定的同一世界坐标树目标独立复核：16条转向均减小误差或最终已对准；这仍不证明目标在学生前态里可见，也不证明树木路径可达/收割成功。没有一条聚合行得到原木增量。

27张原始前态全部检查，联系图 `visual_review/dagger27_0..2.png`。其中7条所选树目标中心在镜头后半空间（角误差绝对值>90°）；画面中另外有树不能替代所选目标的可见性证据。其余也不能只因图上有树，就声称该转向对应学生能识别的那棵树。11条缺目标几何，17条教师意图不是gathering，两者有重叠。

**本审计不直接放行任何一条27行作为现有condition下的第二轮正标签。** 逐条给出 `exclude_current_gathering_positive` 或 `hold_for_target_visibility_and_progress_evidence`，并保留原始19+8结论不修改。全部可作为诊断/回归素材复用；这不是“27条均执行无效”的结论。没有证据的可见性不应补成true，也不能把Agent3条件映射问题记成专家动作失败。

## 两个零纠错世界

| 问题 | 91032002 | 91032004 |
|---|---|---|
| 查询/干预 | 443 / 0 | 356 / 0 |
| 独立几何证据 | 没有归档priv摘要、grid或本世界POV。查询中的位置/库存不足以重建树分布。 | 全356次priv_before.logs=[]，nearest_log=null。143次学生gathering查询中，136次expert_unsupported，7次no_disagreement。|
| “附近存在可达树木” | **无法确定**。不接受“库存0→路径无树”的推断。 | 能证明这些**查询边界的有限观测网格**没有编码log；不能扩大为整局/整条路径/世界没有树，更不能证明网格外无可达树。|
| 专家能否发现树 | 88次teacher gathering中52forward、31turn_right_big、4look_level、1turn_left；缺实际priv和内部状态，无法逐次重演具体分支。 | 74次teacher gathering中69forward、3turn_right_big、1turn_left、1turn_right；在已存logs为空的前态，无当前原木目标可供chop_toward选择。|
| 有目标搜索还是游走 | 对缺摘要的查询不下确定分支结论。验证器191次主目标拒绝是当时程序的证词，不是独立世界证明；no_disagreement在找原木前已返回。 | gathering调用在无logs时转wander/_go/避险。它可有地形避险/周期转向，但**没有树目标**。navigation的run_with_meat/explore_land可能有地形路线目的，不能全称随机盲走。|
| 是否作正标签 | 不准入：无公开目标、无执行后纠正结果。 | 不准入树木接近正标签：有空网格证据但没有树目标/进展；不能因为forward合法就标采集接近。|
| 下一轮种子建议 | 暂不复用为定向原木纠错种子；先恢复已有POV/查询几何证据。不是判定种子坏。 | 暂不复用本次查询路径；需要可达目标公开证据才恢复。不是判定整个世界木荒。|

Git树中两局collection的 `.pov.npz` 均未提交；已检查当前Windows主仓库/工作树及WSL相关目录，没有恢复到这些文件。没有启动环境重新造同种子回放；新世界同种子也不能当作原时刻证据。所有结论边界可用归档复查。

## 历史 Phase0 专家

24个世界/25,811个完整宏已普查，按实际来源版本和世界split保留，未用最新控制器追认旧版本。`phase0_census.json`记录每局trace SHA及技能/资格计数。包含gathering/locate 2054、harvest 436、navigation/search 13649、combat/retreat 263、recovery/restore_air 407、recovery/unstick 588。没有gathering/pickup标签。

18个世界有“射线log + chop + 同宏库存log增加”的历史候选。选前6个世界原始前后POV人工确认树干/原木及入包变化：001/461、003/15、005/2、006/117、008/10、009/16，见 `phase0_reuse.json` 和 `visual_review/phase0_harvest.png`。它们证明已有专家能在部分接近/对准后的真实状态完成收割，**不是新的学生失败纠错**；原始均teacher_only，不在本轮擅自升级。train与validation保持隔离，validation不得挪入训练。

263个历史撤退宏全部 `teacher_hostile_position/teacher_only`：102个单宏水平位移>0.5格，20个发生生命下降。单宏位移不是连续脱离证明；未核实敌人可见/障碍路线/后续稳定安全，不可批量升为可学习撤退正标签。逐行来源与指标见 `phase0_retreat_rows.json`。

冻结CBC1.1原数据包（`runs/demo/phase0_v2`）SHA `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e` 与Agent2专家原始补采包（`phase0_v2_supplement`）SHA `6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb` **不是同一个包**。保留前者已有冻结准入/权重/清单；本审计不会把后者teacher_only数据直接替换进前者。旧狩猎/进食人工审核结论继续沿用，不重标、不重采。

## 91031611 夜间失败

完整保留1488个观测/POV、1487个宏及step证据。索引/tick逐行对齐通过。18个combat/retreat宏均为CBC执行，**18个水平位移全部0**；17230..17294反复跳/蹲且air下降，17630..17697后段生命14→0、最终air265，不能单归因溺水。19个相关边界逐帧检查显示泥土/水体限制，晚期可见白色骨架及弓样结构；没有伤害来源字段，不能认证每次伤害是谁造成。

这证明真实学生失败前态和无效动作循环存在，不证明专家当时成功或失败——该世界没有执行本专家，也没有其所需完整priv/内部状态。必须把“学生失败”“专家闭环能力尚未验证”“Manager/侧车行为”分别列出。见 `night_failure.json`、`visual_review/night_retreat_0..2.png`。

## 阶段验收

历史复核完成：27条逐行结论、两个零世界的独立证据边界、24局普查和选样回放、夜间失败回放均已落盘。现有材料足以否决无目标/隐藏目标标签的批量复用；不足以宣布可学习的定向接近/拾取/撤退专家已经准备就绪。进入阶段3，只评估最小修复，不扩大采集。
