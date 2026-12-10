# Phase 0 联合交付与验收

**技术交付已冻结，核心数据验收通过。合同状态仍为 `blocked`，只等 2 号对已发布 Manager 版本的反向签收。** 3 号已签收数据包及 31 行真实样例。双方签收完成后，本轮覆盖结论为 `ready_with_gaps`。Phase 1 启动另行安排。

## 版本与产物

| 项目 | 冻结版本与入口 |
| --- | --- |
| 基线与合同 | `new@aaad523ede37d2563994422809f26d04d2069fc8`，任务书提交 `3d4dc8db199c0df548ec29d11053f675ae79b027`，接口 `phase0.v1`。[共享合同](../docs/agent-task-plans/phase-0/contract.md) |
| 示范数据 | `agent2/phase0-demos@fc153edb2ad1c06e41674576556981c750ab0ce3`。包 SHA-256 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`，覆盖 559 个清单成员、476,377,484 字节。[训练清单](../runs/demo/phase0_v1/train.txt) · [验证清单](../runs/demo/phase0_v1/validation.txt) · [清单散列](../evidence/agent2/phase0/package_manifest.json) · [2 号交付](agent2_phase0.md) |
| 高层规则 | `ae1911ddc8b14e4c5551777c4812644acf266bb7`。独立的 `decide(context, memory)`，读取标准宏动作边界、掩码和可见历史，返回技能、阶段和原因码。[规则](../runs/bc/phase0_manager/rules.md) · [配置](../runs/bc/phase0_manager/config.json) · [参考实现](../runs/bc/phase0_manager/reference.py) |
| 联合验收 | 分支 `integration/phase0`，合并提交 `c6d96ff70ddcd6bfe3de122efe8ae17a466bc88c`。此页记录冻结包以后的接收状态。[复验入口](../evidence/agent3/phase0/audit_joint.py) · [联合验收日志](../evidence/agent3/phase0/validation.log) |

示范包保留按世界隔离的清单、`trajectories.jsonl`、`windows.jsonl`、`annotations.jsonl`、四键 NPZ、原始回放、采集账与验证代码。训练为 **97 窗 / 13,514 动作 / 33 世界**，验证为 **44 窗 / 6,252 动作 / 21 世界**。在联合工作树中运行 2 号验收入口，项目实际 `load_demos` 读数一致。重复源区间、种子泄漏、非法掩码标签和后态错位四个负例均被拒绝。规则侧 36 项测试通过，覆盖 33 个场景、153 个决策边界和全部 9 个技能、35 个阶段。

## 3 号签收

验证样例 `runs/demo/phase0_v1/slices/craft_3102_bd14b1d7493e_0_31.npz`，SHA-256 `73ada61fe11912bb2683b14c67226c06fed95d6810489e112591881f74f29c06`。逐核 31 行的 `row/step/expert_action/tick_before/tick_after`、前掩码与结果观察。第 0 行转向后进展未知，第 12 行砍木后有实际资源增量，第 25 行起进入加工，第 28 行实际制台，第 30 行的 560–576 刻库存扣台并记为进展，真实落点终态保持未知。实放工作台另看训练 3100 的动作后画面、验证 3920 放台后成功执行两项近台制具。

| 核心链路 | 训练侧已复核 | 验证侧已复核 |
| --- | --- | --- |
| 导航采木、制台与实放 | 3100，实际木材入包和放台后画面 | 3102 连续样例，3920 放台后实际完成木剑和木镐 |
| 搜索、跟踪、命中并实际拾肉 | 2600、2601 | 2605，最后一动作同时有命中和入包，主阶段仍是 `strike` |
| 已拾肉、满饱食、可吃并实际吃下 | 2600、2603、2604、3317 | 2611、3102、3412 |
| 真实离水后取得资源 | 3972、3131 | 3965 |
| 三格开挖及实际封顶 | 3926 | 3142，前两次封顶尝试失败，随后顶格变实且泥土减少 |
| 夜间稳定区间 | 3101 的 13,000–13,120 刻 | 3142 的 13,000–13,120 刻 |

原回放用实体身份、脚部与脚下、顶格以及材料变化判定真实事件。在线 Manager 的呼吸恢复、遮蔽和自放台位置是独立的可见证据或代理。3972 第 16 刻已满空气但仍在水里，第 96 刻才见固体岸；3142 三格开口时已有天空不可见记录，实际封顶由顶格变化和物料扣减确认。数据动作标签和 Manager 决定共用词表，教师可见证据、事后结果和原因码仅用于诊断。阶段标签逐行连接 `obs + (skill_id, phase_id)`；动作头仍沿用 33 项和原前掩码。

将 3972 的真实观察、掩码和已发生宏动作送入参考实现，且只投影标准字段。第 16 刻报告呼吸进展，第 24 刻进入 `leave_water`，第 96 刻在缺少在线图像判据时仍保留离水结果未知。这条对照验收针对数据与规则接口。

## Phase 1 的已知覆盖缺口

- 按独立世界数计，已确认的核心门槛通过。自然失联后找回仅 1 个训练世界、0 个验证世界；完整找回、命中并拾肉仅 0 / 1；自然从干地入水、再离水并取资源为 0 / 0；岸边绕行与受阻后沿同方向持续移动分别只有 1 个训练世界。两侧真离水后取得资源已通过，范围以各自实测链路为准。[链级数据](../evidence/agent2/phase0/chain_coverage.csv)
- 有 7 个合同阶段在两侧均为零行，分别是 `navigation/avoid`、`navigation/reacquire`、`gathering/locate`、`combat/assess`、`recovery/reorient`、`survival/plan_dusk` 和 `survival/resume_day`。例如已核对黄昏后的夜间维持，尚无 `plan_dusk` 逐行动作标签。训练前需定义这些阶段的控制层转移或受支持的回退，或增加已验证的标注。现有训练数据不能独立支撑这些 BC 条件。
- `hunting/find` 的 148 个训练和 17 个验证前态全部为饱食 20，Manager 的白天狩猎入口为饱食 ≤15 且缺肉。该入口在离线规则中可达，示范覆盖未对齐。原样接入前须验证可迁移性或明确调整触发/数据。进食也存在差异：训练 7 个 `eat` 标签中只有 1 个前态 ≤15，验证 3 个均为 19。持肉满饱食的 `food/prepare` 有 1,736 / 910 行，参考规则满值继续其他任务。夜间紧急进食（≤5）没有匹配样本。所有数值可由联合复验入口重算。
- 暂缓需要已验证视觉识别的近距进攻、确认离水、确证在线顶格、日出后恢复及尚未覆盖的扩展条件。实证命中已在数据侧保留。Phase 0 已实现的是数据制作与校验、可执行规则、静态验收与数据签收；运行时接线、技能条件化 BC、训练、实机最优阈值与课程评测均属于后续实现。

## 复现及确认记录

在 `integration/phase0` 的干净 checkout 根运行，数据按 Git 原始换行签出。

```bash
python -m evidence.agent2.phase0.manifest
python -m evidence.agent2.phase0.verify --root runs/demo/phase0_v1
python -m evidence.agent3.phase0.audit_joint
python -m unittest discover -s runs/bc/phase0_manager -p 'test_*.py' -v
```

完整验证使用现有的 Python 3.12 与 PyTorch CPU。此次联合验收未新增 Minecraft 启动、教师或学生宏动作、评测局、计费调用、参数更新与支出。2 号原补采仍按该方账本记 16 次启动、11,518 个预扣宏动作。3 号签收覆盖数据散列、兼容性与核心链路。2 号的冻结交接仍记录未复核 Manager，本页保留该确认的待办状态，请以 `ae1911d` 和对应规则日志作为反向签收版本。
