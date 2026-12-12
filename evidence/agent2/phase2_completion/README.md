# Phase 2 剩余能力完成记录

此目录继续 `187f57fdf6db2493b1f6f7240672cd3afb63602e` 的未通过项。用户要求 Agent 2 基本实现拾取和夜间撤退后再交接，所有修改限定在本目录。前两阶段审计和历史复用结论沿用已发布证据。

## 实现和入口

- `expert.pickup(state, priv, pov, mask, condition, continuation=False)` 提议当前可见 typed-log 的拾取动作。检查侧向通路并量化到现有15度宏，头部碰撞检查保留。首次候选必须有可核查像素目标，接管续行单列为诊断。
- `expert.retreat(state, priv, pov, mask, continuation=False)` 首次威胁方向只由当前可见敌人决定。接管后扩大既有局部网格的方向检查，覆盖90度侧路，按实际转向宏接近选定朝向。离敌8格后继续沿检查过的路线移动，保持安全时间。
- `progress.stationary_inspection_exhausted` 保留原地检查的停止条件，但不会在已经选出合法前进动作时提前停止。真实11局出现4次必要对齐转向后前进，已加入离线回归。
- `natural_runtime` 运行冻结 CBC1.1 + M1.2 的自然轨迹，保存实际policy输入。`controlled_student_runtime` 在明确布置的真实环境中运行相同冻结学生，记录首次失败及专家纠正。`fixture_runtime` 直接检验专家物理能力。
- `fixtures.py` 使用真实 MineRL/Malmo 场景，并在启动前用安装版本的XSD验证任务XML。没有修改标准环境规格、Manager、Agent 3采集链路或训练映射。

学生输入仍为64×64×3 POV、67维vec、33维mask和原condition。现有条件`goal:gathering`与`combat/retreat`未重映射。类型编码修复沿用`../phase2_expert_followup/typed_privileged.py`，只用于独立专家进程。首次候选仍需要逐条可见性/动作效果验收，几何ROI及颜色支持不等于通用视觉检测器。

## 真实结果

| 运行 | 结果 |
|---|---|
| controlled02拾取 | 3宏/24tick，绕开头部障碍，原木0→1，生命20。 |
| controlled03夜间 | 可见僵尸前态，17宏/136tick完成脱离，连续96tick安全，生命20。 |
| controlled_student04夜间 | 冻结学生实际受伤，tick113接管。22个专家宏后脱离，最低生命14、最终20，敌人持续可追踪。 |
| controlled07/09受阻夜间 | 都最终脱离，但有原地转向延迟，最低生命17。保留为修复前证据。 |
| controlled_student08拾取 | 冻结学生实际提出无命中chop，专家5宏/40tick完成绕行拾取，原木0→1，生命20。 |
| controlled11受阻夜间 | 最终侧路修复后22宏/176tick脱离，全程生命20。 |
| controlled_student12夜间 | 最终专家在tick526接管实际受伤的冻结学生，生命2.333334。21个专家宏后脱离，接管后没有继续损失生命，连续96tick安全。 |

两次自然运行各6000tick，没有取得合格纠错。简单固定拾取场景中的学生06自行取到了原木，没有纠正需求。01因DrawItem使用非整数坐标启动失败，XSD错误及SIGALRM主动结束重试的说明原样保留，计入消耗。

## 数据解释

`targeted_data/manifest.json` 导出3条实际冻结学生边界，拾取1条、夜间2条。**全部标记为受控真实来源，新增自然纠错为0。** 仅首条学生边界导出，专家续行不计入学生数据。

08的地形来自旧自然失败02/index19的碰撞类别，原树种/植物细节、掉落物亚方块坐标和原始世界历史不能恢复。本次是近似地形复现，使用新运行实际产生的POV/vec/mask/condition，不宣称重建了历史精确前态。

夜间场景固定时间18000、初始照明和僵尸位置，僵尸在真实游戏中移动/攻击。04部分图像中可见敌人着火，原因未单独定位。安全窗口内仍有该敌人的位置证据，未把其消失当作脱离。最终12接管帧可清楚辨认未着火的僵尸。

受控场景属于同一recipe family92022001，不作为独立自然世界留出评测。导出表示已经审核执行效果，不自动授权混入Agent 3训练。夜间首次动作可能是方向检查，`route_label_eligible=False`的原标志保留，不能自动改成已经认证的路线选择标签。此前1条合格自然树干纠正保留在旧包。

## 核验与复现

```text
python -B -m unittest evidence.agent2.phase2_completion.test_completion.CompletionTests
python -B -m evidence.agent2.phase2_completion.review
python -B -m evidence.agent2.phase2_completion.export_corrections
python -B -m evidence.agent2.phase2_completion.package
```

以上命令均为离线复核。4项针对性回归通过，最终记录入口mock48宏/384tick通过。真实源码随每局保存，登记散列存在时逐份核验。早期受控01/02登记尚无source_hashes，其实际源快照仍在载荷清单逐份散列。880份旧发布文件、55份冻结运行依赖及原始专家/privileged文件保持不变。

本批12启动、1235宏、15919tick，真实进程运行累计1362.01秒，批次经过1812.03秒。包含1次配置失败，原消耗未清零。初始6次安排经真实问题定位调整到8、10、12次，属于本方执行安排，不是用户要求的停止条件。Phase2累计22启动、4145宏、51471tick。单实例，训练更新0。

可追溯文件包括`admission_review.json`、`review.json`、`budget_closeout.json`、`verification.json`和`delivery_manifest.json`。完整结论见`handoff/agent2_phase2_completion.md`。
