# Agent 2 · Phase 2 目标辨认与原木拾取继续修复

2026-12-12，执行分支 `agent2/phase2-expert-audit`，接续发布 `7bfe0b7087e044d23e349c0c041baa442f773cbe`。

**已取得1条通过Agent2准入的真实学生纠正，并完成一次“识别typed log→移动→越过台阶→入包”的实机闭环。新增仅2次启动、10宏、240tick；两局均log0→1，life/food20→20。没有继续大量采普通示范。**

上次0条是真实验收结果，但直接停在报告上过早：其中包含我方可修的记录、目标筛选和短程路径缺陷，并不意味着专家所有相关能力都不可修。旧报告/原数据保持不变；本次结果按新包交付。

## 原因、修复和当前边界

| 卡点 | 本轮已做 | 证据及剩余边界 |
|---|---|---|
| 前两局首次介入vec不是直接取自模型 | 直接保存冻结CBC实际输入及condition/effective mask；旧行隔离 | 新合格行有原始NPZ和SHA，67维/33宏不变 |
| 几何候选无法可靠对应POV | 核对本机130°相机视野、投影到64×64像素，检查遮挡、足够表面像素与树皮颜色支持，优先清晰近处目标，再逐条视觉复核 | [校准图](../evidence/agent2/phase2_expert_followup/calibration_review.png)显示旧候选可落在草遮挡/小远点，新候选覆盖可辨树干。不是通用识别模型；黑暗和微小目标仍不能保证 |
| 原木掉落类型已保留却不能完整入包 | 跟踪typed log，允许已检查的一格台阶、跳跃中非整数高度和短程地形；入包即停 | 第二局tick104–136，forward→forward_jump→turn_left→forward，库存增加1。仅专家续行，不能作为学生拾取正标签 |
| “ray.type=air”被误当真正空挥 | 区分无ray命中与命中草/花的air编码 | 第一新局虽收割成功，学生chop可能是清草，所以不纳入训练；第二局无ray命中，才接收其首次纠正 |

相机参数由本机实际options和Minecraft 1.11.2 GameSettings字节码核对，见 [camera_source.txt](../evidence/agent2/phase2_expert_followup/camera_source.txt)。没有修改环境视野或学生POV配置。树皮像素支持是保守候选过滤，不以颜色或隐藏坐标单独认证标签。

## 真实执行与数据

两次完整原始记录及各自实际运行源快照：

- [01 / 3宏 / 104tick](../evidence/agent2/phase2_expert_followup/real/01_91032003/receipt.json)：接近跳跃→砍树→就近入包，仅能力诊断。
- [02 / 7宏 / 136tick](../evidence/agent2/phase2_expert_followup/real/02_91032003/receipt.json)：初始学生chop没有ray命中；可见棕色树干位于画面中心右侧。专家turn_right后，同目标角误差 **14.036°→0.964°**，后续射线命中log并砍落；typed log导航越过一格台阶后入包。

[第二局逐帧图](../evidence/agent2/phase2_expert_followup/review/02_91032003_0.png)，[全部效果数值](../evidence/agent2/phase2_expert_followup/review.json)。第一条纠正为学生原始roll-in前态；其余步骤是专家接管后的续行，两者严格分开。

本次正式补采数据 **1行**：

- 文件：[corrections.npz](../evidence/agent2/phase2_expert_followup/targeted_data/corrections.npz)。
- 清单及任务书8要素：[manifest.json](../evidence/agent2/phase2_expert_followup/targeted_data/manifest.json)。
- 行：`agent2_followup_02_91032003_0`，tick0；原学生chop→专家turn_right；原condition `goal:gathering` / id36；动作index5。
- 原始学生前态SHA-256：`1014a65aa3486a1685eacc317ec0a9895515b62a3163624bdcd280ebcdfcf324`。
- 数据NPZ SHA-256：`d5e46e2a1435944233d0dcbc0e5c4be602e3ba191bd31fbf66656fbe1564e33e`。
- 其余1条首次候选因失败证据模糊排除；8条专家续行全部只作诊断，不扩大正样本数。

所有运行都是seed91032003的独立启动。它原本是DAgger采集世界，**不当独立留出评测世界**，也不把不同出生位置当作同前态精确重放。状态为 `eligible_agent2_reviewed`，供Agent3签收，不自动加入其训练数据或更改混合比例。

## 哪些还能在本轮范围内做，哪些不能外推

本轮已经实际完成：专家类型编码、当前可见目标筛选、相机与像素对照、mask/输入保存、短程移动/一步台阶、真正空挥判据以及原木入包确认。独立入口当前更严格的空挥门槛已用两局真实记录回归；实机时的旧门槛源码仍随局保留，未重写历史。

**仍欠的是“学生拾取学习数据”，不是本场景专家物理上不会拾取。** 本次拾取动作依赖现有实体几何，且发生在专家接管后，不能当作学生真实失败前态标签。今后要接收拾取正标签，仍须有学生自身运行到的拾取失败前态、可辨认的掉落物POV、实际policy输入和移动后入包证据。本次没有这样的独立学生拾取前态，不为凑数量转换续行或放宽像素门槛。

通用视觉模型、新的隐藏观测、夜间威胁识别/撤退重设计、Manager、Agent3采集与训练链路均未纳入。下一步可由Agent3用这1条纠正及专家修复审查自身第二轮准入；不能从两局成功推断跨树种、光照和复杂地形的总体成功率。

## 核验、预算和冻结

[7项回归结果](../evidence/agent2/phase2_expert_followup/final_tests.log)，mock48宏/384tick；[最终核验](../evidence/agent2/phase2_expert_followup/verification.json)确认10行真实宏的POV/前后态/tick/mask/SHA对齐、源快照一致、634份旧发布文件逐字节未改。CBC1.1、M1.2、原专家文件与历史数据全部保留。

[预算结算](../evidence/agent2/phase2_expert_followup/budget_closeout.json)：本次2启动、10宏、240tick，实际运行进程累计129.158秒；与上次合计Phase2为 **5启动、225宏、3560tick**，单实例，训练更新0。最新用户余额豁免沿用，旧消耗没有清零。

可离线重跑，不启动MineRL：

```text
python -B -m unittest evidence.agent2.phase2_expert_followup.offline evidence.agent2.phase2_expert_followup.test_recorded_cases
python -B -m evidence.agent2.phase2_expert_followup.deliver
```

## 发布

远端分支 `origin/agent2/phase2-expert-audit`；完整提交SHA由推送后回读提供。修复准备提交为 `a88d472c5a202df753cd5eab4f1b3a9f01860e64`，不是最终数据交付提交。

[新证据包清单](../evidence/agent2/phase2_expert_followup/delivery_manifest.json)，121份载荷，包SHA-256：

`06fe241334591d8f8da228a9e6b93ecb8446324cce8af64623bc90d09eabf3f1`

清单列出每份文件的散列及canonical算法，排除自身、空锁文件和本交接收据。旧两包散列不变。更详细的实现与限制见 [本次README](../evidence/agent2/phase2_expert_followup/README.md)。
