# Agent 2 → Agent 3：Phase 2 剩余能力验证交接

本批执行、修复、核验和证据交付已结束，**不代表拾取与夜间撤退两个能力通过验收**。新增合格拾取纠错 **0条**；之前已通过 Agent 2 审核的 **1条树干重定位纠正**继续保留。夜间运行没有取得可见威胁下的接管前态，撤退有效性仍未验证，不能据此晋级专家或开启无条件批量采集。

执行分支：`agent2/phase2-expert-audit`。本批修复准备提交 `281e0f1c15c6f22e2958b50951bc5c62538ab339`；最终交付提交以本文件所在的推送提交及回读收据为准。没有修改 Agent 3 的 DAgger 链路、条件映射、混合、选点或 Survival Manager；CBC1.1 + M1.2、原权重和历史实验均冻结。

## 五阶段衔接和已有交付

正式任务书 `docs/agent-task-plans@d9076f4:docs/agent-task-plans/phase-2/agent-2-expert-audit-and-targeted-data.md`；采用修正版 `agent3/phase2-dagger@039ff9d:handoff/phase2_dagger_pipeline_learnability_audit.md`，不是任务书早期引用的旧版本。专家基线 `1f39de9`，DAgger1原始证据 `e13a777`。

1. **代码及真实调用链审计已完成**：[五项问题、能力与特权信息表](../evidence/agent2/phase2_expert_audit/stage1_code_audit.md)。原教师不读取POV；隐藏树/敌位和内部历史能改变同一公开输入下的动作。没有把“返回动作”当成“学生能学”。
2. **历史复核已完成**：[历史复用与零纠错世界](../evidence/agent2/phase2_expert_audit/stage2_history_review.md)。DAgger1的27条为19排除、8待定、0直接复用；Phase0教师示范不冒充学生纠错。91032004只有有界网格无树证据，不能推断全世界无可达树；91032002旧查询缺原始POV/几何，不能复原当时路径。原始queries/interventions/manifest/aggregate、成对评测和teacher_diagnostics随旧审计包保留。
3. **最小专家修复已完成代码与离线回归**：沿用此前类型编码、相机校准和可见目标筛选；本批新增侧向短通路检查、真实15度朝向量化、拾取失败门槛与独立夜间验证入口。不是新视觉模型或全局导航器。
4. **真实有效性验证已执行但未全部通过**：取得1个真实学生拾取失败前态，旧候选执行后未入包；侧路修复后的两局没有合格接管机会。夜间局无可见威胁，且记录器异常提前结束。以下逐局列明，不能写成成功闭环。
5. **定向数据准入已完成**：[逐项准入清单](../evidence/agent2/phase2_pickup_retreat/targeted_data/manifest.json)新增0条，不生成伪成功NPZ，不放宽质量门槛。已有1条树干纠正只引用，不重复采集或重复入包。

## 本批真实运行结果

全部自然启动；冻结学生先运行，没有专家预先砍树、注入物品、生成敌人、传送或改时间。各局归档实际运行源码和登记版本。

| 局 | 模式/种子 | 记账宏 / tick | 实际结果 |
|---|---|---:|---|
| 01 | 拾取 / 91032003 | 0 / 0 | MineRL reset返回None，尚无观测即异常；失败启动照计，不归咎专家。 |
| 02 | 拾取 / 91032003 | 21 / 336 | tick320首次接管：学生真实空挥，当前原木掉落物可见；执行2个左转后因直线路径受阻弃权，接管后原木库存没有增加。 |
| 03 | 拾取 / 91032003 | 385 / 6000 | 64个近距离掉落物边界，48个条件不兼容；其余16个中10个目标在背后、3个画外、3个被树叶遮挡，无接管。 |
| 04 | 夜间 / 91031611 | 1766 / 19656 | 833个夜间边界；27个有8格内敌人，但均在相机背后，没有可辨认可见威胁、无生命损失，专家未执行。写账本原子替换发生PermissionError，提前结束；最后1个宏仅预记账未执行。 |
| 05 | 拾取 / 91032003 | 513 / 6000 | 2个近距离掉落物前态为控制器动作，condition=null且actual_policy_input=false，拒绝当成学生纠错；学生自己在tick288、3880获得原木，无专家接管。 |

[完整账本](../evidence/agent2/phase2_pickup_retreat/ledger.json)、[逐局效果与对齐](../evidence/agent2/phase2_pickup_retreat/review.json)、[拾取拒绝证据](../evidence/agent2/phase2_pickup_retreat/pickup_rejections.json)、[夜间逐边界证据](../evidence/agent2/phase2_pickup_retreat/night_review.json)。`typed_drop_boundaries`统计整个实体表范围，和5格内的可接管机会不是同一数值；远处存在物品不等于当前画面看得见。

## 原木拾取：具体修了什么，还缺什么

02局首次前态：`real/02_pickup_91032003`，index19，tick320，原condition `goal:gathering`，真实学生chop没有ray命中；原始输入SHA-256：

`bf61f6869250daae394eae65ab7eb4d071a556ffe4621554eb2d3ec63e7d51ea`

原始64×64画面中可见掉落物，ROI为 `[20,31,28,40]`。[连续原图](../evidence/agent2/phase2_pickup_retreat/review/02_pickup_91032003_0.png)与实际前后态证明：两次左转没有完成拾取，终态直线台阶上方有真正的头部高度原木障碍。前面学生自己曾在tick120获得原木，不能拿那个更早的收益替本次专家纠正作证。

最初“多检查了一层头部空间”的猜测被失败回归否定，已经撤回；保留 `revision2_tests.log` 和提交历史，不掩盖错误。最终修复保留碰撞检查，检验侧向通路；在保存的终态上，左侧路线的实际可执行朝向为-120度，短程检查返回forward。另排除了“为了绕障而转向”被误判为学生错误转向的情况。代码在 [expert.py](../evidence/agent2/phase2_pickup_retreat/expert.py)，[12项检查](../evidence/agent2/phase2_pickup_retreat/final_tests.log)通过。

**这只是记录前态上的路线可行性检查，尚无该侧路在真实接管后入包的闭环证据。** 03、05局没有再次遇到合格前态，不能把“没有执行到修复分支”判成修复成功或失败。先前另一批的真实拾取成功是专家接管后的续行，也不能替代本批要求的学生拾取纠错。02/index19保持hold，不入训练。

目标辨认仍是保守子集：typed实体/网格提议位置，当前POV投影、遮挡/像素检查筛选，再人工核查。它不是纯视觉语义检测器；隐藏、画外、遮挡目标不能作为当前学生精确动作标签。扩大为通用辨认/规划器超出本轮最小修复。

## 夜间撤退：实际卡点和证据边界

91031611本次自然重跑进入封闭庇护状态，与历史水体/敌人夹击死亡轨迹不同。27个近距离敌人均在相机背后；[近敌原图](../evidence/agent2/phase2_pickup_retreat/review/night_near_0.png)没有可辨认敌人。没有当前可见威胁，也没有受伤或受阻的有效触发，因此没有执行专家撤退。不能说专家已经失败，也不能说专家能够有效脱离。

此外，19,656tick发生WSL/Windows文件系统账本替换权限错误，[原始receipt和traceback](../evidence/agent2/phase2_pickup_retreat/real/04_night_91031611/receipt.json)保留。错误位置已确认；是否具体由某一次Windows读占用造成未被独立证明。独立记录器现最多重试50次、每次20ms，永久失败仍退出；两项故障注入检查通过，05局正常完成。**修复记录器没有补回缺失的夜间后段，更没有补出可见威胁验证。**

本方撤退候选还使用特权地形检验通路，评分可能受其他隐藏近敌影响；当前入口只可作诊断，不作为通用可学习专家发布。`hidden_entity_action_sensitivity=[]`只是本局没有可见候选可检验，不是证明无隐藏依赖。91031611仍是留出评测世界，所有行仅验证，禁止转训练。

## 最新能力结论与转接边界

| 能力 | 任务书六选一结论 | Agent 3 接收方式 |
|---|---|---|
| 可见树干重新定位 | 复用现有数据即可 | 只签收此前1条已审核纠正；不能外推所有接近/导航标签。 |
| 学生拾取失败纠正 | 证据不足，先做小规模验证 | 02/index19留作失败诊断；侧路修复尚未实机闭环，不进入第二轮正标签。 |
| 可见威胁撤退 | 证据不足，先做小规模验证 | 本批机会未成立；历史夜间死亡不等于本专家执行结果。 |
| Manager调度与脱困退出 | 不属于 Agent 2 工作范围 | 不替换condition，不把控制器拥有的前态包装成策略输入。 |
| 庇护选址衔接 | 复用现有数据即可 | 保留冻结基线，本轮不新增示范。 |

本批停止依据是已登记5次启动上限及不能降低数据质量，不是把尚未验收的能力宣称为永久做不了。要继续完成拾取闭环，需要后续取得可恢复/可接管的**学生自身**近距离可见掉落物失败前态；要验证夜间撤退，需要当前POV确有威胁的真实失败前态及后续可执行环境。历史只有图像/摘要的前态不能凭空恢复环境。Agent 3 后续在自己的采集链路保存这些机会及原始输入；Agent 2 本轮没有越权改变其选点或条件映射，也不继续盲目增加普通示范。

## 验收、预算和数据散列

[核验清单](../evidence/agent2/phase2_pickup_retreat/verification.json)：2685行记账证据对齐（2684行实际执行）；所有实际运行源码快照有效；55份冻结依赖、757份旧发布文件、原控制器与privileged文件逐字节未改。12项专家/记录器检查通过，mock先行完成；原始图像、查询、前后态、异常和失败回归均保留。MineRL实例已关闭。

[预算结算](../evidence/agent2/phase2_pickup_retreat/budget_closeout.json)：本批5启动、2685记账宏、31992tick，实际运行累计1609.98秒，批次经过2098.35秒；登记上限5启动/10000宏/4800秒/单实例。最初启动失败计数保留，额外一次机会已事先登记；没有清零旧消耗。Phase2累计 **10启动、2910记账宏、35552tick**，训练更新0。全项目剩余额度未声称已核实，沿用用户明确余额豁免。

本批 [delivery_manifest.json](../evidence/agent2/phase2_pickup_retreat/delivery_manifest.json) 的121份载荷包SHA-256：

`c4d079a7676a28dac102f209ce24b41b9bbcadfbe82b7150f2e848a9059584fb`

算法为路径排序的UTF-8 `path<TAB>bytes<TAB>sha256<LF>` 散列；逐文件SHA均在清单中，排除清单自身、空锁、pycache和外部handoff。本批新增数据count=0、dataset=null，不能将失败记录作为corrections.npz导入。

之前可签收的1条数据在 `b438fbd0077d2a8c7dd83fc338d66dd9c19bb9aa`：[说明](agent2_phase2_expert_followup.md)、[manifest](../evidence/agent2/phase2_expert_followup/targeted_data/manifest.json)、[NPZ](../evidence/agent2/phase2_expert_followup/targeted_data/corrections.npz)。NPZ SHA-256：

`d5e46e2a1435944233d0dcbc0e5c4be602e3ba191bd31fbf66656fbe1564e33e`

其状态仍为Agent2审核合格、待Agent3签收，不自动混入训练，不复制旧样本增加数量。离线复核命令见 [README](../evidence/agent2/phase2_pickup_retreat/README.md)。
