# 本轮剩余能力：真实学生拾取前态与可见威胁撤退

本目录在 `b438fbd0077d2a8c7dd83fc338d66dd9c19bb9aa` 后继续任务，不重复前三个已发布证据包。正式任务书固定 `d9076f4`，Agent 3 修正版审计固定 `039ff9d`，旧专家固定 `1f39de9`，DAgger1 原始证据固定 `e13a777`。五阶段前两阶段与历史复用结论见 `../phase2_expert_audit/`；当前只推进最小专家修复、真实有效性验证与有条件准入。

## 边界

- CBC1.1 + M1.2、Agent 3 链路/条件映射/混合/选点、旧数据及原始专家文件不改。
- 独立入口 `runtime.py` 从自然初始状态让冻结学生运行；不先用专家砍树、不注入原木、不出生敌人、不传送、不改时间。
- 首次纠正要求实际学生 POV、67维 vec、33维 effective mask、原 condition；与教师续行分开。前态保存在各局 `pre.npz`，完整前后帧在 `pov.npz`。
- 掉落物类型沿用已审计的局部编码修复。坐标只提议 ROI，颜色和遮挡检查不等于语义识别；准入另需人工核查原图和真实进展。
- 91032003 是采集世界；91031611 是历史评测世界，整局只能验证，永不转训练。新启动不能声称重建历史逐帧前态。
- 用户已明确豁免项目余额核对，后续指令要求继续实机。登记和累计消耗仍保留，不声称已核实全项目剩余额度。

## 修复与证据

`expert.py` 增加可见 typed-log 拾取及可见威胁的短程撤退候选。拾取对直线障碍检查侧向短通路，按真实15度转向宏量化检查朝向。没有增加规划器或通用视觉识别器。

02局真实前态证明：学生空挥时掉落物可见，但直线台阶上方有真实头部高度原木。最初“多检查一层头部空间”的修复猜测被 `revision2_tests.log` 回归否定，已撤回；`revision3_tests.log` 改用侧路；`final_tests.log` 验证实际可执行朝向及不误判绕障转向。失败历史与各局源代码快照原样保留，不追认旧执行使用新代码。

03局有原木实体却无合格接管机会。`pickup_rejections.json` 逐行列明兼容 condition 的16个近距离前态：10个目标在背后、3个画外、3个被树叶遮挡。`pickup_rejections.png` 是原始图像示例。其余近距离前态的原 condition 不兼容；Agent 2 不修改 Manager 或训练条件强行接收。

撤退验证保守检查短通路、实际位移、敌距及连续安全时间。其特权地形/隐藏敌人诊断不能自动成为训练标签；`night_audit.py` 单独核查实际机会和可见敌人筛选后的动作敏感性。无有效机会不等于撤退成功或失败。

04夜间局在19656tick写账本时发生DrvFS原子替换 `PermissionError`，原始异常与退出前全部数据保留。记录器现对短暂占用最多重试50次、每次20ms；持续失败仍退出，不绕过记账。两项故障注入检查与10项专家检查均通过。05局使用修复后的快照，完成6000tick；前述夜间局没有因此追认为成功。

## 离线复核

```text
python -B -m unittest evidence.agent2.phase2_pickup_retreat.test_expert
python -B -m evidence.agent2.phase2_pickup_retreat.review
python -B -m evidence.agent2.phase2_pickup_retreat.rejection_audit
python -B -m evidence.agent2.phase2_pickup_retreat.night_audit
python -B -m evidence.agent2.phase2_pickup_retreat.deliver
```

`deliver` 要求所有运行已关闭并存在明确的 `admission_review.json`，不会自动接收 ROI 候选。它核对实际输入散列、前后态对齐、合法动作、所有运行源码快照、55份冻结运行依赖、三个旧发布包与原专家文件逐字节不变。

结果以 `targeted_data/manifest.json`、`budget_closeout.json`、`verification.json` 和 `delivery_manifest.json` 为准；合格数据为0时不伪造空成功集。之前已经通过的1条树干重定位纠正只引用、不重复入包。完整交接见 `handoff/agent2_phase2_pickup_retreat.md`。
