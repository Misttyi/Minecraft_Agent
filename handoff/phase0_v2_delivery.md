# Phase 0 V2 联合验收与 Phase 1 交接

**结论为 `blocked`。** 实际覆盖的严格低饱食完整链为训练 1 个世界、验证 4 个世界，训练侧最低要求为 2 个。已证实的五条连续链在学生候选窗口中各只保留 4 行 `find`，其余跟踪、接近、命中及拾取证据保留在回放侧。Phase 1 可复用离线接口与验收工具。模型训练入口与狩猎分派继续关闭。

## 来源与签收

- 官方基线 `3add573f62ec1aad576012ef38c02cc73bac0edb`，3 号适配候选 `85ad212`。V1 固定原包散列 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`。
- 2 号收据 `1f39de9b8449d0ad011ceedf4ce53141da6719c0`，负载 `5c4c88e389e727dff3a599258a6d3ed7d6f6c539`，公布的原包 SHA-256 为 `6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb`。[发布收据](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/handoff/agent2_phase0_v2.md)
- 反向签收已收到。2 号明确审阅了 `ae1911ddc8b14e4c5551777c4812644acf266bb7`，认可词表与证据边界，对旧 9,000 刻截断、四种肉及 61 维直接兼容提出异议。后两项由 3 号适配与离线测试覆盖。时段异议获真实证据支持，维持关闭的狩猎分派不按假定时段开放。[反向审阅](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/evidence/agent2/phase0_v2_supplement/manager_review.md)

## 独立验收范围

| 项目 | 结论 |
| --- | --- |
| 世界和原始区间登记 | 24 个 V2 世界，训练 16、验证 8。与已读的 V1 54 个世界、V1 排除登记及正式种子无冲突。612 个窗口原区间无重叠，候选清单与索引一致。 |
| 候选 NPZ | 实际独立查验全部 612 个候选的 SHA-256、形状、dtype、任务 one-hot、动作前掩码及行数。训练 549 窗 / 967 行，验证 63 窗 / 183 行。全候选含 324 / 150 行 `hunting/find`，其余四个狩猎阶段两侧均为 0。 |
| 原始动作与回放 | 3 号实际对齐 24 局的 25,811 个完整动作及全部 612 个候选切片。逐边界核对 N+1、时序、标准向量、前掩码和 POV，逐切片与原数组比较。另从 GitHub 单独回读 16 对原始 JSON/POV，散列匹配，查看触发、跟踪和拾肉对照。 |
| 进食与封顶 | 抽查生鸡肉与熟羊肉的装备→进食，确认目标库存 1→0 且饱食增加；熟牛肉只记实际吃下。三条新版封顶样例使用同格空气→实块及物理放置子步耗材，训练两世界、验证一世界。 |
| 全部原始负载 | Git 获取被重置后改用同提交的 tar 归档。3 号逐文件复核归档中的 128,145 文件、2,314,757,419 字节及规范清单包 SHA-256，均一致。 |

训练侧唯一严格链为 720109（Cow、触发 11,376 刻）。验证为 720102（Pig）、720105（Cow）、720108（Sheep）、720117（Chicken）。720121 的羊命中和拾取保留，19 张标为跟踪的原始前 POV 均缺可靠识别证据。两条严格链的触发已晚于 9,000 刻，720117 在截止前触发但攻击发生于 9,016 刻。食品覆盖缺少熟牛肉、熟猪肉、熟鸡肉、熟兔肉、兔肉的规范装备→进食链。原包记录的自然 `food≤5` 触发为零。[狩猎覆盖](../runs/bc/phase0_manager_v2/hunt_coverage.csv) · [进食覆盖](../runs/bc/phase0_manager_v2/meal_coverage.csv)

## 给 Phase 1 的交付

| 可复用产物 | 用途 |
| --- | --- |
| [V2 schema](../runs/demo/phase0_v2/schema.json) | 67 维特征、33 项动作掩码、35 对技能阶段、任务 one-hot 与指纹，可用于离线模型接线和合同测试。 |
| [Manager 与 SkillAgent](../runs/bc/phase0_manager_v2/rules.md) | 1/8 重复率队列、标准五动物/十肉语义、七个零样本阶段的控制器回退，以及相互独立的开关。 |
| [禁用分派表](../runs/bc/phase0_manager_v2/dispatch.json) 与 [覆盖登记](../runs/bc/phase0_manager_v2/support.csv) | BC 准入和狩猎窗口为空。支持表统计原生候选标签。逐条件训练/验证正式支持未签发。 |
| [原包引用](../runs/demo/phase0_v2/source_receipt.json)、[世界登记](../runs/bc/phase0_manager_v2/world_registry.csv) 与 [验收日志](../runs/bc/phase0_manager_v2/joint_validation.log) | 冻结可追溯输入及排除登记，可重跑索引、候选校验和原包全量检查。候选数不计作最终训练数。 |

尚无准入的 `phase0.v2` 训练包 SHA、训练清单或可用于模型更新的联合版本。V1 试审的 6,714/931 行属于掩码可证明的候选边界，连续窗与核心覆盖仍须合并核对。按 Phase 1 任务书，当前可以准备模型结构和测试夹具。正式训练入口需达到 `ready` 或 `ready_with_gaps` 并绑定规范化包散列。此次新增实机、学生学习交互、优化器更新和支出均为 0。[Phase 1 任务书](https://github.com/Misttyi/Minecraft_Agent/blob/docs/agent-task-plans/docs/agent-task-plans/phase-1/agent-3.md)

在 V2 适配工作树运行以下命令。两个参数指向已签出或已解包的固定来源；联合命令在复验后以退出码 1 明确记录训练准入未通过。

```bash
python -B scripts/phase0_v2.py audit --legacy LEGACY_CHECKOUT --supplement SUPPLEMENT_CHECKOUT/runs/demo/phase0_v2_supplement
python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v
```

原发布端的完整入口已报告退出 0。Windows 侧整体复跑在重复逐文件读取期间中止。此次独立全量结论来自归档流逐文件散列、发布验证器的原始数组与窗口校验函数，以及独立世界和候选审计。
