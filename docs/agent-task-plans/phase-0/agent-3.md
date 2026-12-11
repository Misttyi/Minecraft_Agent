# Phase 0 V2 · 3 号验收任务书 · 现有数据复标、准入与发布

在现有 V1、V2 原件上产出**可直接用于 Phase 1 的冻结 BC 数据包**，并单独冻结 Manager 的在线路由。本轮零新增补采、零实机启动、零训练更新。你统一修改适配、标签准入和复验入口，直接生成清单、覆盖、dispatch 和包 SHA-256。范围内条件通过后发布 `ready_with_gaps`，将仍缺支持的条件留在对应路由的关闭清单。 [Phase 1 入口](../phase-1/agent-3.md)

## 1. 从现有交接续做

- 继续使用 `agent3/phase0-v2-adapt`，核对现有提交 `7a2e9f3` 及工作树变更。其适配基于官方 `integration/course-v1.2.0@3add573f62ec1aad576012ef38c02cc73bac0edb`。已有 Manager、`SkillAgent`、适配测试和双开关可复用。2 号对 `ae1911d` 的反向审阅在 `1f39de9` 收据中已记录，沿用实际签收意见。 [补采交付](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/handoff/agent2_phase0_v2.md) · [反向审阅](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/evidence/agent2/phase0_v2_supplement/manager_review.md)
- V2 固定原包 `1f39de9`，负载 `5c4c88e`，SHA-256 为 `6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb`。优先读已经校验的本地解包缓存 `<项目外层>/.p0v2-source-audit/Minecraft_Agent-1f39de9b8449d0ad011ceedf4ce53141da6719c0`。V1 用 `integration/phase0@2f82e0e` 的现有 checkout，SHA-256 为 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`。复用 `joint_validation.log` 中原件的全量核验，对本轮实际纳入的源、复标和派生包做检查。 [V1 联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0e/handoff/phase0_delivery.md)
- 可写 `scripts/phase0_v2.py`、`mc_rl/phase0_v2_data.py`、`mc_rl/survival_manager.py`、`mc_rl/skill_agent.py`、`runs/demo/phase0_v2/`、`runs/bc/phase0_manager_v2/` 与 `handoff/phase0_v2_delivery.md`。原 V1/V2 原件、旧报告证据、世界拆分、课程 `survive_day/` 和宏动作保持原版本。对缺失原件或依赖，报告影响的源和范围，继续独立可复验的部分。

## 2. 修复 BC 数据准入

1. **先复标最有价值的现有狩猎窗口。** 以 V2 的 `manual_chain_reviews.jsonl`、`hunt_attempts.jsonl`、原始 `trace.json` 和对应边界 POV 加上 V1 可定位的狩猎回放为入口。优先已有事实链中的 `track/approach/strike/pickup`、中断后恢复窗口，以及能补训练侧缺口的明确命中或拾取。对统一标 `teacher_only` 的原行动作按行或连续段复标，原标签另留一列。新判定只根据当时的标准 POV、库存、前 mask、上一动作及标准历史。公开信号足以解释这一步时可入选，实际选动作的老师曾用特权不构成自动排除。此动作需要画面外实体坐标、射线/网格，或仅靠事后出现的画面才能解释时，保留诊断；证据模糊写 `uncertain`。记录 `source,start,stop,original_tag,decision,reason,pre_frame/history_ref`。后态和特权证据可核验击中与入包，不能反证动作当时可预测。
2. **允许局部窗口入选，分别计覆盖。** 每个入选窗仍连续、同局，断点前后的合格段分窗，绝不补造缺帧或拼接成未中断链。分别报告未中断完整链、中断后恢复链、局部技能成功的机会/成功/独立世界数，按两侧、任务、食物条件和阶段拆分。允许一个动作确证命中和入包两项事件；若主标签是 `strike`，独立 `pickup` 标签仍按实际动作计数。训练侧完整链原为 1 个世界、验证 4 个，只作历史覆盖基准。撤销原 2/1 完整链总门槛、全动物/全肉品种覆盖对其他 BC 数据的阻塞。
3. **逐项放宽 V1 迁移。** 在 `legacy_candidate` 处优先恢复已有标准字段。已核对列映射的 61 维前缀保持原任务 one-hot，缺失六列可规范补零并标明来源，零填充不能证明真实库存为零。手持 `other`、部分肉库存未知或新版宏动作效果变化不作为一律拒绝理由。先证明专家标签在源前 mask 中合法，再证明在新版可恢复前态，或在所有相关未知取值的保守兼容 mask 中合法、且仍对应同一技能动作。只有其他动作位受缺失字段影响时，可对这些不确定位置置 False，并单列 mask 来源和原生/迁移指标，不能自行打开未经证明的 bit。目标标签合法性、动作语义或关键信息无法证明时，隔离受影响的行而保留同窗其他连续合格段。旧挖掘、封顶和进食证据带原版本，分别核验训练标签含义，另用新版回放支撑新版运行效果。正例、排除原因和迁移前后行数按分侧输出。
4. **生成真正可读取的冻结包。** 在 `scripts/phase0_v2.py` 增加或接通 build 流程，去掉 `audit` 中由完整链数触发的全局失败。V2 仍用标准 `pov:uint8[N,64,64,3]`、`vec:float32[N,67]`、`mask:bool[N,33]`、`labels:int64[N]`。技能和阶段由标注旁路连接。按 `(path,row)` 绑定 `step=start+row` 和动作前后刻。全量校验实际入选数据的源散列、世界隔离、重复源区间、排除种子、前 mask、动作与 `obs[i] / obs[i+1]` 对齐和词表。布置动作、未确认信息、结果帧、教师私有字段与种子不得混入学生输入。复用小规模已核实真回放和现有单测，范围外回放仅登记缺口。

## 3. 单独决定 Manager 部署范围

- **离线训练与在线调用各自登记。** 从实际冻结标注派生 `training_pairs` 及两侧行/世界数。现有 dispatch 的 `bc_pairs` 是运行时白名单，继续只允许部署已验证的 pair。路由还须满足实际 V2 任务/状态/时段支持、生产可用的标准视觉或历史信号，以及掩码、超时和安全回退。能学的局部动作可训练，缺生产感知或缺验证支持的 pair 可不上线。保留七个旧零样本阶段的回退与零模型调用测试，食物动物攻击和敌对迎击继续独立，缺证据的 `strike` 延用限时跟踪或安全回退。
- **用原始触发刻审查 `hunt_until=9000`。** 重读 `hunt_attempts.jsonl` 和真实动作刻。源索引有 113 次 `survive_day` 低饱食无肉尝试，9,000 刻前 22 次、其后 91 次，包括来源定义的 9,000 刻至日落分箱 42 次。按现行 Manager 的实际黄昏门槛重新分箱，区分首次触发、阶段开始与有效命中/拾取。复核 720109 在 11,376 刻触发，以及 720117 在 9,000 刻前启动、9,016 刻攻击的边界。统计旧规则遗漏的机会与世界数。分别评估开启新狩猎和续跑已开启链的界限，先应用缺氧、受伤、黄昏优先级和超时。已签收的可部署条件才写 `hunt_windows`；覆盖或生产 POV 不足可保留空窗口，同时发布 BC 包。用边界输入证明无默认跨黄昏追猎。
- **保留新版适配的安全测试。** 标准主手仍能辨认十种肉、67 维前向和 33 项 mask 合法、repeat=1/8 一次宏结算、跨局重置、隐藏字段扰动不影响推理、空气回满不等于离水、遮天不等于封顶。赛事和实机验收留 Phase 1，新增测试用已知差异或小夹具。

## 4. 验收与发布

| 结果 | 客观门槛 |
| --- | --- |
| `ready_with_gaps` | 拆分均有可读取的合格数据，重生的清单、旁路标注、源区间和散列全量通过，结构/合法性/信息隔离测试通过，未部署条件有可执行回退。发布适配提交和具体覆盖缺口，Phase 1 可开始已准入技能的离线训练。 |
| `blocked` | 仍存在无法隔离的源/世界冲突、缺少可验证的训练或验证侧、结构/动作合法性/信息隔离失败，或未部署条件存在不安全直通。列明实际失败文件、命令和影响范围，保存可复验部分。 |

在当前适配 checkout 交付以下编排。build 是本轮需提供的入口，`--legacy` 用旧 checkout，`--supplement` 用已核验解包目录下的 `runs/demo/phase0_v2_supplement`。

```bash
python -B scripts/phase0_v2.py build --legacy LEGACY_CHECKOUT --supplement SUPPLEMENT_DATA
python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v
```

- `runs/demo/phase0_v2/` 保存 `schema.json`、`train.txt`、`validation.txt`、`trajectories.jsonl`、`windows.jsonl`、`annotations.jsonl`、实际入选 NPZ、复标与排除索引、`package_manifest.json`。manifest 绑定排序后的冻结成员路径/字节数/SHA-256，排除清单自身，写出新的包 SHA-256，并由 verify 重算。
- `runs/bc/phase0_manager_v2/` 重生 `hunt_coverage.csv`、`meal_coverage.csv`、`support.csv` 和 `dispatch.json`，保存触发刻分箱、测试日志与真实证据定位。至少测一条可保留的复标、隐藏目标仍排除、局部窗口可入选但完整链数不增，以及离线有样本但上线仍可关闭的情形。
- `handoff/phase0_v2_delivery.md` 写当前实际验收状态、清单规模/世界数、新包 SHA-256、dispatch SHA-256、原件版本、运行命令与退出码、可训练和可部署范围。完成适配分支上的提交和发布，再把实际提交及散列交给 Phase 1。待复验的旧占位结果保留原提交可追溯。
